# Benchmark reference

[Setup and quick start](README.md#run-locally) · [Measured results](examples/hard.md)

## Native build

The default [robot description](assets/autolife_description/) includes the v2.2 URDF, visual and collision meshes, and texture. The [Autolife-Planning submodule](https://github.com/threefruits/Autolife-Planning/tree/7f3c21be0e98aadf9ec4b580b2a8e60e2fe92e51) supplies the generated model and pins VAMP at `8f86004`. Only the VAMP nested submodule is needed. To use existing external checkouts, set `AUTOLIFE_SIM` to the simulator root or `AUTOLIFE_PLANNING` to the planning root. The frozen benchmark checks the URDF digest.

The build reuses matching nigh and pdqsort headers from Autolife-Planning's build cache or fetches the pinned revisions into `.build`. Set `CXX` and `EIGEN_INCLUDE` to override compiler and Eigen path. Rebuild after changing the Autolife headers. The adapter directly instantiates native VAMP RRT-Connect and Autolife-Planning's 289-sphere SIMD model. It uses a benchmark-specific seeded sampler. OMPL, ROS, a running simulator and a GPU are unnecessary.

## Cloud index correction

The pinned VAMP checkout (`8f86004`) sorted points at each split, then read the low half from its minimum when collecting neighbours for the high cell. This could omit points right beside the split. During a cabinet withdrawal the closest tray point was 63.7 mm from the payload centre, within the 81 mm sum of radii, yet the original index accepted the pose. [build.py](build.py) generates a local copy of `capt.hh` under `.build/include`. It reads from the median outward on both sides and uses the sum of maximum query radius and point radius. The build checks the upstream header hash. This correction applies to both suites. Rebuild the adapter after updating this repository.

## Experiments

```bash
# Near one second per query on the development CPU
uv run python -m wbbench static --scene market --mode fixed --variant all \
    --seed 20 --seeds 5 --out results/market-fixed
uv run python -m wbbench static --scene table --mode mobile --variant all \
    --seed 20 --seeds 5 --out results/table-mobile

# Vary search randomness and measure timing variation at each identical seed
uv run python -m wbbench static --scene cafe --mode mobile --variant 1 \
    --seed 0 --seeds 10 --repeat 5 --out results/cafe-sweep

# Stress a more stringent reaction deadline in a cluttered workspace
uv run python -m wbbench dynamic --variant 2 --mode mobile --cycles 4 \
    --ticks 350 --deadline-ms 10 --out results/fast

# Replay saved trajectories in PyBullet or render without a display
uv run python -m wbbench view results/hard-static/hard-cabinet-mobile-00-s0-r0.npz
uv run python -m wbbench view results/hard-dynamic/hard-cowork-fixed-01-s0-r0.npz --opacity 0.5
uv run python -m wbbench view results/hard-dynamic/hard-cowork-mobile-01-s0-r0.npz --save demo.gif
```

The viewer uses the Autolife v2.2 URDF's visual meshes and original 4096 × 4096 `meshes/finish/shell.png` texture. It converts the 19 textured COLLADA meshes to temporary OBJ files with their original triangle indices, normals and texture coordinates. The remaining 24 parts use their URDF colors. The viewer leaves the source files and planning geometry unchanged. Exports render at 1920 × 1280 before downsampling to 1440 × 960 for PNG or 960 × 640 for GIF. PNG preserves more color detail.

PyBullet playback, PNGs and GIFs show **point clouds at 65% opacity** by default. Use `--opacity 0.4` for more transparency, `--opacity 1` for opaque points or `--solid` to see the source geometry. The optional `--cloud` flag also works with `--save`. Blue and teal points mark furniture, orange points mark obstacles, and red points show the worker's five scans for each 100 ms tick. The robot and payload stay solid. Point size and opacity affect only the visualization.

Omit `--variant` for variant 0. Both base modes run by default. Use a distinct `--out` for each experiment. Reusing a directory replaces run logs and matching artifacts. `results.jsonl` lists the current run's artifacts, including a null path for failed static queries. `run.json` records arguments, machine details and hashes. `summary.json` reports counts and latency percentiles over attempts. Trajectory NPZ files hold full configurations `q`, time `t` in seconds, joint order and dynamic arrival times. Dynamic JSON files hold one record per tick. `--save` accepts PNG for a midpoint frame or GIF for playback.

## Cases and constraints

[The frozen manifest](wbbench/cases.json) stores the baseline IK pairs, targets, geometry and cloud digests. [Hard layouts](wbbench/hard.py) select exact pairs and add geometry and constraints. The run metadata includes a digest of the selected joint vectors, cloud coordinates and payload parameters. Static and kernel runs select four furniture scenes with two variants each (0–1) and two base modes. Worker episodes have four variants (0–3) per mode. Select `--scene cowork` in static mode for a control run without a human. Baseline runs have twelve variants per scene and mode.

The hard suite requires a simultaneous grasp orientation and collision constraint along every edge. The payload comprises two overlapping spheres of radius 50 mm, centred at the grasp and 50 mm along the wrist frame’s negative y axis. Their axis must stay inside the specified cone around world up. Fixed precision transfers use 1.05–2.1° limits. Mobile transfers use 12–15° and a narrow passage around a crate. Worker transfers use 10–16°. These are benchmark assumptions. The native adapter computes the hand pose from URDF transforms in SIMD and rejects a batch if any lane exceeds the cone or either sphere hits a cloud. This happens in search, shortcutting, validation and kernel replay. `carry_rejections` counts such early returns before robot collision checking.

Before accepting a static transfer, the CLI also [samples the payload](wbbench/verification.py) with SciPy FK at resolution 192 against an independent KD-tree. If a shortcut fails, the planner checks the original route. A rejected candidate is recorded in `payload_rejection`. This check is part of `plan_ns`, with its index setup reported separately as `verification_index_ns`.

`audit.py` checks saved hard-suite trajectories. It repeats VAMP validation and the dense payload check, checks timing and endpoints, and verifies executed prefixes, holds and conflict stops for dynamic runs. For dynamic runs the independent check is offline, outside the reaction deadline. These checks cannot guarantee continuous collision freedom or detect payload-to-robot contact.

All mobile endpoint pairs move the base 1 m laterally. Fixed cases lock the base at zero. Mobile motion is holonomic planar x, y and yaw, matching the robot's virtual joints. The remaining 21 coordinates cover ankle, knee, waist, both arms and neck. All cases use the left hand for the task. The free arm can move to avoid obstacles.

| Scene | Transfer |
| --- | --- |
| `table` | Under a worktop above a bin to the top surface beside a carton |
| `cabinet` | Lower cubby to a 1.605 m high grasp above an intervening shelf |
| `market` | Between stocked supermarket shelves with a back and side panels |
| `cafe` | Along an aisle between long counters, around an espresso machine and a floor crate |
| `cowork` | Between two counter stations separated by a divider in every hard case. Static runs omit the worker |

To create new fixtures, edit [scenes.py](wbbench/scenes.py) and run `uv run python -m wbbench.suite`. This replaces the manifest after checking every endpoint. Ordinary runs skip IK. [robot.py](wbbench/robot.py) reads the v2.2 URDF, maps the base joints by name, and solves bounded least squares with a horizontal approach and postural regularization. The grasp center is (0.215, −0.011, −0.03035) m in the left wrist-to-gripper frame. Accepted endpoint position error is below 3 mm. The generator fixes base stations and solves the leg, waist and left arm together.

* Only sampled point clouds enter the environment collision checker. Box faces use a grid spacing of at most 42 mm and a point radius of 31 mm. The boxes shown with `--solid` are the sources of these synthetic scans. The floor is a visual reference. Floor obstacles are sampled.
* Sampling respects bounded joint ranges, knee = 2 × ankle, and chest pitch = ankle − knee + waist pitch in [0, 0.45] rad, following the simulator WBC convention. The linear couplings also hold during interpolation. The ankle range is limited to [0, 1.01] rad. See `bounds` for all limits.
* The search uses a 0.45 extension range and 64 samples per unit of Euclidean configuration distance, rounded up to SIMD batches. The hard budgets are 4,000,000 iterations per static query and 12,000 per triggered dynamic query. The baseline uses 5,000 and 500 respectively. Both have a maximum of 500,000 stored tree states. Search returns immediately on connection. Each search draws local samples around either endpoint 75% of the time and global samples otherwise. Self-collision and point-cloud collision use VAMP. Final validation checks the start and every edge at resolution 96. Discrete checks can still miss contact between samples.
* Segment duration is the largest absolute coordinate change divided by its corresponding speed limit. Limits come from `autolife_motion/model.py` in VAMP order. The cost integrates `1 + 0.35 (pitch / 0.45)² + 0.12 ‖right arm − rest‖₂ + 0.20 ‖neck‖₂` over these durations by trapezoidal quadrature. It guides corner smoothing and selection between valid paths. RRT-Connect itself searches for feasibility. Logs also give base translation, angular path length including yaw, tool travel and peak tool elevation magnitude.

## Dynamic protocol

A cycle carries a payload to the other station, releases it and returns empty for the next item. The source replenishes automatically. The hard worker steps sideways, alternates a pickup near the goal with a cross-body reach into the withdrawal corridor, and changes reach height. The four profiles have distinct timing and initial phase. At each simulated 100 ms tick, the planner receives the union of five human clouds over that tick, with a 78 mm point radius. This assumes perfect short-horizon prediction.

For hard episodes, the controller first checks the full unexecuted path against the new scan. It reuses a valid suffix and runs a new search if the suffix becomes invalid or a new leg begins. `invalidations` counts lost routes. `searches` counts actual calls to VAMP. Inspect the per-tick `solve_ns` separately from `response_ns` because a reuse tick can be much cheaper. Empty returns disable the payload check. A blocked goal, no valid candidate or a late response causes a hold. A conflict at the current pose stops the episode. Otherwise the robot executes up to 100 ms of the path. The default is two cycles, 160 ticks maximum and a 50 ms deadline. Search uses seed `initial_seed + tick` modulo 2³².

The baseline worker follows a five-second cycle. The baseline replans every tick, selects between the new candidate and a valid old suffix using cost, then executes the selected prefix. A 35 mm payload sphere is checked against both clouds on carrying legs.

`response_ns` covers human indexing, planning, revalidation, payload checks and path selection. Scan synthesis, simulation stepping and rendering are outside that interval. The deadline gates a simulated tick after computation finishes. It does not preempt the solver or simulate operating-system scheduling. Machine load can change the executed trajectory through deadline misses. This is a geometric planning experiment with idealized transfers. It omits grasp physics, payload-to-robot contact, acceleration tracking, balance dynamics and human safety certification.

## Using the accelerator traces

`solve_ns` is VAMP's internal search timer. `plan_ns` additionally includes endpoint checks, Python/native overhead, shortcutting, scoring and final validation. Static indexing is timed separately and shared across repetitions of a case. For kernel experiments, capture happens outside the timed replay. The first 65,536 batches at most are saved per search. Compare `captured` against `simd_batches` to detect truncation.

```python
import numpy as np
from wbbench import _vamp

with np.load("results/hard-kernel/hard-cafe-mobile-00-s0-r0.npz") as data:
    world = _vamp.World()
    world.cloud(data["cloud"], float(data["radius"]), False)
    if float(data["tilt_deg"]):
        world.carry(
            data["origins"],
            data["signs"],
            data["tcp"],
            np.deg2rad(float(data["tilt_deg"])),
            float(data["payload_radius"]),
        )
    valid, elapsed_ns = world.replay(data["blocks"])
    np.testing.assert_array_equal(valid, data["valid"])
    print(elapsed_ns / len(valid), "ns per batch")
```

`blocks` is contiguous float32 with shape `(batches, 24, 8)` in joint-major order within each batch. `blocks[b, :, lane]` is one configuration. The reference yields **one boolean per batch**. It is true only if all eight lanes pass the active carry constraints and generated robot self and environment checks. Reduce per-lane accelerator outputs with logical AND. Report mismatches, time per batch and point-cloud indexing time separately. When comparing devices, reuse these saved inputs, disclose data movement costs and keep the same point radius and collision geometry. Collision-only speedup will not apply to tree search, simplification or other host work.
