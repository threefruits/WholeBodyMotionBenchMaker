# Constrained whole-body planning on Autolife

For a workload near **one second per plan**, start with the fixed supermarket shelf. Over 15 seeds on each of two layouts, the 30 fixed supermarket transfers averaged **1,025 ms**. The corresponding 30 mobile transfers from under a table averaged **1,490 ms**. For comparison, the balanced sweep of all 16 static layouts averaged 792 ms.

[Cabinet playback](hard-cabinet.gif) · [Two cycles with a moving worker](hard-cowork.gif) · [Raw measurements](hard/)

## Static measurements

Each row uses the same two IK endpoints for seeds 20–24. All times are in milliseconds, rounded after aggregation. Search is the native VAMP RRT-Connect timer. Plan includes endpoint checks, search, postprocessing, scoring and final validation including the dense payload check. The native and verification cloud indices are built once per layout and timed separately. Each query ends when the planner connects or exhausts its budget. The only time thresholds in these experiments apply to the dynamic controller.

| Layout | Solved | Mean search | Mean plan | Median plan | P95 plan | Plans ≥1 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hard-cabinet-fixed-00 | 5/5 | 918 | 933 | 697 | 1,824 | 1 |
| hard-cabinet-fixed-01 | 5/5 | 281 | 297 | 247 | 434 | 0 |
| hard-cabinet-mobile-00 | 5/5 | 527 | 555 | 402 | 993 | 1 |
| hard-cabinet-mobile-01 | 5/5 | 229 | 257 | 240 | 330 | 0 |
| hard-cafe-fixed-00 | 5/5 | 662 | 683 | 747 | 780 | 0 |
| hard-cafe-fixed-01 | 5/5 | 777 | 796 | 602 | 1,281 | 1 |
| hard-cafe-mobile-00 | 5/5 | 488 | 507 | 352 | 1,015 | 1 |
| hard-cafe-mobile-01 | 5/5 | 659 | 680 | 741 | 980 | 1 |
| hard-market-fixed-00 | 5/5 | 1,046 | 1,064 | 1,013 | 1,702 | 3 |
| hard-market-fixed-01 | 5/5 | 890 | 905 | 1,094 | 1,364 | 3 |
| hard-market-mobile-00 | 5/5 | 885 | 911 | 474 | 2,157 | 2 |
| hard-market-mobile-01 | 5/5 | 1,290 | 1,314 | 1,423 | 1,692 | 4 |
| hard-table-fixed-00 | 5/5 | 760 | 770 | 717 | 1,281 | 1 |
| hard-table-fixed-01 | 5/5 | 626 | 636 | 624 | 980 | 1 |
| hard-table-mobile-00 | 5/5 | 1,064 | 1,085 | 1,246 | 1,849 | 3 |
| hard-table-mobile-01 | 5/5 | 1,253 | 1,279 | 1,060 | 2,324 | 4 |
| All static | 80/80 | 772 | 792 | 659 | 1,845 | 26 |

Each direct path passes the robot self-collision check in an empty scene and fails once furniture is added, even with the payload removed. During planning, the robot must also keep both payload spheres clear and the payload upright. The mobile base ends 1 m from its start. Across 40 mobile plans its mean path length was 1.51 m.

**Choosing an acceleration target.** The fixed layouts reject 99.79% of sampled SIMD batches in the early payload checks. These cases stress sampling and constrained hand kinematics. The mobile layouts reject 61.26% at that stage. For a device targeting robot collision checks, start with the mobile cases. An average mobile table query sent about 63,762 batches past the payload checks, compared with 1,185 for the fixed supermarket shelf. These counts are for search only. Timing alone cannot attribute speedup to a particular device.

## Additional seeds

We selected the fixed supermarket and mobile table layouts from an initial five-seed sweep, then tested ten new seeds per layout (30–39). Both sets of static timings on this page include the final dense verification step.

| Layout | Solved | Mean search | Mean plan | Median plan | P95 plan | Plans ≥1 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hard-market-fixed-00 | 10/10 | 1,277 | 1,294 | 1,168 | 2,440 | 5 |
| hard-market-fixed-01 | 10/10 | 783 | 797 | 757 | 1,383 | 2 |
| All market | 20/20 | 1,030 | 1,046 | 819 | 2,399 | 7 |
| hard-table-mobile-00 | 10/10 | 1,833 | 1,852 | 1,815 | 3,108 | 8 |
| hard-table-mobile-01 | 10/10 | 1,409 | 1,438 | 1,357 | 2,340 | 7 |
| All table | 20/20 | 1,621 | 1,645 | 1,428 | 3,090 | 15 |

On mobile table variant 1, seed 30, the proposed shortcut passed native validation but grazed a point by about 0.012 mm between samples. The dense check rejected the shortcut and the original 73-waypoint path passed both checks. That longer motion is included in the results.

## Replanning beside a coworker

The worker moves between bins, reaches across the robot's withdrawal route and changes height. The robot must place two items and return twice within 160 control ticks. Every 100 ms it sees a new swept human point cloud. It rechecks the remaining path and searches when the route is invalid or the goal changes. A late response causes a hold. A predicted overlap at the current pose ends the episode.

Each row covers four worker profiles and three seeds (20–22). A route loss means a previously valid path was invalidated by the new scan. A blocked goal can persist for several ticks. Placement totals give credit for partial episodes.

| Deadline | Mode | Completed | Placements | Route losses | Blocked goal ticks | Searches | Late ticks / all ticks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 ms | Fixed | 10/12 | 20/24 | 11 | 95 | 135 | 84 / 734 |
| 50 ms | Mobile | 3/12 | 15/24 | 23 | 242 | 478 | 428 / 1,366 |
| 100 ms | Fixed | 8/12 | 19/24 | 9 | 83 | 49 | 2 / 647 |
| 100 ms | Mobile | 9/12 | 20/24 | 20 | 137 | 108 | 49 / 1,201 |

At 50 ms, eight episodes stopped on a predicted conflict and three reached the tick limit. Two mobile variant 3 runs never left the source. Every search in those two runs missed its deadline. At 100 ms, seven episodes stopped on predicted conflicts. Changing the deadline changes the robot's motion relative to the worker. Even a faster response can place the robot in the path of a later reach. The difference in completion rates is specific to these rollouts.

At the 50 ms deadline, the median response over all ticks was **3.76 ms**. On the 613 ticks requiring search the median was **102.71 ms** and P95 was **142.30 ms**. At 100 ms the corresponding values were 3.61 ms over all ticks and 61.72 ms median, 150.96 ms P95 on the 157 search ticks. Reuse, blocked goals and failed searches are included in the episode statistics. At the stricter deadline, 232 searches ran out of iterations. Increasing compute speed alone cannot fix an exhausted search budget or a blocked goal.

The [coworker animation](hard-cowork.gif) shows fixed variant 2 at seed 20 and 50 ms. Three route invalidations and nine late responses occur during a successful two-cycle episode. The [cabinet animation](hard-cabinet.gif) shows mobile variant 0 at seed 21. The [under-table transfer](hard-table.gif) shows mobile variant 1 at seed 20, and the [supermarket transfer](hard-market.gif) shows fixed variant 0 at seed 22.

## Collision replay

The fixed café trace captured the first 65,536 of 386,555 search batches. The mobile café trace captured all 43,429. A warm-up and three timed replay passes gave medians of 0.676 µs per fixed batch and 7.106 µs per mobile batch. A fresh world loaded from each NPZ reproduced all 108,965 reference labels. Each label covers eight configurations.

## Reproduction and limits

Measured on an Intel Core i9-13900HX with GCC 11.4, Python 3.11.15 and AVX2. CPU frequency, affinity and background load were uncontrolled. PyBullet rendering overlapped with the kernel measurements. Use repeated runs on an isolated core for hardware comparisons. The [input revisions](baseline.md#running-the-original-layouts) are unchanged. The [benchmark-local cloud index correction](../BENCHMARK.md#cloud-index-correction) applies to all results on this page. Run metadata contains the binary, workload and source hashes. The dynamic and kernel runs predate the extra static verification step and therefore have a different Python source hash. They use the same native binary.

The independent replay checks the carried object against scene and worker clouds with URDF forward kinematics and a KD-tree. Robot self-collision and environment checks use VAMP again. The validation is discrete, and the worker trajectory and short-horizon prediction are scripted. This experiment measures geometric planning under a simulated deadline.

After the [build](../README.md#run-locally), run the following commands from the project root.

```bash
uv run python -m wbbench static --variant all --seed 20 --seeds 5
uv run python -m wbbench static --scene market --mode fixed --variant all --seed 30 --seeds 10 --out results/hard-market
uv run python -m wbbench static --scene table --mode mobile --variant all --seed 30 --seeds 10 --out results/hard-table
uv run python -m wbbench dynamic --variant all --seed 20 --seeds 3
uv run python -m wbbench dynamic --variant all --seed 20 --seeds 3 --deadline-ms 100 --out results/hard-dynamic100
uv run python -m wbbench kernel --scene cafe --passes 3
uv run python audit.py results/hard-static results/hard-market results/hard-table results/hard-dynamic results/hard-dynamic100
```

The [trajectory archive](hard/trajectories.zip) preserves the original trajectories and per-tick logs for both deadlines, including partial runs. For replay without rerunning the planner, extract it into a fresh directory.

```bash
uv run python -m zipfile -e examples/hard/trajectories.zip results/reference
uv run python audit.py results/reference/hard-*
uv run python -m wbbench view results/reference/hard-dynamic/hard-cowork-fixed-02-s20-r0.npz
```
