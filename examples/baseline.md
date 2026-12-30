# CPU baseline

A single seed-0 run on an Intel Core i9-13900HX, Linux x86-64, GCC 11.4, Python 3.11.15. This is a functional baseline. CPU frequency, core affinity and background activity were uncontrolled. Use repeated runs and multiple seeds before drawing speedup conclusions.

## Static planning

119 of 120 queries passed the final validator. Nine accepted direct interpolation. Across all attempts the median native search time was 3.60 ms and the median full planning time was 4.90 ms. The 95th percentiles were 60.69 ms and 67.13 ms respectively. Full planning includes endpoint checks, search, shortcutting, scoring and validation. The static index is built separately.

| Scene | Fixed median plan (ms) | Mobile median plan (ms) |
| --- | ---: | ---: |
| Under table | 3.01 | 3.57 |
| Cabinet | 5.92 | 6.11 |
| Supermarket | 4.58 | 3.92 |
| Café | 19.65 | 68.93 |
| Shared counter without worker | 5.72 | 2.80 |

For `cafe-mobile-04`, seed 0 produced an edge that failed the denser resolution-96 check. Both the raw and postprocessed paths were rejected. A separate seed-1 run solved the same frozen query in 19.47 ms including postprocessing. The original failure remains in the results.

## Replanning with a coworker

Both runs used the same 24 initial conditions and two cycles per episode. A late result causes a hold, changing future configurations, queries and the number of ticks.

| Response deadline | Episodes completed | Placements | Late ticks | Median response | P95 response |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50 ms | 24/24 | 48 | 0/1,435 | 3.41 ms | 12.26 ms |
| 10 ms | 19/24 | 42 | 510/1,950 | 4.07 ms | 18.78 ms |

At 10 ms two episodes exhausted their tick budget. Three stopped because the next human sweep intersected the robot or its payload at the current configuration. This conservative stopping condition does not establish that physical contact occurred. All nominal 50 ms trajectories were replayed against the corresponding swept clouds, including the payload check for each carrying tick.

## Collision kernel

The ten variant-0 queries produced 13,218 SIMD batches, each containing eight configurations. Across those ten traces the median of per-trace median batch times was 5.13 µs. The mobile café trace contributed 7,212 batches and took 9.47 µs per batch at its median. The other extreme was a 12-batch direct transfer at the shared counter. All recorded labels matched on replay.

## Running the original layouts

The current adapter corrects cloud indexing, so paths and timings can differ from this historical run.

```bash
uv run python -m wbbench static --suite baseline --variant all
uv run python -m wbbench static --suite baseline --scene cafe --mode mobile --variant 4 --seed 1 --out results/cafe-retry
uv run python -m wbbench dynamic --suite baseline --variant all
uv run python -m wbbench dynamic --suite baseline --variant all --deadline-ms 10 --out results/deadline10
uv run python -m wbbench kernel --suite baseline
```

The [per-case records](baseline/) preserve the measurements independently of later runs. The workspace `results/` directories also contain trajectories, dynamic logs and kernel NPZs.

| Input | Revision |
| --- | --- |
| Autolife_Sim | `63dbc2f889581b63adf58bd86d92971cc883b56f` |
| Autolife_Sim/src/autolife | `8ac96e0221245126c56b6a396ddc61acdbe73f7e` |
| Autolife-Planning | `7f3c21be0e98aadf9ec4b580b2a8e60e2fe92e51` |
| Autolife-Planning/third_party/vamp | `8f86004b496d533ace546636d15363df721ed804` |
