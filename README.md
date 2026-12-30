# WholeBodyMotionBenchMaker

Benchmark VAMP whole-body planning on Autolife v2.2 with a fixed or mobile base. Measure planning latency, replanning around a moving coworker, and collision-checking throughput.

<table width="100%" style="table-layout: fixed; width: 100%">
  <thead>
    <tr>
      <th width="50%">Mobile base</th>
      <th width="50%">Fixed base</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%"><img src="examples/hard-cabinet.gif" width="100%" alt="Cabinet transfer around a floor crate"></td>
      <td width="50%"><img src="examples/hard-cowork.gif" width="100%" alt="Replanning beside a moving coworker"></td>
    </tr>
    <tr>
      <td align="center"><strong>Cabinet</strong> · Low to high shelf</td>
      <td align="center"><strong>Shared counter</strong> · Moving coworker</td>
    </tr>
    <tr>
      <td width="50%"><img src="examples/hard-table.gif" width="100%" alt="Moving a payload from under the table to the worktop"></td>
      <td width="50%"><img src="examples/hard-market.gif" width="100%" alt="Moving a payload between stocked supermarket shelves"></td>
    </tr>
    <tr>
      <td align="center"><strong>Table</strong> · Lift from below</td>
      <td align="center"><strong>Supermarket</strong> · Stocked shelves</td>
    </tr>
  </tbody>
</table>

[Full-resolution frame](examples/autolife.png) · The translucent points show the obstacles VAMP checks. Red points show the coworker’s predicted motion over the next 100 ms.

## Run locally

Requires Linux with an x86-64-v3 CPU, C++17, Eigen 3, Git and [uv](https://docs.astral.sh/uv/). The [robot assets](assets/autolife_description/) are included. Initialize Autolife-Planning and its VAMP submodule before building.

```bash
git submodule update --init third_party/Autolife-Planning
git -C third_party/Autolife-Planning submodule update --init third_party/vamp
uv sync --locked
uv run python build.py

# Plan and replay the cabinet transfer above
uv run python -m wbbench static --scene cabinet --mode mobile --seed 21 --out results/demo
uv run python -m wbbench view results/demo/hard-cabinet-mobile-00-s21-r0.npz
```

The viewer defaults to 65% point opacity. Add `--opacity 0.4` for more transparency or `--save demo.gif` for headless playback.

## Run the benchmarks

```bash
# 16 constrained transfers across tables, cabinets, supermarket shelves and cafés
uv run python -m wbbench static --variant all

# 8 coworker scenarios with a 50 ms response deadline
uv run python -m wbbench dynamic --variant all --deadline-ms 50

# Capture and replay identical SIMD collision checks for hardware comparisons
uv run python -m wbbench kernel --scene cafe
```

The hard suite runs by default. Each command writes timings and artifacts to `results/hard-<command>/`. Use `--out` to keep runs separate.

For a **one-second planning workload**, start with `static --scene market --mode fixed --variant all`. On an Intel i9-13900HX, 30 validated plans averaged 1,025 ms.

[Measured results](examples/hard.md) · [Constraints and timing](BENCHMARK.md) · [Accelerator traces](BENCHMARK.md#using-the-accelerator-traces) · [Baseline suite](examples/baseline.md)
