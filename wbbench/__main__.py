"""Run a reproducible benchmark or replay a result."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial import cKDTree

try:
    from . import _vamp
except ImportError as exc:
    raise SystemExit(f"{exc}\nBuild the adapter with uv run python build.py first.") from exc
from .dynamic import rollout
from .planner import duration, metrics, plan, prepare
from .robot import NAMES, ORIGINS, SIGNS, TCP, bounds
from .scenes import RADIUS, SCENES
from .suite import MANIFEST, tasks


def kernel(world, task, args, seed, file):
    # Capture outside the timing loop so recording overhead never enters kernel_ns.
    r = world.solve(*task.q, *bounds(task.mobile), seed, args.budget, trace=True)
    blocks = r["blocks"]
    reference, _ = world.replay(blocks)
    times = []
    for _ in range(args.passes):
        labels, elapsed = world.replay(blocks)
        if not np.array_equal(labels, reference):
            raise RuntimeError("inconsistent collision results during replay")
        times.append(elapsed)
    np.savez_compressed(
        file,
        cloud=task.cloud(),
        radius=RADIUS,
        blocks=blocks,
        valid=reference,
        joints=NAMES,
        tilt_deg=task.tilt_deg,
        payload_radius=task.payload_radius,
        origins=ORIGINS,
        signs=SIGNS,
        tcp=TCP,
    )
    return {
        "status": "replayed",
        "carry_rejections": r["carry_rejections"],
        "simd_batches": r["simd_batches"],
        "captured": len(blocks),
        "valid_batches": int(reference.sum()),
        "kernel_ns": times,
        "median_ns_per_batch": float(np.median(times) / len(blocks)),
    }


def benchmark(args, selected):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = hashlib.sha256()
    for module in sorted(Path(__file__).parent.glob("*.py")):
        source.update(module.read_bytes())
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    inputs = hashlib.sha256()
    for task in selected:
        inputs.update(task.name.encode())
        inputs.update(task.q.tobytes())
        inputs.update(task.cloud().tobytes())
        inputs.update(np.asarray([task.tilt_deg, task.payload_radius], dtype="<f8").tobytes())
    metadata = {
        "workload_sha256": inputs.hexdigest(),
        "args": vars(args),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
        "python_source_sha256": source.hexdigest(),
        "width": _vamp.width,
        "suite_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(Path(_vamp.__file__).read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    rows = []
    responses = []
    with (out / "results.jsonl").open("w") as fp:
        for task in selected:
            if args.command != "dynamic":
                world, setup = prepare(task)
                payload_check = None
                if task.tilt_deg and args.command == "static":
                    start = perf_counter_ns()
                    payload_check = (task, cKDTree(task.cloud()))
                    setup["verification_index_ns"] = perf_counter_ns() - start
            for seed in range(args.seed, args.seed + args.seeds):
                for repeat in range(args.repeat):
                    file = out / f"{task.name}-s{seed}-r{repeat}.npz"
                    info = {
                        "case": task.name,
                        "seed": seed,
                        "repeat": repeat,
                        "budget": args.budget,
                    }
                    if args.command == "kernel":
                        info.update(setup)
                        info.update(kernel(world, task, args, seed, file))
                    else:
                        arrivals = []
                        if args.command == "dynamic":
                            path, ts, events, result = rollout(
                                task, seed, args.budget, args.cycles, args.deadline_ms, args.ticks
                            )
                            info.update(result)
                            responses.extend(e["response_ns"] for e in events)
                            arrivals = [e["arrival_s"] for e in events if "arrival_s" in e]
                            file.with_suffix(".json").write_text(
                                json.dumps(events, indent=2) + "\n"
                            )
                        else:
                            path, result = plan(
                                world,
                                *task.q,
                                task.mobile,
                                seed,
                                args.budget,
                                payload_check=payload_check,
                            )
                            info.update(setup)
                            info.update(result)
                            if path is not None:
                                info.update(metrics(path))
                                ts = np.r_[0, np.cumsum(duration(path))]
                        if path is not None:
                            np.savez_compressed(
                                file,
                                case=task.name,
                                q=path,
                                t=ts,
                                arrivals=arrivals,
                                dynamic=args.command == "dynamic",
                                joints=NAMES,
                            )
                        else:
                            file = None
                    info["artifact"] = file.name if file else None
                    print(json.dumps(info, allow_nan=False), file=fp, flush=True)
                    rows.append(info)
                    print(task.name, seed, repeat, info["status"], flush=True)
    summary = {"status": dict(Counter(r["status"] for r in rows))}
    for key in ("plan_ns", "solve_ns", "median_ns_per_batch"):
        if key in rows[0]:
            summary[key] = dict(
                zip(["p50", "p95", "p99"], np.percentile([r[key] for r in rows], [50, 95, 99]))
            )
    if args.command == "static":
        solved = [r for r in rows if r["status"] == "solved"]
        if solved:
            for key in ("solve_ns", "plan_ns"):
                times = np.array([r[key] for r in solved]) / 1e6
                summary["successful_" + key[:-3] + "_ms"] = {
                    "mean": float(times.mean()),
                    "median": float(np.median(times)),
                    "p95": float(np.percentile(times, 95)),
                    "over_1s": int((times >= 1000).sum()),
                }
    if args.command == "dynamic":
        summary["response_ns"] = dict(
            zip(["p50", "p95", "p99"], np.percentile(responses, [50, 95, 99]))
        )
        summary.update(
            invalidations=sum(r["invalidations"] for r in rows),
            searches=sum(r["searches"] for r in rows),
            placements=sum(r["placements"] for r in rows),
            ticks=sum(r["ticks"] for r in rows),
            deadline_misses=sum(r["deadline_misses"] for r in rows),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("view", help="play a saved trajectory in PyBullet")
    view.add_argument("path", type=Path)
    view.add_argument("--save", type=Path, help="headless .png or .gif")
    style = view.add_mutually_exclusive_group()
    style.add_argument(
        "--cloud", action="store_true", default=True, help="show point clouds (default)"
    )
    style.add_argument("--solid", dest="cloud", action="store_false", help="show solid geometry")
    view.add_argument(
        "--opacity", type=float, default=0.65, help="point opacity from 0 to 1 (default 0.65)"
    )
    for name in ("static", "dynamic", "kernel"):
        sub = commands.add_parser(name)
        sub.add_argument("--suite", choices=("hard", "baseline"), default="hard")
        if name == "dynamic":
            sub.add_argument("--cycles", type=int, default=2)
            sub.add_argument("--ticks", type=int, default=160)
            sub.add_argument("--deadline-ms", type=float, default=50)
            sub.set_defaults(scene="cowork")
        else:
            sub.add_argument("--scene", choices=SCENES + ("all",), default="all")
        if name == "kernel":
            sub.add_argument("--passes", type=int, default=10)
        sub.add_argument("--mode", choices=["fixed", "mobile", "both"], default="both")
        sub.add_argument("--variant", choices=["all", *map(str, range(12))], default="0")
        sub.add_argument("--budget", type=int)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--seeds", type=int, default=1, help="number of consecutive seeds")
        sub.add_argument("--repeat", type=int, default=1, help="repeat each identical seed")
        sub.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "view":
        from .viewer import play

        if args.save and args.save.suffix not in (".png", ".gif"):
            parser.error("headless output supports .png or .gif")
        if not 0 <= args.opacity <= 1:
            parser.error("opacity must be between 0 and 1")
        play(args.path, args.save, args.cloud, args.opacity)
        return
    hard = args.suite == "hard"
    if args.out is None:
        args.out = Path("results") / (("hard-" if hard else "") + args.command)
    if args.budget is None:
        args.budget = (
            (12000 if hard else 500) if args.command == "dynamic" else (4000000 if hard else 5000)
        )
    if (
        not 0 <= args.seed < args.seed + args.seeds <= 2**32
        or not 1 <= args.budget <= 5000000
        or any(getattr(args, k, 1) < 1 for k in ("repeat", "cycles", "ticks", "passes"))
    ):
        parser.error("use positive counts, 32-bit unsigned seeds and budget <= 5000000")
    if args.command == "dynamic" and not 0 < args.deadline_ms <= 100:
        parser.error("deadline must be within the 100 ms tick")
    selected = [
        t
        for t in tasks(args.suite)
        if args.scene in ("all", t.scene)
        and not (hard and args.scene == "all" and t.scene == "cowork")
        and args.mode in ("both", "mobile" if t.mobile else "fixed")
        and args.variant in ("all", str(t.variant))
    ]
    if not selected:
        parser.error("No matching case. Hard variants are 0–1 for furniture and 0–3 for cowork.")
    benchmark(args, selected)


if __name__ == "__main__":
    main()
