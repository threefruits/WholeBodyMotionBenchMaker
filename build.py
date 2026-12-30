"""Build only the header-based VAMP adapter. The Autolife trees stay read-only."""

import hashlib
import os
import subprocess
import sysconfig
from pathlib import Path

import pybind11

ROOT = Path(__file__).resolve().parent
PLANNING = Path(
    os.environ.get("AUTOLIFE_PLANNING", ROOT / "third_party" / "Autolife-Planning")
).resolve()


def dependency(name, repo, commit):
    for path in PLANNING.glob(f"build/*/_deps/{name}-src"):
        if (path / ".git").exists() and subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip() == commit:
            return path
    path = ROOT / ".build" / name
    path.mkdir(exist_ok=True, parents=True)
    if not (path / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    if subprocess.run(["git", "cat-file", "-e", commit], cwd=path, check=False).returncode:
        subprocess.run(
            ["git", "fetch", "--depth=1", f"https://github.com/{repo}.git", commit],
            cwd=path,
            check=True,
        )
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=path, check=True)
    return path


def capt_overlay(vamp):
    """Correct the sorted split in the pinned Autolife VAMP header locally."""
    name = "vamp/collision/capt.hh"
    src = (vamp / name).read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "afcf0f2a7dbcc89366167a1d2ac1b2b7e1c57f83a46d8c03199d84e84da83e13"
    ):
        raise SystemExit(
            "CAPT header differs. Use VAMP 8f86004 or review the split fix in build.py."
        )
    # median_partition sorts ascending. The left points overlapping the right
    # cell form a suffix ending at the median. Upstream copies a prefix and
    # drops the whole suffix when the first point is far from the split.
    # Include point inflation in BOTH directions, as at the leaf.
    text = src.decode()
    begin = text.index("                std::vector<uint32_t> hi_afford")
    end = text.index("                const uint8_t next_d", begin)
    text = (
        text[:begin]
        + """
                std::vector<uint32_t> hi_afford, lo_afford;
                const auto middle = frame.points_begin + next_width;
                const auto end = frame.points_begin + frame.how_many_points;
                const auto overlaps = [&](uint32_t id, bool high) {
                    const float d = points[id][frame.d] - test;
                    return high ? d >= -max_affordance_l1 : d <= max_affordance_l1;
                };
                for (const auto id : frame.afford) {
                    if (overlaps(id, true)) hi_afford.push_back(id);
                    if (overlaps(id, false)) lo_afford.push_back(id);
                }
                for (auto i = middle; i > frame.points_begin; ) {
                    auto id = argsort[--i];
                    if (!overlaps(id, true)) break;
                    hi_afford.push_back(id);
                }
                for (auto i = middle; i < end; ++i) {
                    auto id = argsort[i];
                    if (!overlaps(id, false)) break;
                    lo_afford.push_back(id);
                }
    """
        + text[end:]
    )
    overlay = ROOT / ".build" / "include"
    target = overlay / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return overlay


if __name__ == "__main__":
    if not (PLANNING / "ext/ompl_vamp/robot/autolife.hh").is_file():
        raise SystemExit(
            f"Missing Autolife model in {PLANNING}. Run "
            "git submodule update --init third_party/Autolife-Planning "
            "or set AUTOLIFE_PLANNING to a complete checkout."
        )
    vamp = PLANNING / "third_party/vamp/src/impl"
    if not (vamp / "vamp/planning/rrtc.hh").is_file():
        raise SystemExit(
            f'Missing VAMP. Run git -C "{PLANNING}" submodule update --init third_party/vamp'
        )
    includes = [
        capt_overlay(vamp),
        vamp,
        PLANNING / "ext/ompl_vamp",
        os.environ.get("EIGEN_INCLUDE", "/usr/include/eigen3"),
        dependency("pdqsort", "orlp/pdqsort", "b1ef26a55cdb60d236a5cb199c4234c704f46726"),
        dependency("nigh", "kavrakilab/nigh", "97130999440647c204e0265d05a997dbd8da4e70") / "src",
        pybind11.get_include(),
        sysconfig.get_path("include"),
    ]
    target = ROOT / "wbbench" / ("_vamp" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O2",
            "-Wno-ignored-attributes",
            "-DNDEBUG",
            "-march=x86-64-v3",
            "-fvisibility=hidden",
            "-shared",
            "-fPIC",
            *(f"-I{d}" for d in includes),
            str(ROOT / "adapter.cpp"),
            "-o",
            str(target.with_suffix(".tmp")),
        ],
        check=True,
    )
    target.with_suffix(".tmp").replace(target)
    print(target)
