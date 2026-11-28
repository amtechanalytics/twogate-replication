#!/usr/bin/env python3
"""Recomputes the result tables from the stored run records and compares them with the stored tables.
CSV tables must match byte for byte. JSON files hold unrounded numbers, so they must match to 9 significant digits.

  python3 reproduce.py             both runs (a few seconds each); Python 3.10+ standard library only
  python3 reproduce.py --study5    also re-runs the offline Study 5 analysis (several minutes)

Nothing is downloaded and no model is called. Work happens in a temporary folder; the repository is not changed.
"""
import filecmp
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL_TOL = 1e-9
RUNNER = (
    "import os, sys\n"
    "root = sys.argv[1]\n"
    "os.environ['RH_ROOT'] = root\n"
    "os.chdir(root)\n"
    "sys.path.insert(0, root)\n"
    "from paper import analysis\n"
    "analysis.analyze(None, 'full')\n"
)


def json_diff(a, b, path=""):
    """Differences between two JSON values; floats are equal when they agree to REL_TOL (about 9 significant digits)."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return [] if a == b and type(a) is type(b) else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-300) else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys differ"] if list(a) != list(b) else []
        for k in a:
            if k in b:
                out += json_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths differ"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in json_diff(x, y, f"{path}[{i}]")]
    return [f"{path}: {a!r} != {b!r}"]


def compare(stored: Path, fresh: Path):
    """Returns (number of files, files that differ, files equal only up to float rounding, detail lines)."""
    names = sorted(p.name for p in stored.iterdir() if p.is_file())
    bad, close, detail = [], [], []
    for n in names:
        if (fresh / n).is_file() and filecmp.cmp(stored / n, fresh / n, shallow=False):
            continue
        if n.endswith(".json") and (fresh / n).is_file():
            d = json_diff(json.loads((stored / n).read_text()), json.loads((fresh / n).read_text()))
            if not d:
                close.append(n)
                continue
            detail += [f"    {n}{x}" for x in d[:12]]
        bad.append(n)
    return len(names), bad, close, detail


def report(label, n, bad, close, detail) -> bool:
    msg = f"{label}: {n} tables recomputed, {n - len(bad) - len(close)} identical byte for byte"
    if close:
        msg += f", {len(close)} equal to 9 significant digits ({', '.join(close)}: unrounded numbers, last digits depend on the machine's maths library)"
    if bad:
        msg += f"; differ: {', '.join(bad)}"
    print(msg)
    for line in detail:
        print(line)
    return not bad


def run_tables(run: str, work: Path) -> bool:
    src, dst = HERE / run, work / run
    for part in ("paper", "config", "rh", "runs"):
        shutil.copytree(src / part, dst / part)
    (dst / "results").mkdir()
    r = subprocess.run([sys.executable, "-I", "-B", "-c", RUNNER, str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{run}: the analysis stopped\n{r.stderr[-2000:]}")
        return False
    return report(run, *compare(src / "results", dst / "results"))


def run_study5(work: Path) -> bool:
    ok = True
    env = dict(os.environ, RH_ROOT=str(HERE / "run4"))
    for kind in ("locked", "any"):
        out = work / f"study5_{kind}"
        r = subprocess.run([sys.executable, "-B", str(HERE / "study5" / "study5.py"), str(HERE / "run4" / "runs" / "full" / "tg"),
                            str(HERE / "run4"), str(out), kind], capture_output=True, text=True, env=env, cwd=str(work))
        if r.returncode != 0:
            print(f"study5 ({kind}): stopped\n{r.stderr[-2000:]}")
            ok = False
            continue
        ok = report(f"study5 ({kind})", *compare(HERE / "study5" / f"out_{kind}", out)) and ok
    return ok


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="reproduce-"))
    try:
        ok = all([run_tables("run4", work), run_tables("run5", work)])
        if "--study5" in sys.argv[1:]:
            ok = run_study5(work) and ok
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("REPRODUCE OK: every recomputed table matches the stored one" if ok else "REPRODUCE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
