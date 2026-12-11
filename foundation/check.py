"""NOOA foundation check: the rules every change must pass before review.

    python -m foundation.check          # lint, type ratchet, quick tests
    python -m foundation.check --quick  # lint and type ratchet only (CI on push to main)
    python -m foundation.check --full   # also every offline test (CI on PRs, nightly)
    python -m foundation.check --update-baseline   # after fixing type errors

The agent harness runs the default check on every candidate before acceptance.
See CONTRIBUTING.md for who runs what. Only Jordan changes these rules
(harness-foundation.json protects foundation/). New rules come from mistakes
that agents repeat: see /pstack:correct.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
BASELINE = HERE / "mypy-baseline.json"
SOURCES = ["robot", "car", "detector", "frontend", "foundation"]
# Quick, deterministic tests against the simulated Perceptor (robot/fake_rosbridge.py),
# each under 20 s on MIC-743. The slow ones (agent, scan, recovery, ...) run in CI.
FAST_TESTS = [
    "robot.test.test_geometry", "robot.test.test_skills", "robot.test.test_find_person",
    "robot.test.test_agent_limits", "robot.test.test_multi_user_queue", "robot.test.test_offline_agent",
    "robot.test.test_patrol_runs", "robot.test.test_scheduler", "robot.test.test_voice",
    "robot.test.test_wall_match", "robot.test.test_web", "robot.test.test_patrol",
    "robot.test.test_memory", "robot.test.test_object_nav",
]
# Every offline test: no robot, no model server, no camera. eval_* scripts need a live model.
FULL_TESTS = sorted("robot.test." + p.stem for p in (ROOT / "robot" / "test").glob("test_*.py"))


# Tests write runs/... under the project root (robot/paths.py has no way to move it), so they run in a
# throwaway copy: the check must never change the checkout it verifies (the harness rejects that).
COPY_IGNORE = shutil.ignore_patterns(".git", "runs", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache",
                                     "DEMO VIDEO", "node_modules")


def run(label, command, timeout=600, report=True, cwd=ROOT):
    started = time.time()
    process = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    output = (process.stdout + process.stderr).strip()
    if report:
        print(f"[{'ok' if process.returncode == 0 else 'FAIL'}] {label} ({time.time() - started:.0f}s)")
        if process.returncode:
            print(output[-6000:])
    return process.returncode == 0, output


def lint():
    # `uv run --with-requirements` installs ruff in an overlay env that `python -m ruff` cannot see,
    # but uv puts that env on PATH; prefer the interpreter's own bin directory, then PATH.
    ruff = shutil.which("ruff", path=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    command = [ruff] if ruff else [sys.executable, "-m", "ruff"]
    return run("ruff", [*command, "check", "--no-cache", "--config", str(HERE / "ruff.toml"), *SOURCES])[0]


def type_errors():
    with tempfile.TemporaryDirectory() as cache:
        _, output = run("mypy", [sys.executable, "-m", "mypy", "--config-file", str(HERE / "mypy.ini"),
                                           "--cache-dir", cache, "--no-error-summary", *SOURCES], report=False)
    counts = Counter()
    for line in output.splitlines():
        match = re.match(r"^([^:]+\.py):\d+: error:", line)
        if match:
            counts[match.group(1)] += 1
    return counts, output


def types():
    """Type errors may only go down: a file with more errors than its baseline fails."""
    counts, output = type_errors()
    baseline = json.loads(BASELINE.read_text())
    worse = {path: (baseline.get(path, 0), count) for path, count in counts.items() if count > baseline.get(path, 0)}
    if worse:
        print("[FAIL] mypy: these files gained type errors (baseline -> now):")
        for path, (before, now) in sorted(worse.items()):
            print(f"  {path}: {before} -> {now}")
            print("\n".join(line for line in output.splitlines() if line.startswith(path + ":"))[-3000:])
        print("Fix the new errors; do not edit foundation/mypy-baseline.json.")
        return False
    print(f"[ok] mypy: {sum(counts.values())} known errors, none new")
    return True


def tests(names):
    passed = True
    with tempfile.TemporaryDirectory(prefix="nooa-check-") as temp:
        copy = Path(temp) / "project"
        shutil.copytree(ROOT, copy, ignore=COPY_IGNORE, symlinks=True)
        for name in names:
            passed = run(name, [sys.executable, "-B", "-m", name], timeout=400, cwd=copy)[0] and passed
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run every offline test")
    parser.add_argument("--quick", action="store_true", help="lint and type ratchet only, no tests")
    parser.add_argument("--update-baseline", action="store_true", help="record current type errors (Jordan only)")
    args = parser.parse_args(argv)
    if args.update_baseline:
        counts, _ = type_errors()
        BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n")
        print(f"baseline: {sum(counts.values())} errors in {len(counts)} files")
        return 0
    results = [lint(), types()]
    if not args.quick:
        results.append(tests(FULL_TESTS if args.full else FAST_TESTS))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
