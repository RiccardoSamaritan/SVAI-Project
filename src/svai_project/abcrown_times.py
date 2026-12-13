"""Internal alpha,beta-CROWN times, read from the logs in results/abcrown/.

The wall-clock times in runs.jsonl include the start of a Python process and the loading of
the network (several seconds per instance). abcrown prints its own verification time after the
result ("Result: unsat" then "Time: 2.32"): that is the time to compare with the MILP.

One row per instance (a .log file): net, property, run (main or scan), cell, race, tau, level,
result and internal time. Run `python -m svai_project.abcrown_times`; writes
results/abcrown_times.csv. Standard library only, so it also runs without the project environment.
"""
import csv
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
LOGS = RESULTS_DIR / "abcrown"
OUT = RESULTS_DIR / "abcrown_times.csv"

# File stems written by abcrown_run.run_box:
#   {net}_{prop}_c{cell}[_r{race}]            run.py, P2 and P3
#   {net}_P1_c{cell}_t{tau}                   run.py, P1
#   {net}_{prop}_scan_c{cell}_{level}[_r{race}]  scan.py
STEM = re.compile(r"^(?P<net>f[SB])_(?P<prop>P[123])_(?P<scan>scan_)?c(?P<cell>\d+)"
                  r"(?:_(?P<level>cell|juv_free|\d+x\d+))?(?:_t(?P<tau>[\d.]+))?(?:_r(?P<race>\d))?$")
RESULT = re.compile(r"^Result: (\w+)\s*$")
TIME = re.compile(r"^Time: ([\d.eE+-]+)\s*$")  # the bare number, not the "Time: adv_check ..." lines


def parse(log: Path) -> dict:
    m = STEM.match(log.stem)
    row = {"file": log.stem, **({k: v or "" for k, v in m.groupdict().items()} if m else {})}
    row["run"] = "scan" if row.pop("scan", "") else "main"
    result = time = ""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        r = RESULT.match(line)
        if r:
            result = r.group(1)
            for nxt in lines[i + 1:i + 4]:
                t = TIME.match(nxt)
                if t:
                    time = t.group(1)
                    break
    return row | {"result": result, "internal_time": time}


def main() -> None:
    rows = [parse(p) for p in sorted(LOGS.glob("*.log"))]
    cols = ["file", "run", "net", "prop", "cell", "race", "tau", "level", "result", "internal_time"]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    unparsed = sum(1 for r in rows if not r.get("net"))
    no_time = sum(1 for r in rows if not r["internal_time"])
    print(f"wrote {OUT}: {len(rows)} instances, {unparsed} unparsed names, {no_time} without a time")


if __name__ == "__main__":
    main()
