#!/usr/bin/env python3
"""Summary of the weak scaling runs, read from logs/<machine>/x<N>.txt.

    python3 collect.py                # all the machines
    python3 collect.py a100           # only one
    python3 collect.py --csv ws.csv   # also writes a CSV file

Efficiency = loop time of the smallest N / loop time of N. The initialization (restart, replication, first
neighbor lists) is not in the loop time. "itf/N" = interfaces per copy at the last step: it must not depend on N.
"""
import argparse
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# columns: name in the profiling summary (first occurrence inside the time loop)
OPERATORS = {
    "force": "compute_force",
    "update": "check_and_update_particles",
    "rebuild": "update_particles_full",
    "ghost": "ghost_update_rq",
}


def read_log(path):
    r = {"status": "running", "log": os.path.relpath(path, HERE)}
    steps = []  # (step, particles, interfaces)
    in_loop = False
    with open(path, errors="replace") as f:
        for line in f:
            if m := re.match(r"MPI\s+:\s+(\d+)", line):
                r["mpi"] = int(m.group(1))
            elif m := re.match(r"OpenMP\s+:\s+(\d+)", line):
                r["omp"] = int(m.group(1))
            elif re.match(r"\s+\d+\s+\d\.\d+e[+-]\d+\s+\d+\s", line):
                t = line.split()
                steps.append((int(t[0]), int(t[2]), int(t[-1])))
            elif re.search(r"cuda error|srun: error|CANCELLED|out.of.memory|oom.kill|Aborted|\[ERROR", line, re.I):
                r["status"] = "FAILED"
            elif "queued and waiting" in line and r["status"] == "running":
                r["status"] = "queued"
            elif "has been allocated" in line and r["status"] == "queued":
                r["status"] = "running"
            elif m := re.match(r"\s+(\w+) \.*\s*(\d\.\d+e[+-]\d+)\s*(?:\([^)]*\))?\s+\S+\s+(\S+)\s+(\d+)\s", line):
                name, ms, count = m.group(1), float(m.group(2)), int(m.group(4))
                if name == "loop":
                    in_loop = True
                    r["loop"] = ms / 1000
                elif name == "input_data":
                    r["read"] = ms / 1000
                elif in_loop:
                    for col, op in OPERATORS.items():
                        if name == op and col not in r:
                            r[col] = ms / 1000
                            if col == "rebuild":
                                r["nreb"] = count
    if steps:
        r["particles"] = steps[-1][1]
        r["steps"] = steps[-1][0] - steps[0][0]
        r["interfaces"] = steps[-1][2]
    if r["status"] != "FAILED":
        if "loop" in r:
            r["status"] = "ok"
        elif not steps and r["status"] == "running":
            r["status"] = "init"
    return r


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("machines", nargs="*", help="default: all the directories of logs/")
ap.add_argument("--csv", help="output CSV file")
args = ap.parse_args()

rows = []
for machine in args.machines or sorted(os.listdir(os.path.join(HERE, "logs"))):
    runs = {}
    for path in glob.glob(os.path.join(HERE, "logs", machine, "x*.txt")):
        if m := re.fullmatch(r"x(\d+)\.txt", os.path.basename(path)):
            runs[int(m.group(1))] = read_log(path)
    ref = next((runs[n] for n in sorted(runs) if runs[n]["status"] == "ok"), None)
    for n in sorted(runs):
        r = runs[n]
        r["machine"], r["N"] = machine, n
        if r["status"] == "ok" and r.get("steps"):
            r["ms/step"] = 1000 * r["loop"] / r["steps"]
            r["Mpart.step/s"] = r["particles"] * r["steps"] / r["loop"] / 1e6
            if ref["steps"] == r["steps"]:
                r["eff %"] = 100 * ref["loop"] / r["loop"]
        if "interfaces" in r:
            r["itf/N"] = r["interfaces"] / n
        rows.append(r)

COLS = [("machine", "s"), ("N", "d"), ("mpi", "d"), ("omp", "d"), ("particles", "d"), ("steps", "d"), ("read", ".1f"),
        ("loop", ".1f"), ("ms/step", ".1f"), ("eff %", ".1f"), ("Mpart.step/s", ".0f"), ("force", ".1f"),
        ("update", ".1f"), ("rebuild", ".1f"), ("nreb", "d"), ("ghost", ".1f"), ("itf/N", ".0f"), ("status", "s")]
table = [[c for c, _ in COLS]] + [[format(r[c], f) if c in r else "-" for c, f in COLS] for r in rows]
width = [max(len(line[i]) for line in table) for i in range(len(COLS))]
for line in table:
    print("  ".join(v.rjust(w) for v, w in zip(line, width)))
print("\nTimes in seconds. rebuild (neighbor lists, migration) is included in update; nreb = number of rebuilds.")

if args.csv:
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, [c for c, _ in COLS], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{args.csv} written")
