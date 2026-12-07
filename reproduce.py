"""Recompute report figures and tables from the included evaluation episodes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = list(range(0, 1_000_001, 100_000))
DEV_BANK = "21c53ce46ae831526c86c2b4a5add7da5b83b06a9067e1b1552725b879d77f1c"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    for line in (ROOT / "checks/files.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Input hash mismatch: {relative}")


def baseline_and_sensitivity(output):
    baseline = []
    for seed in range(3):
        path = ROOT / f"data/baseline/final_s{seed}_bank30000.csv"
        episodes = read_csv(path)
        if sorted(int(row["env_index"]) for row in episodes) != list(range(100)):
            raise ValueError(f"Unexpected baseline scene list in {path}")
        baseline.append(dict(training_seed=seed, episodes=100, **{
            name: statistics.mean(float(row[name]) for row in episodes)
            for name in ("success_once", "success_at_end", "return")
        }))
    write_csv(output / "baseline_bank30000.csv", baseline)
    groups = defaultdict(list)
    for row in read_csv(ROOT / "data/sensitivity/all_episodes.csv"):
        if row["variant"] == "custom" and int(row["repeat_id"]) == 0:
            groups[int(row["training_seed"]),float(row["k"])].append(row)
    cells = []
    for seed in range(3):
        for k in (0.5, 0.75, 1.0, 1.25, 1.5):
            group = groups.pop((seed, k))
            if sorted(int(row["env_index"]) for row in group) != list(range(100)):
                raise ValueError(f"Incomplete sensitivity cell, seed={seed}, k={k}")
            cells.append(dict(training_seed=seed, k=k, episodes=100, **{
                name: statistics.mean(float(row[name]) for row in group)
                for name in ("success_once", "success_at_end", "return")
            }))
    if groups:
        raise ValueError(f"Unexpected sensitivity cells: {list(groups)}")
    write_csv(output / "baseline_sensitivity_bank20000.csv", cells)


def development(output):
    groups = defaultdict(list)
    for row in read_csv(ROOT / "data/development/nominal_episodes.csv"):
        key = row["arm"], int(row["training_seed"]), int(row["checkpoint_step"])
        if row["bank_sha256"] != DEV_BANK or int(row["episode_len"]) != 50:
            raise ValueError(f"Unexpected development episode {key}")
        groups[key].append(row)
    records = []
    auc_rows = []
    for arm in "BMA":
        for seed in range(3):
            curve = []
            for step in STEPS:
                episodes = groups.pop((arm, seed, step))
                if sorted(int(x["env_index"]) for x in episodes) != list(range(100)):
                    raise ValueError(f"Incomplete coverage: {arm}, {seed}, {step}")
                rates = {key: statistics.mean(float(x[key]) for x in episodes)
                         for key in ("success_once", "success_at_end", "return")}
                curve.append(rates["success_once"])
                records.append(dict(arm=arm, training_seed=seed, checkpoint_step=step,
                                    episodes=len(episodes), **rates))
            auc = sum((y0 + y1) / 2 * (x1 - x0) for x0, x1, y0, y1
                      in zip(STEPS, STEPS[1:], curve, curve[1:])) / STEPS[-1]
            auc_rows.append(dict(arm=arm, training_seed=seed, auc_success_once=auc))
    if groups:
        raise ValueError(f"Unexpected groups: {list(groups)}")
    for new, old in [(records, "nominal_learning_curve_per_seed.csv"),
                     (auc_rows, "nominal_auc_and_runtime_per_seed.csv")]:
        reference = read_csv(ROOT / "checks" / old)
        if len(reference) != len(new):
            raise ValueError(f"Incorrect length in {old}")
        for row, expected in zip(new, reference):
            if row["arm"] != expected["arm"] or int(expected["training_seed"]) != row["training_seed"]:
                raise ValueError(f"Incorrect identity in {old}")
            for key in row.keys() - {"arm", "training_seed"}:
                if not math.isclose(float(row[key]), float(expected[key]), rel_tol=0, abs_tol=1e-8):
                    raise ValueError(f"Mismatch in {old} for {key}: {row}")
        write_csv(output / old, new)
    return auc_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    verify_inputs()
    baseline_and_sensitivity(output)
    subprocess.run([sys.executable, str(ROOT / "simulation/friction/validate_physics.py"),
                    "--probe-dir", str(ROOT / "data/sensitivity/forward"),
                    "--reverse-dir", str(ROOT / "data/sensitivity/reverse"),
                    "--output", str(output / "physics_probe_validation.json")],
                   check=True, stdout=subprocess.DEVNULL)
    auc = development(output)
    subprocess.run([sys.executable, str(ROOT / "analysis/summarize_heldout.py"),
                    "--run", str(ROOT / "data/final"),
                    "--dev-csv", str(ROOT / "data/development/final_friction_per_seed_B_M_A.csv"),
                    "--output-dir", str(output)], check=True)
    for reference in sorted((ROOT / "checks").glob("*.csv")):
        if reference.name.startswith(("nominal_", "final_source_")):
            continue
        if read_csv(output / reference.name) != read_csv(reference):
            raise ValueError(f"Mismatch with archived official table: {reference.name}")
    subprocess.run([sys.executable, str(ROOT / "analysis/report_figures.py"), "--out", str(output)], check=True)
    summary = json.loads((output / "summary.json").read_text())
    print("arm  success_once  success_at_end  nominal_development_AUC")
    for arm in "BMA":
        metrics = summary["arms"][arm]
        auc_mean = statistics.mean(row["auc_success_once"] for row in auc if row["arm"] == arm)
        print(f"{arm}    {metrics['success_once']['mean']:10.2%}  "
              f"{metrics['success_at_end']['mean']:14.2%}  {auc_mean:23.2%}")
    print(f"Verified 9,900 development episodes and 4,500 complete final episodes; see {output}")


if __name__ == "__main__":
    main()
