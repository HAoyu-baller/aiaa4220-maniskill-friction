"""CPU analysis of the frozen B/M/A policies evaluated on bank 40000."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

ARMS = ("B", "M", "A")
SEEDS = (0, 1, 2)
KS = (.5, .75, 1., 1.25, 1.5)
PAIRS = (("M", "B"), ("A", "M"), ("A", "B"))
PRIMARY = ("success_once", "success_at_end", "return")
METRICS = PRIMARY + ("steps_to_first_success_conditional",)
BANK = "abaddd8956e86a0079900db0fdee9c9ace227c29acdc21ccd9669084cdb74e72"
HORIZON = 50
FOLLOW_UP = 20


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    v = list(values)
    if any(x is None for x in v):
        return dict(mean=None, sample_sd=None, n_training_seeds=len(v),
                    n_defined=sum(x is not None for x in v))
    return dict(mean=statistics.mean(v), sample_sd=statistics.stdev(v),
                n_training_seeds=len(v), n_defined=len(v))


def avg(values):
    v = list(values)
    return statistics.mean(v) if v and all(x is not None for x in v) else None


def delta(left, right):
    return None if left is None or right is None else left - right


def token(k):
    return format(k, "g").replace(".", "p")


def read_cells(root, protocol):
    weights = {(r["arm"], r["seed"]): r["sha256"] for r in protocol["checkpoints"]}
    assert len(weights) == 9 and protocol["bank"]["sha256"] == BANK
    cells, tracks, sources, diagnosis = {}, {}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            for k in KS:
                path = root/"cells"/arm/f"s{seed}_k{token(k)}"
                st = read_json(path/"status.json")
                md = read_json(path/"metadata.json")
                assert st["status"] == md["status"] == "completed"
                assert st["episodes"] == 100 and st["steps"] == 5000
                assert md["bank_sha256"] == BANK and md["bank_metadata"]["master_seed"] == 40000
                assert md["checkpoint_sha256"] == weights[arm, seed] and md["training_seed"] == seed
                assert md["k"] == k and md["variant"] == "custom"
                assert md["source_sha256"] == protocol["source_sha256"]["evaluate_heldout.py"]
                assert md["friction_env_sha256"] == protocol["source_sha256"]["friction_env.py"]
                assert md["official_agent_sha256"] == protocol["official_ppo_sha256"]
                assert md["deterministic"] and not md["parameters_updated"]
                assert md["reconfigure"] and not md["partial_reset"] and not md["auto_reset"]
                assert md["episode_steps"] == HORIZON and md["num_envs"] == 100
                with (path/"episodes.csv").open() as handle:
                    rows = sorted(csv.DictReader(handle), key=lambda r: int(r["env_index"]))
                assert [int(row["env_index"]) for row in rows] == list(range(100))
                assert all(int(row["training_seed"]) == seed and float(row["k"]) == k
                           and int(row["episode_len"]) == HORIZON and row["bank_sha256"] == BANK
                           and row["checkpoint_sha256"] == weights[arm, seed] for row in rows)
                with np.load(path/"trajectory.npz", allow_pickle=False) as tr:
                    ok = tr["success"].astype(bool)
                    xy = np.linalg.norm(tr["cube_pose"][1:, :, :2] - tr["goal_position"][1:, :, :2], axis=2)
                    height = tr["cube_pose"][1:, :, 2]
                    returns = tr["rewards"].sum(axis=0, dtype=np.float64)
                assert ok.shape == xy.shape == height.shape == (50, 100)
                assert np.array_equal(ok, (xy < .1) & (height < .025))
                once, end = ok.any(axis=0), ok[-1]
                first = np.where(once, ok.argmax(axis=0) + 1, -1)
                official_returns = np.array([float(r["return"]) for r in rows])
                assert np.allclose(official_returns, returns, rtol=0, atol=1e-4)
                assert [int(r["success_once"]) for r in rows] == once.astype(int).tolist()
                assert [int(r["success_at_end"]) for r in rows] == end.astype(int).tolist()
                assert [int(r["steps_to_first_success"] or -1) for r in rows] == first.tolist()
                key = arm, seed, k
                cells[key] = dict(arm=arm, training_seed=seed, k=k, episodes=100,
                                  success_once=float(once.mean()), success_at_end=float(end.mean()),
                                  **{"return": float(official_returns.mean())},
                                  steps_to_first_success_conditional=float(first[once].mean()) if once.any() else None)
                tracks[key] = dict(first=first, xy=xy, ok=ok)
                outside, raised = xy[-1] >= .1, height[-1] >= .025
                diagnosis.append(dict(arm=arm, training_seed=seed, k=k, episodes=100,
                    once=int(once.sum()), end=int(end.sum()), once_not_end=int((once & ~end).sum()),
                    once_not_end_outside_xy=int((once & outside).sum()),
                    xy_only=int((once & outside & ~raised).sum()), height_only=int((once & ~outside & raised).sum()),
                    both=int((once & outside & raised).sum())))
                sources.append(dict(arm=arm, training_seed=seed, k=k, path=str(path.relative_to(root)),
                    episodes_sha256=sha(path/"episodes.csv"), trajectory_sha256=sha(path/"trajectory.npz"),
                    metadata_sha256=sha(path/"metadata.json"), checkpoint_sha256=weights[arm, seed]))
    for row in diagnosis:
        assert row["xy_only"] + row["height_only"] + row["both"] == row["once_not_end"]
    return cells, tracks, sources, diagnosis


def load_development(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    cells = {(r["arm"], int(r["training_seed"]), float(r["k"])):
             {m: float(r[m]) if r[m] else None for m in METRICS} for r in rows}
    assert len(cells) == len(rows) == 45 and all(k in cells for k in
        ((a,s,k) for a in ARMS for s in SEEDS for k in KS))
    return cells


def reduce_cells(cells, levels):
    return {(arm, seed): {m: avg(cells[arm, seed, k][m] for k in levels) for m in METRICS}
            for arm in ARMS for seed in SEEDS}


def summarize(cells, levels):
    reduced = reduce_cells(cells, levels)
    arms = {a: {m: stats(reduced[a, seed][m] for seed in SEEDS) for m in METRICS} for a in ARMS}
    contrasts = {}
    for left, right in PAIRS:
        label = f"{left}_minus_{right}"
        contrasts[label] = {}
        for m in METRICS:
            per_seed = {str(s): delta(reduced[left,s][m], reduced[right,s][m]) for s in SEEDS}
            contrasts[label][m] = {**stats(per_seed.values()), "per_seed": per_seed}
    return arms, contrasts


def post_success(tracks):
    cohort, curves = [], []
    for seed in SEEDS:
        for k in KS:
            eligible = np.ones(100, dtype=bool)
            for arm in ARMS:
                first = tracks[arm, seed, k]["first"]
                eligible &= (first >= 1) & (first <= HORIZON - FOLLOW_UP)
            ids = np.flatnonzero(eligible)
            cohort.append(dict(training_seed=seed, k=k, eligible=len(ids), scenes_total=100,
                               scene_ids=" ".join(map(str, ids))))
            for arm in ARMS:
                tr = tracks[arm, seed, k]
                first = tr["first"][ids]
                for lag in range(FOLLOW_UP + 1):
                    idx = first - 1 + lag
                    curves.append(dict(arm=arm, training_seed=seed, k=k, lag=lag, matched_scenes=len(ids),
                        mean_xy_distance_m=float(tr["xy"][idx, ids].mean(dtype=np.float64)) if len(ids) else None,
                        fraction_success=float(tr["ok"][idx, ids].mean()) if len(ids) else None))
    return cohort, curves


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--run", type=Path, required=True)
    parse.add_argument("--dev-csv", type=Path, required=True)
    parse.add_argument("--output-dir", type=Path)
    args = parse.parse_args()
    root = args.run.resolve()
    out = args.output_dir or root/"analysis"
    protocol_file = root/"protocol.json"
    cells, tracks, sources, diagnosis = read_cells(root, read_json(protocol_file))
    dev = load_development(args.dev_csv)
    out.mkdir(parents=True, exist_ok=True)
    arms, pairs = summarize(cells, KS)
    dev_arms, dev_pairs = summarize(dev, KS)
    write_csv(out/"cell_per_seed.csv", list(cells.values()))
    write_csv(out/"five_k_per_seed.csv", [dict(arm=a, training_seed=s, **v)
                                        for (a,s),v in reduce_cells(cells,KS).items()])
    write_csv(out/"five_k_summary.csv", [dict(arm=a, metric=m, **v) for a,t in arms.items() for m,v in t.items()])
    condition, contrasts, pair_seeds, comparison = [], [], [], []
    groups = [(f"k_{token(k)}", (k,)) for k in KS] + [("all_five", KS),
              ("four_stress", tuple(k for k in KS if k != 1.))]
    for group, levels in groups:
        sr, effects = summarize(cells, levels)
        ds, deffects = summarize(dev, levels)
        for arm in ARMS:
            for m in METRICS:
                value = sr[arm][m]
                if len(levels) == 1:
                    condition.append(dict(arm=arm, k=levels[0], metric=m, **value))
                comparison.append(dict(target=arm, group=group, metric=m, dev_mean=ds[arm][m]["mean"],
                    heldout_mean=value["mean"], heldout_minus_dev=delta(value["mean"], ds[arm][m]["mean"])))
        for label, mt in effects.items():
            for m,r in mt.items():
                contrasts.append(dict(comparison=label, group=group, metric=m,
                                      **{key:v for key,v in r.items() if key != "per_seed"}))
                for s,v in r["per_seed"].items():
                    pair_seeds.append(dict(comparison=label, group=group, metric=m, training_seed=s, difference=v))
                comparison.append(dict(target=label, group=group, metric=m, dev_mean=deffects[label][m]["mean"],
                    heldout_mean=r["mean"], heldout_minus_dev=delta(r["mean"], deffects[label][m]["mean"])))
    write_csv(out/"condition_summary.csv", condition)
    write_csv(out/"paired_per_seed.csv", pair_seeds)
    write_csv(out/"paired_summary.csv", contrasts)
    write_csv(out/"dev_vs_heldout.csv", comparison)
    write_csv(out/"terminal_diagnosis.csv", diagnosis)
    cohorts, tracks = post_success(tracks)
    write_csv(out/"post_success_cohort.csv", cohorts)
    write_csv(out/"post_success_distance.csv", tracks)
    counts = {a:{key:sum(r[key] for r in diagnosis if r["arm"] == a)
                 for key in ("episodes","once","end","once_not_end","once_not_end_outside_xy",
                             "xy_only","height_only","both")} for a in ARMS}
    exploratory = dict(window=FOLLOW_UP, first_success_cutoff=HORIZON-FOLLOW_UP,
                       cohort_included=sum(r["eligible"] for r in cohorts), cohort_total=1500,
                       matched_on="training_seed, friction k, scene index; all three arms first succeed by step 30")
    summary = dict(bank=40000, bank_sha256=BANK, training_seeds=list(SEEDS), cells=45, episodes=4500,
                   control_steps=225000, arms=arms, contrasts=pairs, terminal_counts=counts,
                   development=dict(bank=20000, arms=dev_arms, contrasts=dev_pairs,
                                    source=args.dev_csv.name, sha256=sha(args.dev_csv)),
                   primary="M_minus_B, all five k equally weighted within each training seed, success_once",
                   ablation="A_minus_M, same estimator", secondary_comparison="A_minus_B",
                   aggregation="Average each seed across five condition means, then report mean and sample SD (n=3). Probabilities are fractions. Conditional first-success means require a defined value for every included k. Counts are descriptive.",
                   exploratory_post_arrival=exploratory, protocol_sha256=sha(protocol_file))
    write_json(out/"summary.json", summary)
    write_csv(out/"sources.csv", sources)
    from heldout_figures import draw_figures
    draw_figures(out, condition, summary, tracks)
    print(json.dumps(dict(status="completed", episodes=4500, output=str(out), primary=pairs["M_minus_B"]["success_once"])))


if __name__ == "__main__":
    main()
