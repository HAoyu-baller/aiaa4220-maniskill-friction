"""Portable launcher around the archived training and evaluation code."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "data/inputs"
SIM = ROOT / "simulation"
PLAN = json.loads((ROOT / "data/final/protocol.json").read_text())
KS = tuple(PLAN["k_grid"])


def ensure_hash(file, expected):
    actual = hashlib.sha256(file.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {file}")


def train_config(arm, seed, project, target, name, env):
    official = project / "ManiSkill/examples/baselines/ppo/ppo.py"
    bank = INPUTS / "dev_bank.pt"
    if arm == "B":
        command = [SIM / "baseline/run_ppo_logged.py", "--env-id", "PushCube-v1",
                   "--exp-name", name, "--seed", seed, "--num-envs", 200, "--num-steps", 20,
                   "--total-timesteps", 1000000, "--num-minibatches", 32, "--update-epochs", 4,
                   "--num-eval-envs", 100, "--num-eval-steps", 50, "--eval-freq", 25,
                   "--no-eval-partial-reset", "--eval-reconfiguration-freq", 1,
                   "--no-capture-video", "--no-track", "--save-model"]
        env.update(BASELINE_STATE_BANK=str(bank), BASELINE_TRAINING_SEED=str(seed),
                   BASELINE_EPISODES_CSV=str(target / "episodes.csv"))
        return command
    initial = INPUTS / f"init_s{seed}/ckpt_1.pt"
    protocol = json.loads((ROOT / f"config/{arm}_protocol.portable.json").read_text())
    expected = protocol["initialization"]["source_file_sha256_by_seed"]
    ensure_hash(initial, expected[str(seed)] if isinstance(expected, dict) else expected[seed])
    return [SIM / "friction/run_ppo_friction_logged.py", "--mode", "train", "--seed", seed,
            "--variant", arm, "--output-dir", target, "--project-dir", project, "--official-ppo", official,
            "--friction-env", SIM / "friction/friction_env.py", "--dev-bank", bank,
            "--initial-checkpoint", initial, "--exp-name", name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "evaluate-dev", "evaluate-final"))
    parser.add_argument("--arm", choices=("B", "M", "A"), required=True)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    parser.add_argument("--workdir", type=Path, required=True, help="Contains the pinned ManiSkill checkout")
    parser.add_argument("--out", type=Path, required=True, help="Fresh path to output logs or one evaluation cell")
    parser.add_argument("--k", type=float, choices=KS, default=1.0)
    parser.add_argument("--stock", action="store_true", help="Use the official nominal environment on the development bank")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate this new checkpoint (default: archived final model)")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs and print command without launching")
    args = parser.parse_args()
    training = args.operation == "train"
    is_final = args.operation == "evaluate-final"
    if args.stock and (args.k != 1 or args.operation != "evaluate-dev"):
        parser.error("--stock is only valid for nominal development evaluation at k=1")
    if training and (args.checkpoint is not None or args.k != 1):
        parser.error("The training distribution and initial weights are fixed by --arm and --seed")
    root = args.workdir.resolve()
    target = args.out.resolve()
    name = target.name
    env = dict(os.environ, MS_PROJECT_DIR=str(root))
    if training:
        command = train_config(args.arm, args.seed, root, target, name, env)
        if (root / "runs" / name).exists():
            raise FileExistsError(f"Choose an unused output basename (PPO run name): {name}")
    else:
        checkpoint = (args.checkpoint or INPUTS / f"{args.arm}_s{args.seed}_final.pt").resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if args.checkpoint is None:
            model = next(m for m in PLAN["checkpoints"] if m["arm"] == args.arm and m["seed"] == args.seed)
            ensure_hash(checkpoint, model["sha256"])
        evaluator = SIM / ("final/evaluate_heldout.py" if is_final else "friction/evaluate_friction.py")
        bank = INPUTS / ("fresh_final_40000.pt" if is_final else "dev_bank.pt")
        command = [evaluator, "--variant", "stock" if args.stock else "custom",
                   "--seed", args.seed, "--k", args.k, "--repeat-id", 0,
                   "--output-dir", target, "--checkpoint", checkpoint, "--bank", bank]
    command = [sys.executable, "-u", *map(str, command)]
    if target.exists():
        raise FileExistsError(f"Choose a fresh result directory: {target}")
    if args.dry_run:
        print(shlex.join(command))
        return
    official = root / "ManiSkill/examples/baselines/ppo/ppo.py"
    ensure_hash(official, PLAN["official_ppo_sha256"])
    commit = subprocess.check_output(["git", "-C", str(root/"ManiSkill"), "rev-parse", "HEAD"], text=True).strip()
    if commit != PLAN["commit"]:
        raise ValueError(f"Upstream checkout is at {commit}, expected {PLAN['commit']}")
    if subprocess.check_output(["git","-C",str(root/"ManiSkill"),"diff","HEAD","--"],text=True):
        raise ValueError("Use a clean pinned simulator checkout")
    if training and args.arm == "B":
        target.mkdir(parents=True, exist_ok=False)
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
