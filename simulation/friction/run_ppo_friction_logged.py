"""Observe the unchanged official PPO, changing only its training task factory.

Default --mode prepare writes a CPU-only plan. --mode initialize builds the
scenes and restores archived, UNTRAINED baseline ckpt_1 weights, then exits
before any policy/environment training step. Only --mode train trains.

The archived baseline ckpt_1 was written at global_step=0, before the first
rollout/optimizer update (pinned official PPO lines 271--299). Never substitute
the trained final_ckpt. All optimizer state is newly constructed by official PPO.
"""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time

from domain_spec import make_domain_spec, write_domain_spec


OFFICIAL_PPO_SHA256 = "3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0"
FROZEN_ENV_SHA256 = "92e17089ea395eda3da3fc057f003ede54aa1d475f9f90298a6ac90766d57320"
DEV_BANK_SHA256 = "21c53ce46ae831526c86c2b4a5add7da5b83b06a9067e1b1552725b879d77f1c"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "initialize", "train"], default="prepare")
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--variant", choices=["M", "A"], default="M")
    parser.add_argument("--low", type=float)
    parser.add_argument("--high", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path,
                        default=Path(os.environ.get("MS_PROJECT_DIR", ".")))
    parser.add_argument("--official-ppo", type=Path)
    parser.add_argument("--friction-env", type=Path,
                        default=Path(__file__).resolve().parent.parent / "friction_phase2/friction_env.py")
    parser.add_argument("--dev-bank", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path,
                        default=(Path(os.environ["PHASE3_INITIAL_CHECKPOINT"])
                                 if os.environ.get("PHASE3_INITIAL_CHECKPOINT") else None))
    parser.add_argument("--exp-name")
    parser.add_argument("ppo_args", nargs=argparse.REMAINDER,
                        help="Optional -- then baseline-identical official flags; explicit4000/12000-step engineering smoke allowed")
    return parser.parse_args()


def official_command(args, official, initial, run_name):
    values = {
        "--env-id": "PushCube-v1", "--seed": str(args.seed), "--exp-name": run_name,
        "--checkpoint": str(initial), "--num-envs": "200", "--num-steps": "20",
        "--total-timesteps": "1000000", "--num-minibatches": "32", "--update-epochs": "4",
        "--num-eval-envs": "100", "--num-eval-steps": "50", "--eval-freq": "25",
        "--eval-reconfiguration-freq": "1"}
    switches = ["--partial-reset", "--no-eval-partial-reset", "--no-capture-video",
                "--no-track", "--save-model"]
    fixed_optional = {"--learning-rate": 3e-4, "--gamma": 0.8, "--gae-lambda": 0.9,
                      "--clip-coef": 0.2, "--vf-coef": 0.5, "--ent-coef": 0.0,
                      "--target-kl": 0.1, "--max-grad-norm": 0.5, "--reward-scale": 1.0}
    fixed_switches = {"--no-anneal-lr", "--no-finite-horizon-gae", "--no-clip-vloss",
                      "--norm-adv", "--torch-deterministic", "--cuda"}
    extra = list(args.ppo_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    while extra:
        key = extra.pop(0)
        if key in switches:
            continue
        if key in fixed_switches:
            if key not in switches:
                switches.append(key)
            continue
        if key not in values and key not in fixed_optional:
            raise ValueError(f"Unapproved PPO override: {key}; only baseline-identical flags or explicit4000/12000-step smoke")
        if not extra:
            raise ValueError(f"Missing value after {key}")
        value = extra.pop(0)
        if key == "--total-timesteps":
            if int(value) not in [4000, 12000, 1000000]:
                raise ValueError("Training budget must be1m formal or explicit4000/12000-step engineering smoke")
            values[key] = str(int(value))
        elif key in fixed_optional:
            if float(value) != fixed_optional[key]:
                raise ValueError(f"PPO parameter must match B: {key}={fixed_optional[key]}")
            values[key] = value
        elif value != values[key]:
            raise ValueError(f"PPO flag must match prepared configuration: {key}={values[key]}")
    command = [str(official)]
    for key, value in values.items():
        command.extend([key, value])
    return command + switches, int(values["--total-timesteps"])


def prepare(args):
    project = args.project_dir.resolve()
    low_default, high_default = ((0.5, 1.5) if args.variant == "M" else (0.8, 1.2))
    spec = make_domain_spec(args.seed,
                            low_default if args.low is None else args.low,
                            high_default if args.high is None else args.high)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_status.json").exists():
        raise FileExistsError("Use a new output directory for each initialization check or training run")
    if (output / "domain_spec.json").exists():
        old = json.loads((output / "domain_spec.json").read_text())
        assert old["domain_spec_sha256"] == spec["domain_spec_sha256"], "Existing preparation has different domains"
    write_domain_spec(spec, output)
    official = (args.official_ppo or project / "ManiSkill/examples/baselines/ppo/ppo.py").resolve()
    source = args.friction_env.resolve()
    bank = (args.dev_bank or project / "experiments/ppo_baseline_20261031/banks/dev_bank.pt").resolve()
    initial = (args.initial_checkpoint or project / f"runs/course_baseline_20261031_s{args.seed}/ckpt_1.pt").resolve()
    run_name = args.exp_name or f"course_friction_{args.variant}_s{args.seed}"
    if args.mode == "initialize":
        run_name += "_initialization_gate"
    command, total_steps = official_command(args, official, initial, run_name)
    config = dict(status="prepared_not_started", mode=args.mode, training_seed=args.seed,
                  variant=args.variant, source_task="PushCube-v1", train_task="PushCubeFriction-v1",
                  domain_spec_sha256=spec["domain_spec_sha256"],
                  latent_assignment_sha256=spec["latent_assignment_sha256"],
                  train_num_envs=200, rollout_steps=20, batch_size=4000,
                  updates=total_steps // 4000, total_environment_steps=total_steps,
                  run_kind="formal1m" if total_steps == 1000000 else f"engineering_smoke{total_steps}",
                  train_success_at_end_missing="blank when absent from official partial-reset training metrics; never synthesized",
                  eval_success_at_end_required=True,
                  eval_num_envs=100, eval_steps=50, eval_master_seed=20000,
                  eval_task="unmodified stock PushCube-v1 at nominal materials",
                  official_ppo=str(official), expected_official_sha256=OFFICIAL_PPO_SHA256,
                  frozen_friction_env=str(source), expected_friction_env_sha256=FROZEN_ENV_SHA256,
                  development_bank=str(bank), expected_development_bank_sha256=DEV_BANK_SHA256,
                  initial_checkpoint=str(initial),
                  initial_checkpoint_provenance="Archived B ckpt_1.pt: official global_step=0, before rollout/optimizer updates; load weights only into fresh optimizer",
                  official_argv=command, run_directory=str(project / "runs" / run_name),
                  material_configuration=dict(strategy="late_material", independent_per_env=True,
                                              head_guard_count=1, tail_padding_count=0,
                                              refresh=False, roundtrip=False),
                  source_presence={"official": official.is_file(), "friction_env": source.is_file(),
                                   "dev_bank": bank.is_file(), "initial_checkpoint": initial.is_file()},
                  runtime_validation_pending=args.mode == "prepare",
                  nominal_only_development_evaluation=True,
                  randomized_grid_final_evaluation="Separate common evaluator after final 1m checkpoint; this runner does not replace the full k-grid comparison",
                  final_bank_40000_used=False, final_checkpoint_selection="fixed final 1m, never best checkpoint")
    write_json(output / "prepared_config.json", config)
    return config, spec, output


class InitializationComplete(Exception):
    pass


def run(args, config, spec, output):
    # Import no GPU/simulator dependencies until the explicit execution mode.
    import numpy as np
    import torch
    import gymnasium as gym
    import mani_skill.envs
    import mani_skill.vector.wrappers.gymnasium as vector_module

    official = Path(config["official_ppo"])
    source = Path(config["frozen_friction_env"])
    bank_path = Path(config["development_bank"])
    initial_path = Path(config["initial_checkpoint"])
    for path, expected in [(official, OFFICIAL_PPO_SHA256), (source, FROZEN_ENV_SHA256),
                           (bank_path, DEV_BANK_SHA256)]:
        assert path.is_file() and file_sha256(path) == expected, ("Pinned input mismatch", str(path))
    assert initial_path.is_file() and initial_path.name == "ckpt_1.pt", "Only archived, untrained baseline ckpt_1.pt is accepted"
    run_dir = Path(config["run_directory"])
    assert not run_dir.exists(), f"Refusing to overwrite official run directory: {run_dir}"
    module_spec = importlib.util.spec_from_file_location("phase3_frozen_friction_env", source)
    friction_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(friction_module)
    domain_k = np.array([row["k"] for row in spec["domains"]], dtype=float)
    reference_weights = torch.load(initial_path, map_location="cpu", weights_only=True)
    assert isinstance(reference_weights, dict) and all(torch.is_tensor(t) for t in reference_weights.values())
    assert "actor_mean.0.weight" in reference_weights, "Expected the official Agent state_dict"
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    assert tuple(bank["obs"].shape) == (100, 35)
    assert bank["metadata"]["master_seed"] == 20000
    started = time.time()
    state = dict(status="running", mode=args.mode, training_seed=args.seed, variant=args.variant,
                 run_kind=config["run_kind"], planned_training_steps=config["total_environment_steps"],
                 training_steps=0, optimizer_steps=0, complete_train_episodes=0,
                 complete_eval_episodes=0, initialization_verified=False,
                 initial_checkpoint=str(initial_path), initial_checkpoint_file_sha256=file_sha256(initial_path),
                 official_ppo_sha256=file_sha256(official), frozen_environment_sha256=file_sha256(source),
                 wrapper_sha256=file_sha256(Path(__file__)), domain_spec_sha256=spec["domain_spec_sha256"],
                 development_bank_sha256=file_sha256(bank_path), started_unix=started,
                 fresh_optimizer=True, runtime_gpu_material_mutations=0)
    write_json(output / "run_status.json", state)

    def cpu_tree(value):
        if isinstance(value, dict):
            return {key: cpu_tree(item) for key, item in value.items()}
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        raise TypeError(f"Unexpected state leaf {type(value)}")

    def tensor_tree_sha256(tree):
        digest = hashlib.sha256()
        def visit(value, key_path):
            if isinstance(value, dict):
                for key in sorted(value):
                    visit(value[key], key_path + [key])
            else:
                array = value.detach().cpu().contiguous().numpy()
                digest.update(json.dumps([key_path, str(array.dtype), list(array.shape)],
                                         separators=(",", ":")).encode())
                digest.update(array.tobytes(order="C"))
        visit(tree, [])
        return digest.hexdigest()

    def verify_weights(actual):
        actual = cpu_tree(actual)
        assert set(actual) == set(reference_weights), "Initial weight keys differ"
        identical = {key: (actual[key].dtype == reference_weights[key].dtype and
                          tuple(actual[key].shape) == tuple(reference_weights[key].shape) and
                          actual[key].contiguous().numpy().tobytes() ==
                          reference_weights[key].contiguous().numpy().tobytes()) for key in actual}
        assert all(identical.values()), ("Initial weight mismatch", identical)
        return actual, identical

    csv_handle = (output / "episodes.csv").open("w", newline="", buffering=1)
    episode_writer = csv.DictWriter(csv_handle, fieldnames=[
        "training_seed", "variant", "phase", "checkpoint_step", "episode_index", "env_index",
        "k", "episode_len", "success_once", "success_at_end", "return", "steps_to_first_success",
        "bank_sha256", "domain_spec_sha256"])
    episode_writer.writeheader()
    exposure_handle = (output / "domain_exposure.csv").open("w", newline="", buffering=1)
    exposure_writer = csv.DictWriter(exposure_handle, fieldnames=[
        "training_step", "env_index", "k", "transitions", "completed_episodes"])
    exposure_writer.writeheader()
    transitions = np.zeros(200, dtype=np.int64)
    completions = np.zeros(200, dtype=np.int64)
    last_exposure_step = -1
    wrappers, factories = [], []
    original_make = gym.make
    original_vector = vector_module.ManiSkillVectorEnv
    original_load = torch.nn.Module.load_state_dict
    original_optimizer_step = torch.optim.Adam.step

    def record_exposure():
        nonlocal last_exposure_step
        if last_exposure_step == state["training_steps"]:
            return
        for index, k in enumerate(domain_k):
            exposure_writer.writerow(dict(training_step=state["training_steps"], env_index=index,
                                          k=float(k), transitions=int(transitions[index]),
                                          completed_episodes=int(completions[index])))
        exposure_handle.flush()
        last_exposure_step = state["training_steps"]

    def check_materials(environment, label, full=False):
        base = getattr(environment, "_env", environment).unwrapped
        assert np.array_equal(base._friction_multipliers, domain_k)
        nominal = base._nominal_cube_material
        for index, material in enumerate(base._cube_materials):
            for key in ["static_friction", "dynamic_friction"]:
                expected = nominal[key] * domain_k[index]
                assert abs(float(getattr(material, key)) - expected) <= 1e-6, (label, index, key)
            assert float(material.restitution) == nominal["restitution"]
        assert base._material_strategy == "late_material"
        assert base._construction_independent_materials and len(base._cube_materials) == 200
        assert base._material_head_padding_count == 1 and base._material_padding_count == 0
        assert base._material_isolation_report["status"] == "passed"
        if full:
            audit = friction_module.audit_env(getattr(environment, "_env", environment))
            assert len(audit["cube"]) == 200
            for index, body in enumerate(audit["cube"]):
                for shape in body["collision_shapes"]:
                    for key in ["static_friction", "dynamic_friction"]:
                        assert abs(shape["material"][key] - nominal[key] * domain_k[index]) <= 1e-6
            write_json(output / f"material_audit_{label}.json", audit)
            if label == "construction":
                with (output / "actual_domains.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["env_index", "k", "static_friction",
                                                               "dynamic_friction", "restitution"])
                    writer.writeheader()
                    for index, material in enumerate(base._cube_materials):
                        writer.writerow(dict(env_index=index, k=float(domain_k[index]),
                                             static_friction=float(material.static_friction),
                                             dynamic_friction=float(material.dynamic_friction),
                                             restitution=float(material.restitution)))

    def patched_make(environment_id, *factory_args, **factory_kwargs):
        assert environment_id == "PushCube-v1" and len(factories) < 2, "Unexpected official gym factory"
        phase = "train" if not factories else "eval"
        assert factory_kwargs["num_envs"] == (200 if phase == "train" else 100)
        if phase == "train":
            environment = original_make("PushCubeFriction-v1", *factory_args, **factory_kwargs,
                friction_scales=domain_k.tolist(), independent_materials=True,
                material_strategy="late_material", material_head_padding_count=1,
                material_padding_count=0, material_refresh=False, material_roundtrip=False,
                run_isolation_audit=True)
            check_materials(environment, "construction", full=True)
        else:
            environment = original_make(environment_id, *factory_args, **factory_kwargs)
            write_json(output / "material_audit_stock_eval.json", friction_module.audit_env(environment))
        factories.append(environment)
        return environment

    class LoggedVectorEnv(original_vector):
        def __init__(self, *vector_args, **vector_kwargs):
            super().__init__(*vector_args, **vector_kwargs)
            self.phase = "train" if not wrappers else "eval"
            wrappers.append(self)
            assert self.num_envs == (200 if self.phase == "train" else 100)
            self.first_success = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.int64)
            self.local_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
            self.episode_index = 0
            self.initial_recorded = False
            self.vector_steps = 0
            self.bank = (torch.load(bank_path, map_location=self.device, weights_only=True)
                         if self.phase == "eval" else None)

        def reset(self, **kwargs):
            if self.phase == "eval":
                options = dict(kwargs.get("options") or {})
                if "env_idx" in options:
                    assert len(options["env_idx"]) == self.num_envs
                options["reset_to_env_states"] = {"env_states": self.bank["env_states"]}
                kwargs["options"] = options
            result = super().reset(**kwargs)
            indices = (kwargs.get("options") or {}).get("env_idx", slice(None))
            self.first_success[indices] = -1
            self.local_steps[indices] = 0
            if self.phase == "eval":
                error = (result[0].detach().cpu() - bank["obs"]).abs().max().item()
                assert error < 1e-5, ("Fixed development bank reset mismatch", error)
            else:
                check_materials(self, "reset")
            if not self.initial_recorded:
                states = cpu_tree(self._env.unwrapped.get_state_dict())
                torch.save({"env_states": states, "obs": result[0].detach().cpu(),
                            "metadata": {"phase": self.phase, "training_seed": args.seed,
                                         "training_steps": state["training_steps"]}},
                           output / f"initial_{self.phase}_state.pt")
                state[f"initial_{self.phase}_state_tensor_sha256"] = tensor_tree_sha256(states)
                state[f"initial_{self.phase}_state_file_sha256"] = file_sha256(output / f"initial_{self.phase}_state.pt")
                self.initial_recorded = True
                write_json(output / "run_status.json", state)
            return result

        def step(self, actions):
            if args.mode != "train":
                raise RuntimeError("Initialization mode must not step either environment")
            old_first, elapsed = self.first_success.clone(), self.local_steps + 1
            result = super().step(actions)
            if self.phase == "train":
                state["training_steps"] += self.num_envs
                transitions[:] += 1
                assert state["training_steps"] <= config["total_environment_steps"]
            infos = result[-1]
            end_info = infos.get("final_info", infos)
            success = end_info.get("success", torch.zeros_like(old_first, dtype=torch.bool))
            first = torch.where((old_first < 0) & success, elapsed, old_first)
            self.first_success, self.local_steps = first, elapsed
            if "final_info" in infos:
                mask = infos["_final_info"]
                indices = mask.nonzero(as_tuple=False).flatten().cpu().tolist()
                metrics = {key: value.detach().cpu().tolist()
                           for key, value in infos["final_info"]["episode"].items()}
                first_cpu = first.detach().cpu().tolist()
                for index in indices:
                    length = int(metrics["episode_len"][index])
                    if self.phase == "eval":
                        assert length == 50, "Only complete50-step evaluation episodes are allowed"
                        assert "success_at_end" in metrics, "Complete evaluation must report success_at_end"
                    episode_writer.writerow({
                        "training_seed": args.seed, "variant": args.variant, "phase": self.phase,
                        "checkpoint_step": state["training_steps"], "episode_index": self.episode_index,
                        "env_index": index, "k": float(domain_k[index]) if self.phase == "train" else 1.0,
                        "episode_len": length, "success_once": int(metrics["success_once"][index]),
                        "success_at_end": (int(metrics["success_at_end"][index])
                                           if "success_at_end" in metrics else ""),
                        "return": float(metrics["return"][index]),
                        "steps_to_first_success": first_cpu[index] if first_cpu[index] >= 0 else "",
                        "bank_sha256": DEV_BANK_SHA256 if self.phase == "eval" else "",
                        "domain_spec_sha256": spec["domain_spec_sha256"]})
                    self.episode_index += 1
                    state[f"complete_{self.phase}_episodes"] += 1
                    if self.phase == "train":
                        completions[index] += 1
                csv_handle.flush()
                self.first_success[mask], self.local_steps[mask] = -1, 0
            self.vector_steps += 1
            if self.phase == "train" and self.vector_steps % 20 == 0:
                state["elapsed_seconds"] = time.time() - started
                write_json(output / "run_status.json", state)
            if self.phase == "train" and state["training_steps"] % 100000 == 0:
                check_materials(self, f"step_{state['training_steps']}", full=True)
                record_exposure()
            return result

        def close(self):
            if self.phase == "train" and not getattr(self, "close_audited", False):
                check_materials(self, "close_train", full=True)
                record_exposure()
                self.close_audited = True
            return super().close()

    def patched_load(module, weights, *load_args, **load_kwargs):
        result = original_load(module, weights, *load_args, **load_kwargs)
        caller = inspect.currentframe().f_back
        if Path(caller.f_code.co_filename).resolve() == official:
            assert type(module).__name__ == "Agent" and not state["initialization_verified"]
            actual, identical = verify_weights(module.state_dict())
            assert state["training_steps"] == state["optimizer_steps"] == 0
            torch.save(actual, output / "initial_ckpt.pt")
            audit = dict(passed=True, all_tensors_bitwise_identical=True, tensors=identical,
                         baseline_initial_checkpoint=str(initial_path),
                         baseline_initial_file_sha256=file_sha256(initial_path),
                         baseline_initial_tensor_sha256=tensor_tree_sha256(reference_weights),
                         loaded_initial_tensor_sha256=tensor_tree_sha256(actual),
                         loaded_initial_file_sha256=file_sha256(output / "initial_ckpt.pt"),
                         optimizer_fresh=True, optimizer_steps=0, training_steps=0,
                         archived_checkpoint_stage="official iteration1/global_step0 before rollout/optimizer",
                         final_checkpoint_finetuning=False)
            write_json(output / "initialization_audit.json", audit)
            state["initialization_verified"] = True
            write_json(output / "run_status.json", state)
            if args.mode == "initialize":
                raise InitializationComplete()
        return result

    def patched_optimizer_step(optimizer, *step_args, **step_kwargs):
        assert args.mode == "train" and state["initialization_verified"]
        result = original_optimizer_step(optimizer, *step_args, **step_kwargs)
        state["optimizer_steps"] += 1
        return result

    gym.make = patched_make
    vector_module.ManiSkillVectorEnv = LoggedVectorEnv
    torch.nn.Module.load_state_dict = patched_load
    torch.optim.Adam.step = patched_optimizer_step
    original_argv, original_cwd = sys.argv, Path.cwd()
    sys.argv = config["official_argv"]
    os.chdir(args.project_dir.resolve())
    try:
        try:
            runpy.run_path(str(official), run_name="__main__")
        except InitializationComplete:
            assert args.mode == "initialize" and state["initialization_verified"]
            state["status"] = "initialization_completed_no_training"
        else:
            assert args.mode == "train" and state["training_steps"] == config["total_environment_steps"]
            assert state["initialization_verified"] and state["optimizer_steps"] > 0
            assert (transitions == config["total_environment_steps"] // 200).all()
            first_path, final_path = run_dir / "ckpt_1.pt", run_dir / "final_ckpt.pt"
            first = torch.load(first_path, map_location="cpu", weights_only=True)
            _, identical = verify_weights(first)
            write_json(output / "official_ckpt1_audit.json", dict(
                passed=True, all_tensors_bitwise_identical=True, tensors=identical,
                official_ckpt1_file_sha256=file_sha256(first_path),
                official_ckpt1_tensor_sha256=tensor_tree_sha256(first),
                archived_baseline_initial_tensor_sha256=tensor_tree_sha256(reference_weights)))
            assert final_path.is_file()
            state.update(status="completed", final_checkpoint=str(final_path),
                         final_checkpoint_sha256=file_sha256(final_path),
                         official_ckpt1_matches_baseline_initial=True)
    except BaseException as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        state["elapsed_seconds"] = time.time() - started
        state["factory_count"] = len(factories)
        state["transitions_per_domain"] = transitions.tolist()
        state["complete_episodes_per_domain"] = completions.tolist()
        write_json(output / "run_status.json", state)
        for environment in wrappers:
            try:
                environment.close()
            except Exception:
                pass
        csv_handle.close()
        exposure_handle.close()
        gym.make = original_make
        vector_module.ManiSkillVectorEnv = original_vector
        torch.nn.Module.load_state_dict = original_load
        torch.optim.Adam.step = original_optimizer_step
        sys.argv = original_argv
        os.chdir(original_cwd)


def main():
    args = get_args()
    config, spec, output = prepare(args)
    if args.mode == "prepare":
        print(json.dumps({"status": "prepared_not_started", "output_dir": str(output),
                          "domain_spec_sha256": spec["domain_spec_sha256"],
                          "gpu_initialized": False, "training_steps": 0}))
        return
    run(args, config, spec, output)


if __name__ == "__main__":
    main()
