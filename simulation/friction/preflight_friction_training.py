"""Engineering gates for the frozen phase-2 material path at training batch 200.

No learned policy, optimizer, final-state bank, or reported baseline score is
read or produced. Workers have separate processes to isolate PhysX allocation
history. Every parallel slot, including slots 0 and 199, is compared.

Example (inside the prepared server environment)::
    python preflight_friction_training.py --phase2-dir /path/to/frozen_phase2 \
        --output-dir /path/to/new_preflight --training-seed 0
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--phase2-dir", type=Path, required=True,
                        help="Directory containing the unchanged frozen friction_env.py")
    result.add_argument("--output-dir", type=Path, required=True,
                        help="New directory; existing paths are never overwritten")
    result.add_argument("--training-seed", type=int, default=0, choices=(0, 1, 2))
    result.add_argument("--engineering-seed", type=int, default=91000)
    result.add_argument("--low", type=float, default=0.5)
    result.add_argument("--high", type=float, default=1.5)
    result.add_argument("--absolute-tolerance", type=float, default=1e-5)
    result.add_argument("--worker", choices=("stock", "nominal", "mixed"),
                        help=argparse.SUPPRESS)
    return result


def domain_bank(seed, low, high):
    """Use the formal domain-spec generator, never an independent approximation."""
    import numpy as np
    from domain_spec import make_domain_spec
    spec = make_domain_spec(seed, low, high, num_envs=200)
    return np.asarray([row["k"] for row in spec["domains"]], dtype=np.float64)


def load_frozen(args):
    source = args.phase2_dir / "friction_env.py"
    assert source.is_file(), source
    specification = importlib.util.spec_from_file_location("phase2_friction_frozen", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module, source


def check_material(audit, scales):
    import numpy as np
    assert audit["num_envs"] == len(scales) == 200
    assert len(audit["cube"]) == 200
    expected = 0.3 * np.asarray(scales)
    actual = []
    for index, body in enumerate(audit["cube"]):
        assert len(body["collision_shapes"]) == 1
        material = body["collision_shapes"][0]["material"]
        actual.append([material["static_friction"], material["dynamic_friction"]])
        assert abs(material["static_friction"] - expected[index]) < 1e-6, index
        assert abs(material["dynamic_friction"] - expected[index]) < 1e-6, index
        assert material["restitution"] == 0, index
    if "pre_gpu_material_isolation" in audit:
        isolation = audit["pre_gpu_material_isolation"]
        assert isolation["status"] == "passed"
        assert isolation["before_gpu_initialization"]
        assert isolation["cube_mutation_checks"] == 200
        assert isolation["all_cube_materials_restored"]
        assert audit["material_strategy"] == "late_material"
        assert audit["cube_construction"] == "stock_order_late_material_independent"
        assert audit["unused_head_material_padding"]["configured_count"] == 1
        assert not audit["unused_head_material_padding"]["assigned_to_any_shape"]
    return {"actual_static_dynamic": actual, "max_scalar_error":
            float(np.max(np.abs(np.asarray(actual) - expected[:, None]))),
            "all_200_slots_checked": True}


def state_arrays(base):
    """CPU copies of every named simulator state leaf, without controller state."""
    result = {}
    def visit(value, name):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, name + "/" + key)
        else:
            result["state" + name] = value.detach().cpu().numpy().copy()
    visit(base.get_state_dict(), "")
    return result


def run_worker(args):
    import gymnasium as gym
    import numpy as np
    import torch
    import mani_skill.envs  # noqa: F401: register stock environments
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    module, source = load_frozen(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.engineering_seed)
    np.random.seed(args.engineering_seed)
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    mixed = domain_bank(args.training_seed, args.low, args.high)
    assert np.array_equal(mixed, domain_bank(args.training_seed, args.low, args.high))
    assert not np.array_equal(mixed, domain_bank((args.training_seed + 1) % 3,
                                               args.low, args.high))
    strata = np.floor((mixed - args.low) / (args.high - args.low) * 200).astype(int)
    assert sorted(strata.tolist()) == list(range(200))
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0]
    assert np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch.get_rng_state())
    scales = mixed if args.worker == "mixed" else np.ones(200)
    kwargs = dict(num_envs=200, obs_mode="state", reward_mode="normalized_dense",
                  control_mode="pd_joint_delta_pos", sim_backend="physx_cuda",
                  render_mode="rgb_array", reconfiguration_freq=0)
    if args.worker != "stock":
        kwargs.update(friction_scales=scales.tolist(), independent_materials=True,
                      material_strategy="late_material", material_head_padding_count=1,
                      material_padding_count=0, material_refresh=False,
                      material_roundtrip=False, run_isolation_audit=True)
    environment = gym.make("PushCube-v1" if args.worker == "stock" else
                           "PushCubeFriction-v1", **kwargs)
    base = environment.unwrapped
    started = time.monotonic()
    try:
        obs, reset_info = environment.reset(seed=args.engineering_seed)
        assert not reset_info["reconfigure"]
        assert int(base.num_envs) == 200 and tuple(obs.shape) == (200, 35)
        audit_before = module.audit_env(environment)
        material_report = check_material(audit_before, scales)
        write_json(args.output_dir / "audit_before.json", audit_before)
        initial_state = state_arrays(base)
        np.savez_compressed(args.output_dir / "initial_state.npz", **initial_state)

        # A predetermined, bounded open-loop sequence. It is not a learned
        # pushing policy and its task outcomes are not baseline performance.
        snapshots = {"obs": [obs.detach().cpu().numpy().copy()],
                     "cube_pose": [base.obj.pose.raw_pose.detach().cpu().numpy().copy()],
                     "qpos": [base.agent.robot.get_qpos().detach().cpu().numpy().copy()]}
        transitions = {key: [] for key in ("actions", "reward", "success", "terminated", "truncated")}
        for step in range(50):
            action = torch.zeros((200, 8), device=base.device)
            action[:, -1] = 1.0
            action[:, 0] = 0.08 * np.sin(step * np.pi / 25)
            action[:, 1] = 0.06 * np.cos(step * np.pi / 25)
            action[:, 3] = -0.04 if step < 25 else 0.04
            obs, reward, terminated, truncated, info = environment.step(action)
            for name, value in (("actions", action), ("reward", reward),
                                ("success", info["success"]), ("terminated", terminated),
                                ("truncated", truncated)):
                transitions[name].append(value.detach().cpu().numpy().copy())
            snapshots["obs"].append(obs.detach().cpu().numpy().copy())
            snapshots["cube_pose"].append(base.obj.pose.raw_pose.detach().cpu().numpy().copy())
            snapshots["qpos"].append(base.agent.robot.get_qpos().detach().cpu().numpy().copy())
        assert bool((base.elapsed_steps == 50).all())
        arrays = {key: np.stack(value) for key, value in {**snapshots, **transitions}.items()}
        assert all(np.isfinite(value).all() for value in arrays.values())
        np.savez_compressed(args.output_dir / "fixed_action_trajectory.npz", **arrays)

        # Exercise the same vector wrapper's partial-reset API as PPO training.
        # No material setter is invoked after GPU initialization.
        vector = ManiSkillVectorEnv(environment, 200, ignore_terminations=False,
                                   record_metrics=True)
        vector.reset(seed=args.engineering_seed + 1)
        action = torch.zeros((200, 8), device=base.device)
        action[:, -1] = 1.0
        for _ in range(3):
            vector.step(action)
        partial_checks = []
        for indices in ([0, 1, 99, 100, 198, 199], [2, 50, 101, 197]):
            before = state_arrays(base)
            elapsed_before = base.elapsed_steps.clone()
            selection = torch.tensor(indices, device=base.device, dtype=torch.int64)
            _, partial_info = vector.reset(options={"env_idx": selection})
            assert not partial_info["reconfigure"]
            assert bool((base.elapsed_steps[selection] == 0).all())
            keep = np.ones(200, dtype=bool)
            keep[indices] = False
            assert torch.equal(base.elapsed_steps[torch.as_tensor(keep, device=base.device)],
                               elapsed_before[torch.as_tensor(keep, device=base.device)])
            after = state_arrays(base)
            assert before.keys() == after.keys()
            maximum = 0.0
            for name in before:
                assert before[name].shape[0] == 200, (name, before[name].shape)
                error = float(np.max(np.abs(before[name][keep].astype(np.float64)
                                           - after[name][keep].astype(np.float64))))
                maximum = max(maximum, error)
                assert error <= args.absolute_tolerance, (name, error)
            material_now = module.audit_env(environment)
            check_material(material_now, scales)
            for key in ("cube", "table", "robot"):
                assert material_now[key] == audit_before[key], key
            partial_checks.append({"reset_indices": indices,
                "nonreset_state_max_absolute_difference": maximum,
                "material_profile_unchanged": True, "scene_reconfigured": False})
            vector.step(action)
        audit_after = module.audit_env(environment)
        write_json(args.output_dir / "audit_after.json", audit_after)
        result = {"passed": True, "variant": args.worker, "num_envs": 200,
                  "purpose": "engineering_only_not_formal_training_or_baseline_evaluation",
                  "phase2_source_sha256": sha256(source), "engineering_seed": args.engineering_seed,
                  "domain_seed": 10000 + args.training_seed, "domain_generator":
                  "domain_spec.make_domain_spec; one PCG64 jitter per stratum and permutation",
                  "domain_spec_source_sha256": sha256(Path(__file__).with_name("domain_spec.py")),
                  "domain_scales": scales.tolist(), "domain_reproducibility": "passed",
                  "domain_sampling_preserves_numpy_and_torch_global_rng": True,
                  "domain_stratification": "passed", "material_readback": material_report,
                  "training_partial_reset": True, "training_reconfiguration_freq": 0,
                  "partial_resets": partial_checks, "fixed_action_steps": 50,
                  "all_slots_compared_including_first_and_last": True,
                  "fresh_final_bank_read": False, "policy_loaded": False,
                  "optimizer_created": False, "formal_training_steps": 0,
                  "engineering_control_steps": 55,
                  "engineering_environment_transitions": 11000,
                  "engineering_elapsed_seconds": time.monotonic() - started}
        write_json(args.output_dir / "worker_result.json", result)
    finally:
        environment.close()


def stripped_profile(audit):
    result = {name: copy.deepcopy(audit[name]) for name in
              ("cube", "table", "robot", "sim_freq", "control_freq",
               "registered_state_actors", "registered_state_articulations")}
    for body in result["cube"]:
        for shape in body["collision_shapes"]:
            shape["material"].pop("static_friction")
            shape["material"].pop("dynamic_friction")
    return result


def run_parent(args):
    import numpy as np
    assert args.low < args.high and args.low >= 0
    assert args.absolute_tolerance > 0
    assert args.engineering_seed != 40000, "The fresh-final seed is reserved"
    source = args.phase2_dir / "friction_env.py"
    assert source.is_file(), source
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "status": "running", "script_sha256": sha256(Path(__file__)),
              "phase2_source_sha256": sha256(source), "formal_training_steps": 0,
              "purpose": "engineering_only; no fresh final bank, policy or optimizer",
              "absolute_trajectory_tolerance": args.absolute_tolerance}
    write_json(args.output_dir / "result.json", report)
    try:
        for variant in ("stock", "nominal", "mixed"):
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--phase2-dir", str(args.phase2_dir.resolve()),
                       "--output-dir", str((args.output_dir / variant).resolve()),
                       "--worker", variant, "--training-seed", str(args.training_seed),
                       "--engineering-seed", str(args.engineering_seed),
                       "--low", str(args.low), "--high", str(args.high),
                       "--absolute-tolerance", str(args.absolute_tolerance)]
            with (args.output_dir / f"{variant}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env=os.environ.copy())
        audits = {variant: json.loads((args.output_dir / variant / "audit_before.json").read_text())
                  for variant in ("stock", "nominal", "mixed")}
        assert stripped_profile(audits["stock"]) == stripped_profile(audits["nominal"])
        assert stripped_profile(audits["stock"]) == stripped_profile(audits["mixed"])
        assert audits["stock"]["cube"] == audits["nominal"]["cube"]
        comparisons = {}
        for variant, filename in (("nominal", "initial_state.npz"),
                                  ("mixed", "initial_state.npz"),
                                  ("nominal", "fixed_action_trajectory.npz")):
            label = variant + "/" + filename
            with np.load(args.output_dir / "stock" / filename, allow_pickle=False) as left, \
                    np.load(args.output_dir / variant / filename, allow_pickle=False) as right:
                assert set(left.files) == set(right.files)
                comparisons[label] = {}
                for key in left.files:
                    a, b = left[key], right[key]
                    assert a.shape == b.shape and a.dtype == b.dtype, key
                    error = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                    bitwise = a.tobytes() == b.tobytes()
                    exact_required = a.dtype.kind in "biu" or key == "actions"
                    assert bitwise if exact_required else error <= args.absolute_tolerance, (label, key, error)
                    comparisons[label][key] = {"max_absolute_difference": error,
                                                  "bitwise_identical": bitwise}
        assert sha256(source) == report["phase2_source_sha256"], "Frozen source changed during gate"
        report.update(passed=True, status="completed", nominal_comparisons=comparisons,
                      stock_custom_nofriction_profiles_equal=True,
                      engineering_environment_transitions=33000,
                      variants=[json.loads((args.output_dir / variant / "worker_result.json").read_text())
                                for variant in ("stock", "nominal", "mixed")])
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(args.output_dir / "result.json", report)
        raise
    write_json(args.output_dir / "result.json", report)
    print(json.dumps({"passed": True, "output": str(args.output_dir),
                      "formal_training_steps": 0}), flush=True)


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.worker:
        run_worker(arguments)
    else:
        run_parent(arguments)
