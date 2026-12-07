"""Create and validate fixed, actual initial states for nominal PushCube evaluation.

Run separately from training. Restores use ManiSkill's documented reset option,
which resets controllers after loading the supplied actor/articulation states.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import gymnasium as gym
import numpy as np
import torch
import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv


def tree_map(function, value):
    if isinstance(value, dict):
        return {key: tree_map(function, item) for key, item in value.items()}
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected tensor leaf, got {type(value)}")
    return function(value)


def tensor_hash(value):
    digest = hashlib.sha256()

    def visit(item, prefix=""):
        if isinstance(item, dict):
            for key in sorted(item):
                visit(item[key], f"{prefix}/{key}")
        else:
            item = item.detach().cpu().contiguous()
            digest.update(prefix.encode())
            digest.update(str(item.dtype).encode())
            digest.update(str(tuple(item.shape)).encode())
            digest.update(item.numpy().tobytes())

    visit(value)
    return digest.hexdigest()


def assert_close_tree(actual, expected, atol, prefix=""):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), (prefix, set(actual), set(expected))
        return max((assert_close_tree(actual[key], expected[key], atol,
                                      f"{prefix}/{key}")
                    for key in expected), default=0.0)
    actual = actual.detach().cpu()
    expected = expected.detach().cpu()
    assert actual.shape == expected.shape, (prefix, actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (prefix, actual.dtype, expected.dtype)
    assert torch.isfinite(actual).all(), prefix
    difference = float((actual.to(torch.float64) - expected.to(torch.float64)).abs().max())
    assert torch.allclose(actual, expected, rtol=0, atol=atol), (prefix, difference, atol)
    return difference


def restore(vector_env, bank, seed):
    states = tree_map(lambda value: value.to(vector_env.device), bank["env_states"])
    obs, info = vector_env.reset(seed=seed, options={
        "reconfigure": True,
        "reset_to_env_states": {"env_states": states},
    })
    assert info["reconfigure"], "Restoration must reconfigure the scene"
    assert torch.count_nonzero(vector_env.base_env.elapsed_steps).item() == 0
    assert vector_env.base_env.scene._reset_mask.all().item()
    assert torch.count_nonzero(vector_env.returns).item() == 0
    assert not vector_env.success_once.any().item()
    assert not vector_env.fail_once.any().item()
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=100)
    args = parser.parse_args()
    assert args.num_envs == 100, "Course evaluation bank is fixed to 100 episodes"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1729)
    np.random.seed(1729)
    assert torch.cuda.is_available()
    environment = gym.make(
        "PushCube-v1", num_envs=args.num_envs, obs_mode="state",
        reward_mode="normalized_dense", control_mode="pd_joint_delta_pos",
        sim_backend="physx_cuda", render_mode="rgb_array", reconfiguration_freq=1,
    )
    vector_env = ManiSkillVectorEnv(environment, ignore_terminations=True,
                                   record_metrics=True)
    manifest = {
        "purpose": "Fixed actual initial states; development and final test are disjoint",
        "environment_id": "PushCube-v1", "num_envs": args.num_envs,
        "control_mode": "pd_joint_delta_pos", "obs_mode": "state",
        "reward_mode": "normalized_dense", "episode_steps": 50,
        "initial_state_absolute_tolerance": 1e-5,
        "first_step_absolute_tolerance": 1e-5,
        "torch_version": str(torch.__version__),
        "restore_method": "reset(options={'reconfigure': True, 'reset_to_env_states': {'env_states': bank}})",
        "state_scope": "Nonstatic actors and articulations; static scene/physics properties reconstructed from pinned nominal environment",
        "banks": {},
    }
    try:
        import mani_skill
        repository = Path(mani_skill.__file__).resolve().parent.parent
        manifest["maniskill_commit"] = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        manifest["maniskill_commit"] = None
    try:
        for label, master_seed in [("dev", 20000), ("final", 30000)]:
            obs, info = vector_env.reset(seed=master_seed, options={"reconfigure": True})
            assert info["reconfigure"]
            raw_state = vector_env.base_env.get_state_dict()
            controller_state = raw_state.pop("controller", None)
            # This default controller has no serialized state. Reject other modes:
            # BaseEnv.set_state_dict does not restore a nonempty controller key.
            assert not controller_state, "Nonempty controller state needs a separate restore audit"
            state = tree_map(lambda value: value.detach().cpu().clone(), raw_state)
            saved_obs = obs.detach().cpu().clone()
            assert tuple(saved_obs.shape) == (args.num_envs, 35)
            assert torch.isfinite(saved_obs).all().item()
            assert "cube" in state["actors"] and "goal_region" in state["actors"]
            assert state["articulations"], "Robot state missing"
            for category in state.values():
                for value in category.values():
                    assert value.shape[0] == args.num_envs
                    assert torch.isfinite(value).all().item()
            bank = {
                "env_states": state, "obs": saved_obs,
                "metadata": {
                    "bank_name": label, "master_seed": master_seed,
                    "num_envs": args.num_envs, "environment_id": "PushCube-v1",
                    "episode_ids": list(range(args.num_envs)),
                    "control_mode": "pd_joint_delta_pos",
                    "initial_episode_seeds": vector_env.base_env._episode_seed.tolist(),
                    "state_sha256": tensor_hash(state), "obs_sha256": tensor_hash(saved_obs),
                    "controller_state": "empty; officially reset against restored robot qpos",
                },
            }
            initial_difference = 0.0
            step_observations = []
            for repeat in range(2):
                # Deliberately use different reset RNGs. The bank must determine
                # initial state independently of the surrounding training seed.
                restored_obs = restore(vector_env, bank, master_seed + 1000 + repeat)
                initial_difference = max(initial_difference,
                    assert_close_tree(restored_obs, saved_obs, 1e-5))
                restored_state = vector_env.base_env.get_state_dict()
                restored_state.pop("controller", None)
                initial_difference = max(initial_difference,
                    assert_close_tree(restored_state, state, 1e-5))
                actions = torch.zeros((args.num_envs, 8), device=vector_env.device)
                next_obs, reward, termination, truncation, transition_info = vector_env.step(actions)
                assert torch.isfinite(next_obs).all().item() and torch.isfinite(reward).all().item()
                assert not termination.any().item() and not truncation.any().item()
                assert "final_info" not in transition_info
                step_observations.append(next_obs.detach().cpu().clone())
            first_step_difference = assert_close_tree(step_observations[1], step_observations[0], 1e-5)
            restore(vector_env, bank, master_seed + 2000)
            completed = 0
            for step in range(1, 51):
                obs, reward, terminated, truncated, transition_info = vector_env.step(actions)
                assert torch.isfinite(obs).all().item() and torch.isfinite(reward).all().item()
                if step < 50:
                    assert "final_info" not in transition_info
                    assert not terminated.any().item() and not truncated.any().item()
                else:
                    assert "final_info" in transition_info
                    mask = transition_info["_final_info"]
                    assert mask.all().item()
                    metrics = transition_info["final_info"]["episode"]
                    assert (metrics["episode_len"][mask] == 50).all().item()
                    assert not terminated.any().item() and truncated.all().item()
                    completed = int(mask.sum())
            assert completed == args.num_envs
            path = args.output_dir / f"{label}_bank.pt"
            torch.save(bank, path)
            entry = dict(bank["metadata"])
            entry.update(
                file=path.name, file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                initial_state_max_absolute_error=initial_difference,
                repeated_first_step_max_absolute_error=first_step_difference,
                complete_episodes_validated=completed, complete_episode_length=50,
                validation="passed",
            )
            manifest["banks"][label] = entry
            print(json.dumps({"bank": label, **entry}), flush=True)
        assert (manifest["banks"]["dev"]["state_sha256"]
                != manifest["banks"]["final"]["state_sha256"])
        manifest["validation"] = "passed"
        (args.output_dir / "banks_manifest.json").write_text(json.dumps(manifest, indent=2))
        print("STATE_BANK_VALIDATION_PASSED", flush=True)
    finally:
        vector_env.close()


if __name__ == "__main__":
    main()
