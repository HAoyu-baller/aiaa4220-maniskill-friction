"""Complete fixed-state nominal/friction evaluation; never trains a policy.

Uses the official Agent and VectorEnv metrics. auto_reset=False preserves the
actual last state for trajectory/video replay; every env still runs full50steps.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--variant', choices=['stock', 'custom'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--k', type=float, default=1.0)
    parser.add_argument('--repeat-id', type=int, default=0)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--independent-materials', action='store_true')
    parser.add_argument('--material-padding-count', type=int, default=0)
    parser.add_argument('--material-head-padding-count', type=int, default=1)
    parser.add_argument('--material-refresh', action='store_true')
    parser.add_argument('--material-roundtrip', action='store_true')
    parser.add_argument('--material-strategy', choices=['late_material', 'builder_material'], default='late_material')
    parser.add_argument('--contact-conditioning-steps', type=int, default=0,
                        help='Engineering diagnostic only: condition then restore bank without rebuilding scene')
    args = parser.parse_args()
    assert args.seed in [0, 1, 2]
    assert args.repeat_id in [0, 1]
    assert args.k in [.5, .75, 1, 1.25, 1.5]
    assert args.variant != 'stock' or args.k == 1
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', variant=args.variant, training_seed=args.seed,
                  k=args.k, repeat_id=args.repeat_id, started_unix=time.time(), pid=os.getpid())
    json_write(out / 'status.json', status)
    import gymnasium as gym
    import numpy as np
    import torch
    import mani_skill.envs
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    from friction_env import audit_env

    def cpu_tree(value):
        return ({key: cpu_tree(item) for key, item in value.items()} if isinstance(value, dict)
                else value.detach().cpu().clone())

    random.seed(40000)
    np.random.seed(40000)
    torch.manual_seed(40000)
    torch.backends.cudnn.deterministic = True
    root = Path(os.environ['MS_PROJECT_DIR'])
    official = root / 'ManiSkill/examples/baselines/ppo/ppo.py'
    spec = importlib.util.spec_from_file_location('official_ppo_phase2', official)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    ckpt_hash, bank_hash = sha(args.checkpoint), sha(args.bank)
    bank = torch.load(args.bank, map_location='cuda', weights_only=True)
    assert tuple(bank['obs'].shape) == (100, 35)
    assert bank['metadata']['master_seed'] == 40000
    assert bank_hash == 'abaddd8956e86a0079900db0fdee9c9ace227c29acdc21ccd9669084cdb74e72'
    env_kwargs = dict(num_envs=100, obs_mode='state', reward_mode='normalized_dense',
                      control_mode='pd_joint_delta_pos', sim_backend='physx_cuda',
                      render_mode='rgb_array', reconfiguration_freq=1)
    if args.variant == 'custom':
        env_kwargs.update(friction_scale=args.k, independent_materials=args.independent_materials,
                          material_padding_count=args.material_padding_count, material_refresh=args.material_refresh,
                          material_roundtrip=args.material_roundtrip, material_strategy=args.material_strategy,
                          material_head_padding_count=args.material_head_padding_count)
    env = None
    try:
        env = gym.make('PushCube-v1' if args.variant == 'stock' else 'PushCubeFriction-v1', **env_kwargs)
        base = env.unwrapped
        vector = ManiSkillVectorEnv(env, auto_reset=False, ignore_terminations=True, record_metrics=True)
        before_reset = audit_env(env)
        obs, info = vector.reset(seed=40000, options={
            'reconfigure': True, 'reset_to_env_states': {'env_states': bank['env_states']}})
        assert info['reconfigure']
        assert args.contact_conditioning_steps >= 0
        if args.contact_conditioning_steps:
            hold = torch.zeros((100, 8), device=base.device)
            hold[:, -1] = 1.0
            for _ in range(args.contact_conditioning_steps):
                vector.step(hold)
            old_frequency = base.reconfiguration_freq
            base.reconfiguration_freq = 0
            try:
                obs, reset_info = vector.reset(seed=40000, options={
                    'reconfigure': False, 'reset_to_env_states': {'env_states': bank['env_states']}})
                assert not reset_info['reconfigure']
            finally:
                base.reconfiguration_freq = old_frequency
        assert (base.elapsed_steps == 0).all().item()
        initial_difference = float((obs - bank['obs']).abs().max().item())
        assert initial_difference < 1e-5, initial_difference
        after_reset = audit_env(env)
        nominal = base.sim_config.default_materials_config
        actual_static, actual_dynamic, actual_restitution = [], [], []
        for body in after_reset['cube']:
            assert len(body['collision_shapes']) == 1
            mat = body['collision_shapes'][0]['material']
            assert abs(mat['static_friction'] - nominal.static_friction * args.k) < 1e-6
            assert abs(mat['dynamic_friction'] - nominal.dynamic_friction * args.k) < 1e-6
            assert abs(mat['restitution'] - nominal.restitution) < 1e-6
            actual_static.append(mat['static_friction'])
            actual_dynamic.append(mat['dynamic_friction'])
            actual_restitution.append(mat['restitution'])
        assert len(actual_static) == 100
        agent = module.Agent(SimpleNamespace(single_observation_space=vector.single_observation_space,
                                            single_action_space=vector.single_action_space)).to(base.device).eval()
        weights = torch.load(args.checkpoint, map_location=base.device, weights_only=True)
        assert all(torch.isfinite(value).all().item() for value in weights.values())
        agent.load_state_dict(weights)
        observations, states, cube_poses, cube_velocities, goal_positions = [], [], [], [], []
        actions, rewards, successes = [], [], []

        def record_state():
            observations.append(obs.detach().cpu().numpy().copy())
            states.append(cpu_tree(base.get_state_dict()))
            cube_poses.append(base.obj.pose.raw_pose.detach().cpu().numpy().copy())
            cube_velocities.append(base.obj.linear_velocity.detach().cpu().numpy().copy())
            goal_positions.append(base.goal_region.pose.p.detach().cpu().numpy().copy())

        record_state()
        with torch.no_grad():
            for step in range(1, 51):
                action = agent.get_action(obs, deterministic=True)
                assert torch.isfinite(action).all().item()
                obs, reward, terminated, truncated, infos = vector.step(action)
                assert torch.isfinite(obs).all().item() and torch.isfinite(reward).all().item()
                assert not terminated.any().item()
                assert (not truncated.any().item()) if step < 50 else truncated.all().item()
                assert (base.elapsed_steps == step).all().item()
                assert 'final_info' not in infos, 'auto reset must stay disabled'
                actions.append(action.detach().cpu().numpy().copy())
                rewards.append(reward.detach().cpu().numpy().copy())
                successes.append(infos['success'].detach().cpu().numpy().copy())
                record_state()
        episode = {key: value.detach().cpu().numpy() for key, value in infos['episode'].items()}
        success = np.stack(successes)
        first_success = np.where(success.any(axis=0), success.argmax(axis=0) + 1, -1)
        assert np.array_equal(episode['success_once'], success.any(axis=0))
        assert np.array_equal(episode['success_at_end'], success[-1])
        assert np.all(episode['episode_len'] == 50)
        rows = []
        for index in range(100):
            rows.append(dict(training_seed=args.seed, variant=args.variant, k=args.k,
                repeat_id=args.repeat_id, env_index=index, episode_len=50,
                success_once=int(episode['success_once'][index]),
                success_at_end=int(episode['success_at_end'][index]),
                return_value=float(episode['return'][index]),
                steps_to_first_success=(int(first_success[index]) if first_success[index] > 0 else ''),
                checkpoint_sha256=ckpt_hash, bank_sha256=bank_hash,
                actual_static_friction=actual_static[index], actual_dynamic_friction=actual_dynamic[index],
                actual_restitution=actual_restitution[index]))
            rows[-1]['return'] = rows[-1].pop('return_value')
        with (out / 'episodes.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(out / 'trajectory.npz', obs=np.stack(observations),
            actions=np.stack(actions), rewards=np.stack(rewards), success=success,
            cube_pose=np.stack(cube_poses), cube_velocity=np.stack(cube_velocities),
            goal_position=np.stack(goal_positions), time_seconds=np.arange(51) / base.control_freq)
        torch.save(states, out / 'states.pt')
        metadata = dict(status='completed', variant=args.variant, training_seed=args.seed, k=args.k,
            repeat_id=args.repeat_id, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=ckpt_hash,
            bank=str(args.bank.resolve()), bank_sha256=bank_hash, bank_metadata=bank['metadata'],
            initial_obs_max_error=initial_difference, num_envs=100, episode_steps=50,
            deterministic=True, partial_reset=False, auto_reset=False, reconfigure=True,
            official_agent_sha256=sha(official), source_sha256=sha(__file__),
            friction_env_sha256=sha(Path(__file__).parent / 'friction_env.py'),
            contact_conditioning_steps=args.contact_conditioning_steps,
            material_before_reset=before_reset, material_after_reset=after_reset,
            initial_states_scope='Saved actual actors/articulations; friction supplied by reconstructed scene',
            action_handling='Official actor mean, same env controller clipping as official evaluation',
            gpu_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv'], text=True),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            command=sys.argv, parameters_updated=False,
            state_replay_note='states.pt includes initial state and post-step states 1..50 with no final auto-reset')
        json_write(out / 'metadata.json', metadata)
        assert sha(args.checkpoint) == ckpt_hash, 'Checkpoint changed during evaluation'
        status.update(status='completed', episodes=100, steps=5000,
            elapsed_seconds=time.time()-status['started_unix'], initial_obs_max_error=initial_difference,
            success_once=float(episode['success_once'].mean()),
            success_at_end=float(episode['success_at_end'].mean()), mean_return=float(episode['return'].mean()))
        json_write(out / 'status.json', status)
        print(json.dumps(status), flush=True)
    except BaseException as error:
        status.update(status='failed', error=str(error), elapsed_seconds=time.time()-status['started_unix'])
        json_write(out / 'status.json', status)
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
