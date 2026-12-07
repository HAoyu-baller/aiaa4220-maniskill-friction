"""Engineering-only matched sliding probe; no policy training or test-bank use."""
import argparse
import csv
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reverse-condition-order', action='store_true',
                        help='Engineering validation: reverse condition blocks without changing any trial physics')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    import gymnasium as gym
    import numpy as np
    import sapien
    import torch
    from mani_skill.utils.structs import Pose
    from friction_env import audit_env

    started = time.monotonic()
    # Ten positions inside the normal cube initialization area; velocity points
    # toward the table center, never toward its nearest edge.
    positions = [(-0.08, -0.08), (-0.08, -0.04), (-0.08, 0.0),
                 (-0.08, 0.04), (-0.08, 0.08), (0.08, -0.08),
                 (0.08, -0.04), (0.08, 0.0), (0.08, 0.04), (0.08, 0.08)]
    speeds = [0.2, 0.4, 0.6]
    conditions = [(0.5, 0), (0.75, 0), (1.0, 0), (1.25, 0),
                  (1.5, 0), (1.0, 1), (1.0, 2)]
    if args.reverse_condition_order:
        conditions = list(reversed(conditions))
    trials = []
    for multiplier, repeat in conditions:
        for position_index, position in enumerate(positions):
            for speed in speeds:
                direction = np.array([-position[0], -position[1]], dtype=float)
                direction /= np.linalg.norm(direction)
                trials.append({'env_index': len(trials), 'k': multiplier,
                               'repeat': repeat, 'position_index': position_index,
                               'speed': speed, 'x0': position[0], 'y0': position[1],
                               'direction_x': float(direction[0]),
                               'direction_y': float(direction[1])})
    assert len(trials) == 210
    environment = gym.make('PushCubeFriction-v1', num_envs=len(trials),
                           friction_scales=[trial['k'] for trial in trials],
                           obs_mode='state', reward_mode='normalized_dense',
                           control_mode='pd_joint_delta_pos', sim_backend='physx_cuda',
                           render_mode='rgb_array', reconfiguration_freq=1)
    base = environment.unwrapped
    device = base.device
    states, rows = [], []
    maximum_contact = 0.0
    try:
        environment.reset(seed=90210, options={'reconfigure': True})
        audit = audit_env(environment)
        (args.output_dir / 'material_audit.json').write_text(json.dumps(audit, indent=2))
        xyz = torch.tensor([[trial['x0'], trial['y0'], base.cube_half_size]
                            for trial in trials], dtype=torch.float32, device=device)
        velocities = torch.tensor([[trial['direction_x'] * trial['speed'],
                                    trial['direction_y'] * trial['speed'], 0]
                                   for trial in trials], dtype=torch.float32, device=device)
        base.obj.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
        base.obj.set_linear_velocity(velocities)
        base.obj.set_angular_velocity(torch.zeros_like(velocities))
        # Move the entire arm well away. This is an explicitly engineering-only
        # intervention shared by all probe conditions, never used for PPO eval.
        base.agent.robot.set_pose(sapien.Pose(p=[-2.0, 0, 0]))
        base.agent.robot.set_qvel(torch.zeros_like(base.agent.robot.get_qvel()))
        base.scene._gpu_apply_all()
        base.scene.px.gpu_update_articulation_kinematics()
        base.scene._gpu_fetch_all()
        base.agent.controller.reset()
        initial_state = base.get_state_dict()
        torch.save(initial_state, args.output_dir / 'probe_initial_states.pt')
        actions = torch.zeros((len(trials), 8), dtype=torch.float32, device=device)
        actions[:, -1] = 1.0  # +1 keeps gripper open; zero would close to0.015m.

        def record(control_step):
            nonlocal maximum_contact
            position = base.obj.pose.p.detach().cpu().numpy()
            velocity = base.obj.linear_velocity.detach().cpu().numpy()
            angular = base.obj.angular_velocity.detach().cpu().numpy()
            contacts = np.zeros(len(trials))
            if control_step:
                for link in base.agent.robot.links:
                    forces = base.scene.get_pairwise_contact_forces(base.obj, link)
                    contacts = np.maximum(contacts, torch.linalg.vector_norm(
                        forces, dim=-1).detach().cpu().numpy())
            maximum_contact = max(maximum_contact, float(contacts.max()))
            states.append({'control_step': control_step, 'position': position,
                           'velocity': velocity, 'angular_velocity': angular,
                           'robot_contact_force': contacts})
        record(0)
        for step in range(1, 51):
            _, rewards, _, truncated, _ = environment.step(actions)
            assert torch.isfinite(rewards).all().item()
            record(step)
        assert bool(truncated.all().item())
        assert maximum_contact < 1e-5, ('Robot contacted probe cube', maximum_contact)
        assert np.isfinite(np.stack([sample['position'] for sample in states])).all()
        dt = 1.0 / base.control_freq
        required_samples = int(np.ceil(0.1 / dt))
        initial_position = states[0]['position']
        for index, trial in enumerate(trials):
            velocity_history = np.stack([sample['velocity'][index] for sample in states])
            linear_speeds = np.linalg.norm(velocity_history[:, :2], axis=-1)
            stopped_at = None
            # Require three below-threshold samples at20Hz to span >=0.1s.
            for end in range(required_samples, len(states)):
                start = end - required_samples
                if np.all(linear_speeds[start:end + 1] < 0.01):
                    stopped_at = start * dt
                    break
            displacement = states[-1]['position'][index] - initial_position[index]
            direction = np.array([trial['direction_x'], trial['direction_y']])
            row = dict(trial)
            row.update(projected_displacement_m=float(displacement[:2] @ direction),
                       final_xy_speed_mps=float(linear_speeds[-1]),
                       final_x=float(states[-1]['position'][index, 0]),
                       final_y=float(states[-1]['position'][index, 1]),
                       final_z=float(states[-1]['position'][index, 2]),
                       initial_vx=float(velocity_history[0, 0]),
                       initial_vy=float(velocity_history[0, 1]),
                       stop_time_seconds=stopped_at,
                       max_abs_angular_speed=float(np.linalg.norm(
                           np.stack([sample['angular_velocity'][index] for sample in states]), axis=-1).max()),
                       max_robot_contact_force=float(max(sample['robot_contact_force'][index]
                                                         for sample in states)))
            rows.append(row)
        with (args.output_dir / 'sliding_trials.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(args.output_dir / 'sliding_trajectories.npz',
                            time_seconds=np.arange(51) * dt,
                            position=np.stack([sample['position'] for sample in states]),
                            velocity=np.stack([sample['velocity'] for sample in states]),
                            angular_velocity=np.stack([sample['angular_velocity'] for sample in states]),
                            robot_contact_force=np.stack([sample['robot_contact_force'] for sample in states]))
        nominal = [row for row in rows if row['k'] == 1.0]
        noise_values = []
        monotonic_pairs = []
        for position_index in range(10):
            for speed in speeds:
                matched = [row for row in nominal if row['position_index'] == position_index and row['speed'] == speed]
                noise_values.append(max(row['projected_displacement_m'] for row in matched)
                                    - min(row['projected_displacement_m'] for row in matched))
                ordinary = sorted([row for row in rows if row['repeat'] == 0 and
                                   row['position_index'] == position_index and row['speed'] == speed], key=lambda row: row['k'])
                monotonic_pairs.append(all(ordinary[j + 1]['projected_displacement_m'] <=
                                           ordinary[j]['projected_displacement_m'] + 1e-5
                                           for j in range(4)))
        summary = {
            'purpose': 'Physics engineering probe only; no policy training, no final-test selection',
            'trials': 210, 'matched_scenarios': 30, 'horizon_control_steps': 50,
            'friction_scales': [0.5, 0.75, 1.0, 1.25, 1.5],
            'nominal_replicates_total': 3, 'sampling_hz': base.control_freq,
            'reverse_condition_order': args.reverse_condition_order,
            'condition_order': [{'k': float(k), 'repeat': int(repeat)} for k, repeat in conditions],
            'time_resolution_seconds': dt,
            'stop_definition': 'xy speed<0.01m/s for a sampled interval spanning>=0.1s',
            'max_nominal_repeat_displacement_range_m': float(max(noise_values)),
            'median_nominal_repeat_displacement_range_m': float(np.median(noise_values)),
            'monotonic_displacement_scenarios': int(sum(monotonic_pairs)),
            'max_cube_robot_contact_force': maximum_contact,
            'robot_pose_for_probe': [-2.0, 0, 0],
            'table_edge_note': 'Initial cube positions are in[-.08,.08]^2 and velocities point toward center',
            'effective_contact_mu_claim': False,
            'elapsed_seconds': time.monotonic() - started,
            'status': 'completed',
        }
        (args.output_dir / 'probe_summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        environment.close()


if __name__ == '__main__':
    main()
