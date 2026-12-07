"""Three fixed-budget official PPO runs on separate, explicitly assigned GPUs."""
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(os.environ['MS_PROJECT_DIR'])
EXPERIMENT = ROOT / 'experiments' / 'ppo_baseline_20261031'
PYTHON = str(ROOT / 'env/bin/python')
OFFICIAL = ROOT / 'ManiSkill/examples/baselines/ppo/ppo.py'
GPUS = {
    0: (0, 'GPU-d1415dc7-1bd2-4840-eb4b-8a237af37ccc'),
    1: (2, 'GPU-4f9e0ec8-1aa1-2547-0f88-4aeb2117925e'),
    2: (3, 'GPU-fecaf499-b139-998c-d18c-0942c1644770'),
}


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def checked_output(command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def run_process(command, env, out, status, log_name):
    status.update(command=command, phase_started_unix=time.time(), status='running')
    write_json(out / 'status.json', status)
    with open(out / log_name, 'w', buffering=1) as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        status['pid'] = process.pid
        write_json(out / 'status.json', status)
        return_code = process.wait()
    elapsed = time.time() - status['phase_started_unix']
    status.update(return_code=return_code, phase_seconds=elapsed)
    write_json(out / 'status.json', status)
    if return_code:
        raise RuntimeError(f"{status['phase']} seed {status['training_seed']} failed with {return_code}")
    return elapsed


def seed_run(seed):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import torch
    out = EXPERIMENT / f'seed_{seed}'
    out.mkdir(exist_ok=False)
    run_name = f'course_baseline_20261031_s{seed}'
    checkpoint = ROOT / 'runs' / run_name / 'final_ckpt.pt'
    assert not checkpoint.parent.exists(), f'Existing run: {run_name}'
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=GPUS[seed][1], BASELINE_TRAINING_SEED=str(seed),
               BASELINE_EPISODES_CSV=str(out / 'train_episodes.csv'),
               BASELINE_STATE_BANK=str(EXPERIMENT / 'banks/dev_bank.pt'))
    command = [PYTHON, '-u', 'scripts/run_ppo_logged.py',
        '--env-id', 'PushCube-v1', '--exp-name', run_name, '--seed', str(seed),
        '--num-envs', '200', '--num-steps', '20', '--total-timesteps', '1000000',
        '--num-minibatches', '32', '--update-epochs', '4',
        '--num-eval-envs', '100', '--num-eval-steps', '50', '--eval-freq', '25',
        '--no-eval-partial-reset', '--eval-reconfiguration-freq', '1',
        '--no-capture-video', '--no-track', '--save-model']
    status = {'training_seed': seed, 'phase': 'training', 'training_steps': 0,
              'gpu_index_at_start': GPUS[seed][0], 'gpu_uuid': GPUS[seed][1]}
    try:
        training_seconds = run_process(command, env, out, status, 'train.log')
        assert checkpoint.is_file(), 'Missing final checkpoint'
        events = EventAccumulator(str(checkpoint.parent), size_guidance={'scalars': 0}).Reload()
        actual_steps = max(event.step for event in events.Scalars('time/step'))
        assert actual_steps == 1000000, actual_steps
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert all(torch.isfinite(value).all().item() for value in weights.values())
        initial = torch.load(checkpoint.parent / 'ckpt_1.pt', map_location='cpu', weights_only=True)
        assert any(not torch.equal(initial[key], value) for key, value in weights.items())
        with open(out / 'tensorboard_scalars.csv', 'w') as output:
            writer = csv.writer(output)
            writer.writerow(['tag', 'step', 'value', 'wall_time'])
            for tag in events.Tags()['scalars']:
                for event in events.Scalars(tag):
                    writer.writerow([tag, event.step, event.value, event.wall_time])
        shutil.copytree(checkpoint.parent, out / 'checkpoints_and_tensorboard')
        status.update(training_steps=actual_steps, training_seconds=training_seconds,
                      training_throughput_steps_per_second=actual_steps / training_seconds,
                      checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        for bank_name, filename in [('dev', 'dev_final_episodes.csv'), ('final', 'final_eval_episodes.csv')]:
            status['phase'] = f'{bank_name}_evaluation'
            env.update(BASELINE_EPISODES_CSV=str(out / filename), BASELINE_EVALUATE_ONLY='1',
                       BASELINE_CHECKPOINT_STEP='1000000',
                       BASELINE_STATE_BANK=str(EXPERIMENT / f'banks/{bank_name}_bank.pt'))
            evaluation_command = [PYTHON, '-u', 'scripts/run_ppo_logged.py',
                '--env-id', 'PushCube-v1', '--exp-name', run_name + '_' + bank_name + '_eval',
                '--seed', '20000' if bank_name == 'dev' else '30000',
                '--evaluate', '--checkpoint', str(checkpoint), '--num-envs', '1',
                '--num-steps', '20', '--total-timesteps', '20', '--num-minibatches', '1',
                '--num-eval-envs', '100', '--num-eval-steps', '50', '--eval-freq', '25',
                '--no-eval-partial-reset', '--eval-reconfiguration-freq', '1',
                '--no-capture-video', '--no-track']
            seconds = run_process(evaluation_command, env, out, status, f'{bank_name}_evaluation.log')
            rows = list(csv.DictReader(open(out / filename)))
            assert len(rows) == 100 and all(int(row['episode_len']) == 50 for row in rows)
            status[bank_name + '_evaluation_seconds'] = seconds
            status[bank_name + '_evaluation_episodes'] = len(rows)
            if bank_name == 'final':
                status.update(evaluation_episodes=len(rows),
                    success_once=sum(int(row['success_once']) for row in rows) / len(rows),
                    success_at_end=sum(int(row['success_at_end']) for row in rows) / len(rows))
        status.update(status='completed', phase='completed', completed_unix=time.time())
        write_json(out / 'status.json', status)
        print(json.dumps(status), flush=True)
        return seed
    except BaseException as error:
        status.update(status='failed', error=str(error))
        write_json(out / 'status.json', status)
        raise


def main():
    EXPERIMENT.mkdir(parents=True, exist_ok=False)
    bank_source = ROOT / 'experiments/baseline_state_banks_20261031'
    bank_manifest = json.loads((bank_source / 'banks_manifest.json').read_text())
    assert bank_manifest['validation'] == 'passed'
    shutil.copytree(bank_source, EXPERIMENT / 'banks')
    manifest = {
        'task': 'PushCube-v1', 'algorithm': 'official ManiSkill PPO',
        'maniskill_commit': checked_output(['git', '-C', str(ROOT / 'ManiSkill'), 'rev-parse', 'HEAD']),
        'official_ppo_sha256': hashlib.sha256(OFFICIAL.read_bytes()).hexdigest(),
        'official_source_changes': checked_output(['git', '-C', str(ROOT / 'ManiSkill'), 'status', '--short']),
        'seeds': [0, 1, 2], 'training_steps_per_seed': 1000000,
        'train_num_envs': 200, 'rollout_steps': 20, 'batch_size': 4000, 'iterations': 250,
        'num_minibatches': 32, 'update_epochs': 4, 'learning_rate': 0.0003,
        'gamma': 0.8, 'gae_lambda': 0.9, 'clip_coef': 0.2, 'vf_coef': 0.5,
        'ent_coef': 0.0, 'target_kl': 0.1, 'anneal_lr': False, 'finite_horizon_gae': False,
        'evaluation_num_envs': 100, 'evaluation_episode_steps': 50,
        'evaluation_interval_training_steps': 100000,
        'dev_master_seed': 20000, 'final_evaluation_master_seed': 30000,
        'obs_mode': 'state', 'reward_mode': 'normalized_dense',
        'control_mode': 'pd_joint_delta_pos', 'partial_reset': True,
        'eval_partial_reset': False, 'eval_reconfiguration_freq': 1,
        'checkpoint_selection': 'Final 1m budget checkpoint; no best-checkpoint selection',
        'logging': 'Transition observer and fixed evaluation reset states; official training source unchanged',
        'evaluation_states': 'Fixed actual robot/cube/goal initial states; official scene reconfiguration retained',
        'gpu_mapping': GPUS, 'hardware_at_start': checked_output([
            'nvidia-smi', '--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu', '--format=csv']),
        'started_unix': time.time(), 'parallel_seeds': True,
        'run_order_note': 'User requested complete baseline first; no B/M/A interleaving. Throughput is descriptive.',
    }
    assert not manifest['official_source_changes'], 'Official repository is not clean'
    write_json(EXPERIMENT / 'manifest.json', manifest)
    scripts = EXPERIMENT / 'scripts'
    scripts.mkdir()
    for name in ['run_ppo_logged.py', 'run_baseline.py', 'state_banks.py', 'summarize_baseline.py', 'make_baseline_videos.py']:
        path = ROOT / 'scripts' / name
        if path.exists(): shutil.copy2(path, scripts / name)
    shutil.copy2(OFFICIAL, scripts / 'official_ppo.py')
    if (ROOT / 'metadata').exists(): shutil.copytree(ROOT / 'metadata', EXPERIMENT / 'environment_metadata')
    pipeline = {'status': 'running', 'pid': os.getpid(), 'started_unix': time.time(), 'completed_seeds': []}
    write_json(EXPERIMENT / 'pipeline_status.json', pipeline)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(seed_run, seed) for seed in manifest['seeds']]
            for future in concurrent.futures.as_completed(futures):
                pipeline['completed_seeds'].append(future.result())
                write_json(EXPERIMENT / 'pipeline_status.json', pipeline)
        pipeline.update(status='training_and_evaluation_completed', seconds=time.time()-pipeline['started_unix'])
    except BaseException as error:
        pipeline.update(status='failed', error=str(error), seconds=time.time()-pipeline['started_unix'])
        write_json(EXPERIMENT / 'pipeline_status.json', pipeline)
        raise
    write_json(EXPERIMENT / 'pipeline_status.json', pipeline)
    print(json.dumps(pipeline), flush=True)


if __name__ == '__main__':
    main()
