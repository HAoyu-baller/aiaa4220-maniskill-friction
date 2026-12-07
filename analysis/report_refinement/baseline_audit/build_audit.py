from pathlib import Path
import csv,hashlib,json,shutil,statistics
p=Path(__file__).resolve().parent
root=Path.cwd()
source=p/'sources'
commit='a4a4f9272ad64b1564035874b605ceb687b63ed8'
github=f'https://github.com/mani-skill/ManiSkill/blob/{commit}/'
paths={
'ppo.py':'examples/baselines/ppo/ppo.py','ppo_fast.py':'examples/baselines/ppo/ppo_fast.py',
'baselines.sh':'examples/baselines/ppo/baselines.sh','README.md':'examples/baselines/ppo/README.md',
'rl_setup.md':'docs/source/user_guide/reinforcement_learning/setup.md',
'rl_baselines.md':'docs/source/user_guide/reinforcement_learning/baselines.md',
'push_cube.py':'mani_skill/envs/tasks/tabletop/push_cube.py',
'vector_wrapper.py':'mani_skill/vector/wrappers/gymnasium.py'}
manifest=[]
for dst,src in paths.items():
 manifest.append(dict(file='sources/'+dst,url=github+src,raw_url=f'https://raw.githubusercontent.com/mani-skill/ManiSkill/{commit}/'+src,sha256=hashlib.sha256((source/dst).read_bytes()).hexdigest(),retrieved='2026-12-07'))
for src,dst in [('outputs/ppo-baseline-20261031/scripts/run_baseline.py','course_run_baseline.py'),('outputs/ppo-baseline-20261031/scripts/run_ppo_logged.py','course_run_ppo_logged.py'),('work/grasp_analysis_20261207/code_package/maniskill-friction-study/config/B_protocol.portable.json','course_B_protocol.json')]:
 if (root/src).is_file():
  shutil.copy2(root/src,source/dst)
 elif not (source/dst).is_file():
  raise FileNotFoundError(f"Neither original source nor archived copy exists: {dst}")
 manifest.append(dict(file='sources/'+dst,local_source=src,sha256=hashlib.sha256((source/dst).read_bytes()).hexdigest(),retrieved='2026-12-07'))
manifest.append(dict(file='sources/wandb_report_entry.html',url='https://links-cdn.wandb.ai/wandb-public-images/links/stonet2000/k6lz966q.html',resolved_report_url='https://wandb.ai/stonet2000/ManiSkill/reports/PPO-Results--VmlldzoxMDQzNDMzOA',sha256=hashlib.sha256((source/'wandb_report_entry.html').read_bytes()).hexdigest(),retrieved='2026-12-07',limitation='Entry confirms official report exists. It contains metadata and a redirect, not numerical results; report tool access failed. No matched numerical result verified.'))
(p/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
rows=[
('Source and implementation','Unchanged official ppo.py + logging/fixed-state wrapper','ppo_fast.py + --cudagraphs; --compile remains false','ppo.py; ppo_fast.py:129-132,411-420; baselines.sh:8-13'),
('Requested transitions per seed','1,000,000','50,000,000','course_run_baseline.py:60-65; baselines.sh:10'),
('Actual fixed rollout budget','250 x 4,000 = 1,000,000 (logs verified)','floor(50,000,000/16,384) x16,384 = 49,987,584 (script-implied; no run log)','ppo_fast.py:310-313; course logs'),
('Training parallel environments','200','4096','course_B_protocol.json; baselines.sh:9'),
('Steps per environment per rollout','20','4','course_B_protocol.json; baselines.sh:9'),
('Batch / minibatch sizes','4,000 / 125','16,384 / 512','num_envs x rollout; 32 minibatches in both'),
('Update epochs','Up to 4; KL early stopping','Up to 8; KL early stopping','course_B_protocol.json; baselines.sh:9; ppo_fast.py:485-498'),
('Seeds','0, 1, 2','9351, 4796, 1788','course_B_protocol.json; baselines.sh:3'),
('Actor and critic','Separate 3x256 tanh MLPs; Gaussian policy with learned logstd','Same network widths, nonlinearities and output gain','ppo.py:125-144; ppo_fast.py:143-162'),
('Initial actor log standard deviation','-0.5; standard deviation exp(-0.5) about 0.607','0; standard deviation 1','ppo.py:144; ppo_fast.py:162'),
('Optimizer','Adam; lr 0.0003; epsilon 1e-5','Same lr and epsilon; device tensor lr/capturable option for CUDA Graphs','ppo.py:245; ppo_fast.py:399-404'),
('Common PPO parameters','gamma 0.8; lambda 0.9; clip 0.2; value coef 0.5; entropy coef 0; max gradient norm 0.5; target KL 0.1','Same values','ppo.py Args; ppo_fast.py Args'),
('Common switches','Anneal lr=false; norm advantage=true; clip value loss=false; finite_horizon_gae=false','Same active defaults','ppo.py Args; ppo_fast.py Args'),
('KL threshold check placement','Check minibatch KL before loss/backprop/optimizer update; stop inner and outer loops','Check returned pre-update KL only after update() has performed the optimizer step','ppo.py:399-406,435-441; ppo_fast.py:253-297,489-498'),
('Environment and robot','PushCube-v1; default Panda','Same','run_baseline.py; baselines.sh; push_cube.py:37,62'),
('Observation / controller / simulation','state / pd_joint_delta_pos / physx_cuda','Same','ppo.py:195-199; ppo_fast.py:329-333'),
('Reward','Stock normalized_dense; reward scale 1','Same','course_B_protocol.json; ppo.py and ppo_fast.py env configs'),
('Training reset','Partial reset enabled: reset on termination/success; otherwise horizon 50','Same','ppo.py:60,212; ppo_fast.py:71,346; push_cube.py:37'),
('Evaluation actions / horizon','Actor mean / 50 control steps','Same','ppo.py:281-283; ppo_fast.py:438-440'),
('Evaluation early success','Ignore terminations; no success-triggered reset','Same','ppo.py:62,213; ppo_fast.py:73,347; rl_setup.md Evaluation'),
('Evaluation scene reconfiguration','Frequency=1; saved robot/cube/goal state restored after scene rebuild','Frequency=1; new reset scenes, not the course saved bank','course_run_ppo_logged.py reset; ppo_fast.py:81,333,435'),
('Evaluation sample size','100 episodes per checkpoint/seed/condition','16 episodes per periodic evaluation','course_B_protocol.json; baselines.sh:11; ppo_fast.py:77,438'),
('Evaluation state sets','Common bank20000 for development; independent bank30000 nominal check; bank40000 for final B/M/A','Ordinary environment resets; no fixed shared bank implementation in script','course source; ppo_fast.py:425,435; study final protocol'),
('Development evaluation interval','25 iterations =100,000 transitions; includes initialization and separate final-budget check','25 iterations =409,600 transitions; script periodic checks; final checkpoint saved','ppo.py:100,276; ppo_fast.py:83,433,515-519; course_run_baseline.py'),
('Horizon-boundary auto reset','Original baseline uses default auto_reset=true and reads final_info before reset. Later friction evaluator sets auto_reset=false to preserve terminal simulator state','Default auto_reset=true; metrics from final_info','course_run_ppo_logged.py; evaluate_friction.py:94; vector_wrapper.py:40'),
('Numerical official gap','Own bank30000 success_once=96.67 +/-4.16%; step50=74.33 +/-11.68% (sample SD; 3 seeds)','No matched numeric score verified during this audit; report is public but inaccessible to text retrieval','baseline final CSVs; official README.md W&B link; sources/wandb_report_entry.html'),
('Interpretation','Course-budget reproduction of reference implementation, followed by controlled B/M/A comparison','Different benchmark recipe; no claim of matched-run replication or numerical performance parity','Audit conclusion')]
with (p/'baseline_protocol_comparison.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['dimension','course_B','pinned_official_benchmark','evidence']);w.writerows(rows)
paragraph='On independent nominal bank 30000, B reached 96.67 ± 4.16% episode success and 74.33 ± 11.68% step-50 success. This reproduces the reference implementation under the course budget, rather than the upstream benchmark protocol. The pinned benchmark uses ppo_fast.py with CUDA Graphs, 4,096 environments × four rollout steps, up to eight update epochs and 50M transitions; B uses ppo.py, 200 × 20, four epochs and 1M transitions [4, 7]. Initial policy log standard deviation also differs (0 versus −0.5). Both evaluate deterministic actions for 50 steps without success-triggered resets; our evaluation instead adds 100 shared initial states. No matched official numerical score was verified, so we make no direct performance-gap claim.'
(p/'main_paragraph.txt').write_text(paragraph+'\n')
short='The pinned benchmark uses ppo_fast.py with CUDA Graphs, 4,096 environments × four rollout steps, up to eight update epochs and 50M transitions; our course baseline uses ppo.py, 200 × 20, four epochs and 1M [4, 7]. Initial policy log standard deviation also differs (0 versus −0.5). Both use deterministic 50-step evaluation without success-triggered resets, while our evaluation adds 100 shared initial states. These protocol differences preclude a direct performance-gap claim; no matched official numerical score was verified.'
(p/'short_paragraph.txt').write_text(short+'\n')
print('paragraph words',len(paragraph.split()),'short words',len(short.split()),'table rows',len(rows))
print('files',*[x.name for x in p.iterdir()],sep='\n')
