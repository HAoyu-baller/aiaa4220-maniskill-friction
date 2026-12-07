"""Rebuild the post-presentation diagnostics using archived arrays, on CPU only."""
from pathlib import Path
import argparse,json,subprocess,sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cells',type=Path,default=ROOT/'raw/cells')
p.add_argument('--out',type=Path,default=Path('generated_post_presentation'))
a=p.parse_args();cells=a.cells.resolve();out=a.out.resolve()
assert cells.is_dir(),cells
out.mkdir(parents=True,exist_ok=True)
def run(script,*args):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],check=True)
run('analyze_kinematics.py','--run',cells.parent,'--out',out/'kinematic_audit')
run('trajectory_audit/analyze_elevation.py','--cells',cells,'--out',out/'trajectory_audit')
run('trajectory_audit/export_supplemental.py','--cells',cells,'--out',out/'trajectory_audit')
run('mechanism_audit/reward_decomposition.py','--cells',cells,'--out',out/'mechanism_audit')
run('mechanism_audit/audit_case_relative_motion.py','--cells',cells,'--out',out/'mechanism_audit')
run('make_figures.py','--data-root',out,'--output-dir',out/'figures')

# Check findings used in the report, preserving seed variation and all episodes.
episodes=pd.read_csv(out/'trajectory_audit/elevation_per_episode.csv')
counts=episodes.groupby('method').sustained5_clearance_gt_2mm.sum().reindex(list('BMA'))
assert counts.tolist()==[56,127,159],counts
k=pd.read_csv(out/'kinematic_audit/presentation_case_summary.csv')
rms=k.query('method=="A"').sort_values('seed').relative_position_rms_10_50_mm.to_numpy()
assert np.allclose(rms,[.4406396007444016,.5222638788424809],atol=1e-8)
rw=pd.read_csv(out/'mechanism_audit/reward_decomposition_seeds.csv')
occupancy=rw.groupby('method').success_occupancy_pct.mean().reindex(list('BMA'))
assert np.allclose(occupancy,[64.3106666667,61.196,47.6373333333],atol=1e-6)
audit=json.loads((out/'mechanism_audit/reward_audit.json').read_text())
assert audit['max_reward_abs_error']<1e-6
assert len(episodes)==4500
(out/'REPRODUCTION_CHECK.json').write_text(json.dumps({'status':'passed','episodes':4500,
    'new_training_steps':0,'new_simulator_episodes':0,'sustained_elevation_counts_B_M_A':counts.tolist(),
    'case_relative_RMS_mm':rms.tolist(),'success_occupancy_B_M_A_pct':occupancy.tolist(),
    'reward_max_abs_error':audit['max_reward_abs_error']},indent=2))
print('All post-presentation checks passed:',out)
