"""Post-hoc mathematical audit of existing held-out rewards. No simulation."""
from pathlib import Path
import argparse,re,json
import numpy as np
import pandas as pd
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cells',type=Path,default=Path(__file__).resolve().parents[3]/'outputs/heldout-final-20261109/cells',help='Directory containing B/M/A cell subdirectories')
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent,help='Output directory')
args=parser.parse_args()
ROOT=args.out.resolve()
ROOT.mkdir(parents=True,exist_ok=True)
DATA=args.cells.resolve()
paths=sorted(DATA.glob('*/*/trajectory.npz'))
if len(paths)!=45:
    parser.error(f'Expected 45 cell trajectories, found {len(paths)} in {DATA}')
rows=[]
maxerr=0
for p in paths:
 d=np.load(p)
 cube=d['cube_pose'][1:,:,:3]
 tcp=d['obs'][1:,:,18:21]
 goal=d['goal_position'][1:,:,:3]
 suc=d['success'].astype(bool)
 dist=np.linalg.norm(cube+np.array([-.025,0,0])-tcp,axis=-1)
 rr=1-np.tanh(5*dist)
 reached=dist<.01
 xy=np.linalg.norm(cube[:,:,:2]-goal[:,:,:2],axis=-1)
 rp=1-np.tanh(5*xy)
 rz=1-np.tanh(5*np.abs(cube[:,:,2]-.02))
 calc=(rr+rp*reached+rp*rz*reached)/4
 calc=np.where(suc,1,calc)
 error=float(np.max(np.abs(calc-d['rewards'])))
 maxerr=max(maxerr,error)
 assert error<1e-6,(p,error)
 assert np.array_equal(suc,(xy<.1)&(cube[:,:,2]<.025))
 seed=int(re.search(r's(\d+)_',p.parent.name).group(1))
 k=float(p.parent.name.split('_k')[1].replace('p','.'))
 rows.append(dict(method=p.parent.parent.name,seed=seed,k=k,episodes=suc.shape[1],reward_max_error=error,
 mean_return=d['rewards'].sum(axis=0).mean(),success_frame_contribution=suc.sum(axis=0).mean(),
 nonsuccess_shaping_contribution=np.where(suc,0,calc).sum(axis=0).mean(),
 reaching_contribution=np.where(suc,0,rr/4).sum(axis=0).mean(),
 placement_contribution=np.where(suc,0,rp*reached/4).sum(axis=0).mean(),
 z_placement_contribution=np.where(suc,0,rp*rz*reached/4).sum(axis=0).mean(),
 success_occupancy_pct=suc.mean()*100,
 nonsuccess_mean_shaping=calc[~suc].mean(),
 nonsuccess_frames=int((~suc).sum())))
df=pd.DataFrame(rows);df.to_csv(ROOT/'reward_decomposition_cells.csv',index=False)
metrics=['mean_return','success_frame_contribution','nonsuccess_shaping_contribution','reaching_contribution','placement_contribution','z_placement_contribution','success_occupancy_pct','nonsuccess_mean_shaping']
seeds=df.groupby(['method','seed'])[metrics].mean().reset_index();seeds.to_csv(ROOT/'reward_decomposition_seeds.csv',index=False)
summary=seeds.groupby('method')[metrics].agg(['mean','std']);summary.to_csv(ROOT/'reward_decomposition_summary.csv')
paired=seeds.pivot(index='seed',columns='method',values=metrics)
print(summary.to_string())
for method in ['M','A']:
 delta=paired.xs(method,axis=1,level=1)-paired.xs('B',axis=1,level=1)
 print(method+' - B');print(delta.agg(['mean','std']).to_string())
print('max reward residual',maxerr)
(ROOT/'reward_audit.json').write_text(json.dumps(dict(cells=len(df),episodes=int(df.episodes.sum()),max_reward_abs_error=maxerr,threshold=1e-6,source_commit='a4a4f9272ad64b1564035874b605ceb687b63ed8'),indent=2))
