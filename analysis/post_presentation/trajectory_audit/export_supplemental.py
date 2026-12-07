"""Supplemental tables and independent corner check; run after analyze_elevation.py."""
from pathlib import Path
from itertools import product
import argparse, json, platform
import numpy as np
import pandas as pd

default_cells=Path.cwd()/'outputs/heldout-final-20261109/cells'
if not default_cells.exists() and (Path.cwd()/'data/final/cells').exists():
    default_cells=Path.cwd()/'data/final/cells'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cells',type=Path,default=default_cells)
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
args=parser.parse_args()
DATA=args.cells.resolve()
OUT=args.out.resolve()
OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(OUT/'elevation_per_episode.csv')
cols=['sustained5_clearance_gt_2mm','sustained5_clearance_gt_5mm',
      'end_clearance_gt_2mm','any_z_ge_25mm','success_once','success_end']
df.groupby(['method','seed','k'])[cols].mean().reset_index().to_csv(OUT/'elevation_per_cell.csv',index=False)

rows=[];largest=0;sample_count=0
for method in ['B','M','A']:
    for path in sorted((DATA/method).glob('*/trajectory.npz')):
        pose=np.load(path)['cube_pose'].astype(float)
        sample=pose[::7,::11].reshape(-1,7)
        quat=sample[:,3:];quat/=np.linalg.norm(quat,axis=-1,keepdims=True)
        w,x,y,z=quat.T
        analytical=sample[:,2]-.02*(abs(2*(x*z-w*y))+abs(2*(y*z+w*x))+abs(1-2*(x*x+y*y)))
        corners=.02*np.array(list(product([-1,1],repeat=3)))
        v=quat[:,None,1:];wv=quat[:,None,:1];c=corners[None,:,:]
        # Direct quaternion-vector product, independent of the R-row formula.
        rotated=(2*np.sum(v*c,axis=-1,keepdims=True)*v+
            (wv*wv-np.sum(v*v,axis=-1,keepdims=True))*c+2*wv*np.cross(v,c))
        vertices=rotated+sample[:,None,:3]
        direct=vertices[:,:,2].min(-1)
        err=np.max(abs(direct-analytical));largest=max(largest,err);sample_count+=len(sample)
        assert err<1e-12
        seed=int(path.parent.name[1]);k=float(path.parent.name.split('_k')[1].replace('p','.'))
        if k!=1:continue
        for s,scene in [(1,5),(2,35)]:
            if s!=seed:continue
            a=np.load(path);p=pose[:,scene];q=p[:,3:];q/=np.linalg.norm(q,axis=-1,keepdims=True)
            w,x,y,z=q.T;rz=np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]).T
            bottom=p[:,2]-.02*abs(rz).sum(-1)
            d=np.linalg.norm(p[:,:2]-a['goal_position'][:,scene,:2],axis=1)
            for t in range(51):
                rows.append(dict(method=method,seed=seed,k=k,scene=scene,step=t,time_s=a['time_seconds'][t],
                    center_z_mm=p[t,2]*1000,bottom_clearance_mm=bottom[t]*1000,xy_goal_distance_mm=d[t]*1000,
                    official_success=None if t==0 else int(a['success'][t-1,scene]),inside_xy=int(d[t]<.1),
                    face_tilt_deg=float(np.degrees(np.arccos(np.clip(np.max(abs(rz[t])),0,1))))))
pd.DataFrame(rows).to_csv(OUT/'case_geometry_timeseries.csv',index=False)
(OUT/'independent_geometry_check.txt').write_text(
    f'Hamilton quaternion rotation of eight cube vertices vs analytical support-bound formula: '
    f'{sample_count} saved poses, maximum absolute error={largest:.3e} m. No simulation.\n')
(OUT/'analysis_environment.json').write_text(json.dumps(dict(python=platform.python_version(),
    numpy=np.__version__,pandas=pd.__version__,platform=platform.platform()),indent=2))
print('Supplemental export complete; corner check:',sample_count,'poses; max error:',largest)
