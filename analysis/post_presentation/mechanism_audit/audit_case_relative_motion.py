"""Independent quaternion-vector audit of the two selected A demo cases."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cells',type=Path,default=Path(__file__).resolve().parents[3]/'outputs/heldout-final-20261109/cells')
p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
rows=[]
for seed,scene in [(1,5),(2,35)]:
    d=np.load(args.cells/f'A/s{seed}_k1/trajectory.npz')
    obs=d['obs'][:,scene,:]
    cube=d['cube_pose'][:,scene,:]
    tcp=obs[:,18:25]
    q=tcp[:,3:].astype('float64')
    q/=np.linalg.norm(q,axis=-1,keepdims=True)
    v=cube[:,:3]-tcp[:,:3]
    # Inverse rotation via quaternion-vector products, independent of the
    # matrix/einsum implementation in analyze_kinematics.py.
    cross=np.cross(-q[:,1:],v)
    relative=v+2*q[:,0,None]*cross+2*np.cross(-q[:,1:],cross)
    rel=relative[10:]
    rms=np.sqrt(np.mean(np.sum((rel-rel.mean(axis=0))**2,axis=1)))*1000
    actions=d['actions'][:,scene,-1]
    target=(.015+.025*np.clip(actions,-1,1))*1000
    fingers=obs[1:,7:9]*1000
    residual=fingers-np.maximum(target[:,None],0)
    rows.append(dict(seed=seed,scene=scene,relative_rms_mm=float(rms),
        t10=float(d['time_seconds'][10]),t50=float(d['time_seconds'][50]),
        cube_displacement_10_50_mm=float(np.linalg.norm(cube[50,:3]-cube[10,:3])*1000),
        finger_target_mean_10_50_mm=float(target[9:].mean()),
        finger_qpos_mean_10_50_mm=fingers[9:].mean(axis=0).tolist(),
        target_minmax_mm=[float(target[9:].min()),float(target[9:].max())],
        residual_to_physical_target_each_finger_mean_mm=residual[9:].mean(axis=0).tolist(),
        action_minmax=[float(actions[9:].min()),float(actions[9:].max())]))
    pd.DataFrame(dict(step=np.arange(1,51),raw_action=actions,target_mm=target,
        left_q_mm=fingers[:,0],right_q_mm=fingers[:,1],
        left_residual_mm=residual[:,0],right_residual_mm=residual[:,1])).to_csv(
        args.out/f'A_s{seed}_scene{scene}_finger_audit.csv',index=False)
(args.out/'independent_kinematic_audit.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
