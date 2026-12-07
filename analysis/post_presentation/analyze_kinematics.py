"""Descriptive analysis of archived trajectories; never executes a policy.

Observation layout is checked against the pinned task/Panda source (see sources).
The sum of two finger slide coordinates is a joint-opening descriptor, not a
certified contact gap. Relative-pose stability is not a contact-force detector.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

def rotation(q):
    q=np.asarray(q,dtype=np.float64)
    assert np.max(np.abs(np.linalg.norm(q,axis=-1)-1))<1e-4
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(q.shape[:-1]+(3,3))

def compute(run, out):
    out.mkdir(parents=True,exist_ok=True)
    episodes=[]; cases=[]; sources=[]; case_summary=[]
    for method in 'BMA':
        for path in sorted((run/'cells'/method).glob('*/trajectory.npz')):
            meta=json.loads(path.with_name('metadata.json').read_text())
            seed,k=meta['training_seed'],meta['k']
            d=np.load(path)
            obs=d['obs']; cube=d['cube_pose']; tcp=obs[...,18:25]
            assert obs.shape==(51,100,35)
            assert np.allclose(obs[...,28:35],cube,atol=1e-5)
            assert np.allclose(obs[...,25:28],d['goal_position'],atol=1e-5)
            p_rel=np.einsum('...ji,...j->...i',rotation(tcp[...,3:]),cube[...,:3]-tcp[...,:3])
            R_rel=np.einsum('...ji,...jk->...ik',rotation(tcp[...,3:]),rotation(cube[...,3:]))
            qsum=obs[...,7:9].sum(axis=-1)
            tcpdist=np.linalg.norm(cube[...,:3]-tcp[...,:3],axis=-1)
            centered=p_rel[10:]-p_rel[10:].mean(axis=0)
            rel_rms=np.sqrt((centered**2).sum(axis=-1).mean(axis=0))
            rel_to_t10=np.linalg.norm(p_rel[10:]-p_rel[10],axis=-1)
            rr=np.einsum('nij,tnik->tnjk',R_rel[10],R_rel[10:])
            angle=np.rad2deg(np.arccos(np.clip((np.trace(rr,axis1=-2,axis2=-1)-1)/2,-1,1)))
            dist=np.linalg.norm(cube[..., :2]-d['goal_position'][...,:2],axis=-1)
            success=d['success']
            assert np.array_equal(success,(dist[1:]<.1)&(cube[1:,:,2]<.025))
            for scene in range(100):
                episodes.append(dict(method=method,seed=seed,k=k,scene=scene,
                    finger_sum_mean_10_50_mm=float(qsum[10:,scene].mean()*1000),
                    tcp_cube_distance_mean_10_50_mm=float(tcpdist[10:,scene].mean()*1000),
                    relative_position_rms_10_50_mm=float(rel_rms[scene]*1000),
                    relative_position_max_change_from_step10_mm=float(rel_to_t10[:,scene].max()*1000),
                    relative_rotation_max_change_from_step10_deg=float(angle[:,scene].max()),
                    cube_displacement_10_50_mm=float(np.linalg.norm(cube[-1,scene,:3]-cube[10,scene,:3])*1000),
                    success_steps_pct=float(success[:,scene].mean()*100),
                    first_success_step=(int(success[:,scene].argmax())+1 if success[:,scene].any() else -1),
                    success_once=bool(success[:,scene].any()),success_at_end=bool(success[-1,scene]),
                    final_height_mm=float(cube[-1,scene,2]*1000),
                    final_distance_mm=float(dist[-1,scene]*1000)))
            if k==1 and seed in [1,2]:
                scene={1:5,2:35}[seed]
                case_summary.append(episodes[-100+scene].copy())
                for step in range(51):
                    cases.append(dict(method=method,seed=seed,k=k,scene=scene,step=step,
                        time_seconds=float(d['time_seconds'][step]),
                        cube_height_mm=float(cube[step,scene,2]*1000),
                        clearance_mm=float((cube[step,scene,2]-.02*np.abs(rotation(cube[step,scene,3:])[2]).sum())*1000),
                        finger_sum_mm=float(qsum[step,scene]*1000),
                        tcp_cube_distance_mm=float(tcpdist[step,scene]*1000),
                        relative_x_mm=float(p_rel[step,scene,0]*1000),
                        relative_y_mm=float(p_rel[step,scene,1]*1000),
                        relative_z_mm=float(p_rel[step,scene,2]*1000),
                        distance_to_goal_mm=float(dist[step,scene]*1000),
                        success=(bool(success[step-1,scene]) if step else False),
                        finger_action_unclipped=(float(d['actions'][step-1,scene,-1]) if step else np.nan)))
            sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    df=pd.DataFrame(episodes)
    assert len(df)==4500
    df.to_csv(out/'kinematic_episode_metrics.csv',index=False)
    metric=[x for x in df.columns if x not in ['method','seed','k','scene','first_success_step']]
    cell=df.groupby(['method','seed','k'],as_index=False)[metric].mean()
    cell.to_csv(out/'kinematic_cells.csv',index=False)
    seed=cell.groupby(['method','seed'],as_index=False)[metric].mean()
    seed.to_csv(out/'kinematic_per_seed.csv',index=False)
    seed.groupby('method')[metric].agg(['mean','std']).to_csv(out/'kinematic_summary.csv')
    pd.DataFrame(cases).to_csv(out/'presentation_case_timeseries.csv',index=False)
    pd.DataFrame(case_summary).to_csv(out/'presentation_case_summary.csv',index=False)
    (out/'sources.json').write_text(json.dumps(sources,indent=2))
    print(pd.DataFrame(case_summary).to_string(index=False))
    print(seed[['method','seed','success_steps_pct','relative_position_rms_10_50_mm','finger_sum_mean_10_50_mm']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=Path('outputs/heldout-final-20261109'))
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'kinematic_audit')
    a=p.parse_args();compute(a.run,a.out)
