"""Post-hoc, deterministic analysis of archived trajectories only. No simulation."""
from pathlib import Path
import argparse, json, re, hashlib
import numpy as np
import pandas as pd

default_cells = Path.cwd() / 'outputs/heldout-final-20261109/cells'
if not default_cells.exists() and (Path.cwd() / 'data/final/cells').exists():
    default_cells = Path.cwd() / 'data/final/cells'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cells', type=Path, default=default_cells,
                    help='Held-out cells directory containing B/, M/, A/.')
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent,
                    help='Output directory; defaults to the script directory.')
args = parser.parse_args()
DATA = args.cells.resolve()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)

def longest(mask):
    padded = np.r_[False, mask, False].astype(int)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return int(np.max(ends-starts)) if len(starts) else 0

rows=[]
checks=[]
sources=[]
times=[]
for method in ['B','M','A']:
    paths=sorted((DATA/method).glob('*/trajectory.npz'))
    assert len(paths)==15
    for path in paths:
        m=re.fullmatch(r's([012])_k(\d+(?:p\d+)?)',path.parent.name)
        seed=int(m[1]); k=float(m[2].replace('p','.'))
        a=np.load(path)
        assert a['cube_pose'].shape == (51,100,7)
        pose=a['cube_pose'].astype('float64')
        z=pose[...,2]
        quat=pose[...,3:7]
        norm=np.linalg.norm(quat,axis=-1,keepdims=True)
        assert np.max(np.abs(norm-1))<1e-4
        quat=quat/norm
        w,x,y,qz=np.moveaxis(quat,-1,0)
        # SAPIEN raw pose is xyz + quaternion wxyz. Box half-size is 0.02 m.
        rz=np.stack((2*(x*qz-w*y),2*(y*qz+w*x),1-2*(x*x+y*y)),axis=-1)
        half_vertical=0.02*np.abs(rz).sum(-1)
        clearance=z-half_vertical
        # Any of the three cube axes may be vertical after rotations of the cube.
        face_tilt=np.degrees(np.arccos(np.clip(np.max(np.abs(rz),axis=-1),0,1)))
        dist=np.linalg.norm(pose[...,:2]-a['goal_position'][...,:2],axis=-1)
        success=a['success']
        reconstructed=(dist[1:]<0.10)&(z[1:]<0.025)
        assert np.array_equal(success,reconstructed),path
        dt=np.diff(a['time_seconds'])
        assert np.max(abs(dt-dt[0]))<1e-10
        checks.append(dict(method=method,seed=seed,k=k,
            max_qnorm_error=float(np.max(abs(norm-1))),
            initial_clearance_min_m=float(clearance[0].min()),
            initial_clearance_max_m=float(clearance[0].max()),
            min_clearance_m=float(clearance.min()),
            control_timestep_s=float(dt[0]),success_reconstruction='exact'))
        sources.append(dict(path=str(path.relative_to(DATA)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for ep in range(100):
            zz=z[1:,ep]; cc=clearance[1:,ep]; ss=success[:,ep]; dd=dist[1:,ep]
            first=int(np.argmax(ss)+1) if ss.any() else -1
            row=dict(method=method,seed=seed,k=k,scene=ep,success_once=int(ss.any()),
                success_end=int(ss[-1]),first_success_step=first,
                max_z_m=float(zz.max()),end_z_m=float(zz[-1]),
                max_clearance_m=float(cc.max()),end_clearance_m=float(cc[-1]),
                max_face_tilt_deg=float(face_tilt[1:,ep].max()),
                end_face_tilt_deg=float(face_tilt[-1,ep]),
                ever_inside_xy=int((dd<.1).any()),
                end_inside_xy=int(dd[-1]<.1),
                end_height_failure_inside_xy=int(dd[-1]<.1 and zz[-1]>=.025),
                never_success_but_ever_inside_xy=int(not ss.any() and (dd<.1).any()),
                ever_height_failure_inside_xy=int(((dd<.1)&(zz>=.025)).any()),
                steps_height_failure_inside_xy=int(((dd<.1)&(zz>=.025)).sum()),
                success_then_fail=int(ss.any() and not ss[-1]),
                late_failure_height_only=int(ss.any() and not ss[-1] and dd[-1]<.1),
                late_failure_xy=int(ss.any() and dd[-1]>=.1))
            for threshold in [.025,.03,.04,.05]:
                label=f'z_ge_{threshold*1000:g}mm'
                mask=zz>=threshold
                row['any_'+label]=int(mask.any())
                row['steps_'+label]=int(mask.sum())
                row['longest_'+label]=longest(mask)
                row['sustained5_'+label]=int(longest(mask)>=5)
            for tolerance in [.001,.002,.005]:
                label=f'clearance_gt_{tolerance*1000:g}mm'
                mask=cc>tolerance
                row['any_'+label]=int(mask.any())
                row['end_'+label]=int(mask[-1])
                row['steps_'+label]=int(mask.sum())
                row['longest_'+label]=longest(mask)
                row['sustained5_'+label]=int(longest(mask)>=5)
                row['sustained10_'+label]=int(longest(mask)>=10)
                row['first_'+label]=int(np.argmax(mask)+1) if mask.any() else -1
                row['ever_before_success_'+label]=int(mask[:first-1].any()) if first>0 else 0
                row['ever_after_success_'+label]=int(mask[first:].any()) if first>0 else 0
            rows.append(row)
        for step in range(51):
            times.append(dict(method=method,seed=seed,k=k,step=step,
                mean_z_m=float(z[step].mean()),mean_clearance_m=float(clearance[step].mean()),
                above_25mm_fraction=float((z[step]>=.025).mean()),
                clearance_gt2mm_fraction=float((clearance[step]>.002).mean()),
                clearance_gt5mm_fraction=float((clearance[step]>.005).mean())))

df=pd.DataFrame(rows)
assert len(df)==4500
assert df.groupby(['method','seed']).size().eq(500).all()
df.to_csv(OUT/'elevation_per_episode.csv',index=False)
pd.DataFrame(checks).to_csv(OUT/'geometry_checks.csv',index=False)
pd.DataFrame(sources).to_csv(OUT/'source_hashes.csv',index=False)
pd.DataFrame(times).to_csv(OUT/'timecourse_per_cell.csv',index=False)

binary_cols=[c for c in df.columns if c.startswith(('any_','end_clearance_gt','sustained5_','sustained10_','ever_before_success_','ever_after_success_'))]+[
    'success_once','success_end','ever_inside_xy','end_inside_xy','end_height_failure_inside_xy',
    'never_success_but_ever_inside_xy','ever_height_failure_inside_xy',
    'success_then_fail','late_failure_height_only','late_failure_xy']
means_cols=['max_z_m','end_z_m','max_clearance_m','end_clearance_m','max_face_tilt_deg','end_face_tilt_deg']
seed_summary=df.groupby(['method','seed'])[binary_cols+means_cols].mean().reset_index()
seed_summary.to_csv(OUT/'elevation_per_seed.csv',index=False)
counts=df.groupby('method')[binary_cols].sum()
counts.to_csv(OUT/'elevation_method_counts.csv')
summary=[]
for method in ['B','M','A']:
    g=seed_summary[seed_summary.method==method]
    for metric in binary_cols+means_cols:
        vals=g[metric].to_numpy()
        summary.append(dict(method=method,metric=metric,mean=float(vals.mean()),
            seed_sd=float(vals.std(ddof=1)),seed0=float(vals[0]),seed1=float(vals[1]),seed2=float(vals[2]),
            episode_count=int(counts.loc[method,metric]) if metric in binary_cols else None,
            denominator_episodes=1500,independent_training_seeds=3))
pd.DataFrame(summary).to_csv(OUT/'elevation_summary.csv',index=False)

# Descriptive associations only: lift status was not randomly assigned.
conditional=[]
for method in ['B','M','A']:
    for seed in [0,1,2]:
        for raised in [0,1]:
            g=df[(df.method==method)&(df.seed==seed)&(df.sustained5_clearance_gt_2mm==raised)]
            conditional.append(dict(method=method,seed=seed,sustained5_clearance_gt_2mm=raised,n=len(g),
                success_once_count=int(g.success_once.sum()),success_end_count=int(g.success_end.sum()),
                success_once_rate=float(g.success_once.mean()) if len(g) else None,
                success_end_rate=float(g.success_end.mean()) if len(g) else None))
pd.DataFrame(conditional).to_csv(OUT/'elevation_conditional_success.csv',index=False)

print(counts[['any_z_ge_25mm','any_z_ge_30mm','any_z_ge_40mm','any_z_ge_50mm',
              'any_clearance_gt_2mm','sustained5_clearance_gt_2mm','end_clearance_gt_2mm',
              'never_success_but_ever_inside_xy','end_height_failure_inside_xy']].to_string())
print(seed_summary[['method','seed','sustained5_clearance_gt_2mm','sustained5_clearance_gt_5mm',
                    'max_z_m','end_z_m','max_clearance_m','end_clearance_m']].to_string(index=False))
print('Control timestep:',checks[0]['control_timestep_s'])
print('Min clearance:',min(c['min_clearance_m'] for c in checks))
print('Finished',len(df),'episodes')
