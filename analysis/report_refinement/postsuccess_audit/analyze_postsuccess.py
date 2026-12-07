"""Offline descriptive post-success audit; never imports or runs a policy.

Run with Python 3, numpy and pandas (matplotlib optional for --figure):
  python analyze_postsuccess.py --cells /path/to/cells --out /path/to/results

Inputs: 45 cells/{B,M,A}/s{seed}_k{k}/trajectory.npz and metadata.json.
See ANALYSIS_PLAN.txt and methods.txt for estimands and temporal alignment.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

METHODS = ('B', 'M', 'A')
SEEDS = (0, 1, 2)
KS = (.5, .75, 1., 1.25, 1.5)
HORIZON, FOLLOWUP = 50, 20


def longest_run(mask):
    best = curr = 0
    first_qualifying_start = -1
    for state, flag in enumerate(mask, 1):
        curr = curr + 1 if flag else 0
        best = max(best, curr)
        if curr == 5 and first_qualifying_start < 0:
            first_qualifying_start = state - 4
    return best, first_qualifying_start


def clearance(pose):
    q = pose[..., 3:].astype(np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    assert np.max(np.abs(norms - 1)) < 1e-4
    w, x, y, z = np.moveaxis(q / norms, -1, 0)
    row = np.stack((2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1)
    return pose[..., 2] - .02 * np.abs(row).sum(-1)


def load_cells(root):
    cells, hashes = {}, []
    for method in METHODS:
        for path in sorted((root / method).glob('*/trajectory.npz')):
            meta = json.loads(path.with_name('metadata.json').read_text())
            seed, k = int(meta['training_seed']), float(meta['k'])
            d = {key: value.copy() for key, value in np.load(path).items()}
            assert d['obs'].shape == (51, 100, 35)
            assert d['cube_pose'].shape == (51, 100, 7)
            assert d['actions'].shape == (50, 100, 8)
            assert d['success'].shape == d['rewards'].shape == (50, 100)
            assert np.allclose(d['time_seconds'], np.arange(51)/20)
            assert np.allclose(d['obs'][..., 28:35], d['cube_pose'], atol=1e-6)
            assert np.allclose(d['obs'][..., 25:28], d['goal_position'], atol=1e-6)
            assert np.allclose(d['goal_position'], d['goal_position'][0])
            d['xy'] = np.linalg.norm((d['cube_pose'][..., :2] - d['goal_position'][..., :2]).astype(np.float64), axis=-1)
            d['bottom'] = clearance(d['cube_pose'])
            expected_success = (d['xy'][1:] < .1) & (d['cube_pose'][1:, :, 2] < .025)
            assert np.array_equal(expected_success, d['success'])
            d['first'] = np.where(d['success'].any(0), d['success'].argmax(0)+1, -1)
            d['arm_delta'] = .1 * np.clip(d['actions'][..., :7].astype(np.float64), -1, 1)
            d['arm_norm'] = np.linalg.norm(d['arm_delta'], axis=-1)
            d['gripper_target_mm'] = 15 + 25*np.clip(d['actions'][..., -1].astype(np.float64), -1, 1)
            d['finger_sum_mm'] = 1000*d['obs'][..., 7:9].astype(np.float64).sum(-1)
            d['tcp'] = d['obs'][..., 18:21].astype(np.float64)
            cells[method, seed, k] = d
            for source in (path, path.with_name('metadata.json')):
                hashes.append(dict(path=source.relative_to(root).as_posix(), sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    assert len(cells) == 45
    for seed in SEEDS:
        for k in KS:
            for method in ('M', 'A'):
                for key in ('cube_pose', 'goal_position', 'obs'):
                    assert np.allclose(cells['B', seed, k][key][0], cells[method, seed, k][key][0], atol=1e-6)
    return cells, hashes


def summary_long(frame, group_keys, metric_names):
    rows = []
    for keys, subset in frame.groupby(group_keys, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        identifiers = dict(zip(group_keys, keys))
        for metric in metric_names:
            values = subset[metric].to_numpy(float)
            rows.append(dict(**identifiers, metric=metric, n_training_seeds=int(np.isfinite(values).sum()),
                             mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)),
                             **{f'seed{int(s)}': float(v) for s, v in zip(subset['seed'], values)}))
    return pd.DataFrame(rows)


def compute_dynamics(cells):
    cohort, curves, endpoints = [], [], []
    for seed in SEEDS:
        for k in KS:
            eligible = np.ones(100, dtype=bool)
            for method in METHODS:
                first = cells[method, seed, k]['first']
                eligible &= (first >= 1) & (first <= 30)
            ids = np.flatnonzero(eligible)
            assert len(ids) > 0
            cohort.append(dict(seed=seed, k=k, eligible=len(ids), scenes_total=100,
                               scene_ids=' '.join(map(str, ids))))
            for method in METHODS:
                d = cells[method, seed, k]
                first = d['first'][ids]
                pos = d['cube_pose'][..., :3].astype(np.float64)
                velocity = d['cube_velocity'].astype(np.float64)
                for lag in range(21):
                    t = first + lag  # state index, 1..50
                    xy_to_goal = pos[t, ids, :2] - d['goal_position'][t, ids, :2]
                    radial_velocity = np.sum(velocity[t, ids, :2] * xy_to_goal, -1) / np.maximum(d['xy'][t, ids], 1e-12)
                    vals = dict(
                        distance_to_goal_xy_mm=1000*d['xy'][t, ids],
                        radial_change_mm=1000*(d['xy'][t, ids] - d['xy'][first, ids]),
                        displacement_3d_mm=1000*np.linalg.norm(pos[t, ids]-pos[first, ids], axis=-1),
                        displacement_xy_mm=1000*np.linalg.norm(pos[t, ids, :2]-pos[first, ids, :2], axis=-1),
                        cube_speed_mm_s=1000*np.linalg.norm(velocity[t, ids], axis=-1),
                        cube_speed_xy_mm_s=1000*np.linalg.norm(velocity[t, ids, :2], axis=-1),
                        radial_velocity_mm_s=1000*radial_velocity,
                        tcp_displacement_mm=1000*np.linalg.norm(d['tcp'][t, ids]-d['tcp'][first, ids], axis=-1),
                        arm_delta_incoming_norm_rad=d['arm_norm'][t-1, ids],
                        gripper_incoming_target_mm=d['gripper_target_mm'][t-1, ids],
                        finger_sum_mm=d['finger_sum_mm'][t, ids],
                        reward=d['rewards'][t-1, ids],
                        success_fraction=d['success'][t-1, ids].astype(float),
                        center_height_mm=1000*pos[t, ids, 2],
                        clearance_mm=1000*d['bottom'][t, ids],
                        arm_delta_outgoing_norm_rad=(d['arm_norm'][t, ids] if lag < 20 else np.full(len(ids), np.nan)),
                        gripper_outgoing_target_mm=(d['gripper_target_mm'][t, ids] if lag < 20 else np.full(len(ids), np.nan)))
                    curves.append(dict(method=method, seed=seed, k=k, lag=lag, elapsed_seconds=lag/20,
                                       matched_scenes=len(ids), **{key: float(np.mean(value)) for key, value in vals.items()}))
                for scene, fs in zip(ids, first):
                    end = fs + 20
                    pt = pos[fs:end+1, scene]
                    tc = d['tcp'][fs:end+1, scene]
                    endpoints.append(dict(method=method, seed=seed, k=k, scene=int(scene), first_success_step=int(fs),
                        distance_at_success_mm=1000*d['xy'][fs, scene], distance_lag20_mm=1000*d['xy'][end, scene],
                        radial_change_lag20_mm=1000*(d['xy'][end, scene]-d['xy'][fs, scene]),
                        displacement_3d_lag20_mm=1000*np.linalg.norm(pt[-1]-pt[0]),
                        displacement_xy_lag20_mm=1000*np.linalg.norm(pt[-1, :2]-pt[0, :2]),
                        cube_path_next20_mm=1000*np.linalg.norm(np.diff(pt, axis=0), axis=-1).sum(),
                        tcp_path_next20_mm=1000*np.linalg.norm(np.diff(tc, axis=0), axis=-1).sum(),
                        speed_at_success_mm_s=1000*np.linalg.norm(velocity[fs, scene]),
                        speed_lag20_mm_s=1000*np.linalg.norm(velocity[end, scene]),
                        speed_mean_next20_mm_s=1000*np.linalg.norm(velocity[fs+1:end+1, scene], axis=-1).mean(),
                        arm_delta_success_action_norm_rad=d['arm_norm'][fs-1, scene],
                        arm_delta_next20_mean_norm_rad=d['arm_norm'][fs:end, scene].mean(),
                        gripper_target_next20_mean_mm=d['gripper_target_mm'][fs:end, scene].mean(),
                        finger_sum_next20_mean_mm=d['finger_sum_mm'][fs+1:end+1, scene].mean(),
                        reward_lag20=float(d['rewards'][end-1, scene]),
                        reward_next20_mean=float(d['rewards'][fs:end, scene].mean(dtype=np.float64)),
                        success_lag20=int(d['success'][end-1, scene]),
                        success_next20_fraction=float(d['success'][fs:end, scene].mean()),
                        success_continuous_next20=int(d['success'][fs:end, scene].all()),
                        recovered_after_loss_by_lag20=int(d['success'][end-1,scene] and not d['success'][fs:end,scene].all()),
                        success_end=int(d['success'][-1, scene])))
    return pd.DataFrame(cohort), pd.DataFrame(curves), pd.DataFrame(endpoints)


def compute_associations(cells):
    rows = []
    for (method, seed, k), d in cells.items():
        for scene in range(100):
            succ = d['success'][:, scene]
            once, end = bool(succ.any()), bool(succ[-1])
            late = once and not end
            longest, onset = longest_run(d['bottom'][1:, scene] > .002)
            first_any = np.flatnonzero(d['bottom'][1:, scene] > .002)
            final_run_start = int(np.flatnonzero(succ)[-1] + 2) if late else -1
            first = int(d['first'][scene])
            rows.append(dict(method=method, seed=seed, k=k, scene=scene, success_once=int(once),
                success_end=int(end), late_failure=int(late), never_success=int(not once),
                sustained_elevation=int(longest >= 5), longest_elevation_samples=longest,
                sustained_run_onset_step=onset, first_clearance_gt_2mm_step=(int(first_any[0]+1) if len(first_any) else -1),
                first_success_step=first, final_failure_run_start=final_run_start,
                sustained_onset_after_first_success=int(longest >= 5 and once and onset > first),
                sustained_onset_after_final_failure_start=int(longest >= 5 and late and onset > final_run_start),
                sustained_onset_same_final_failure_start=int(longest >= 5 and late and onset == final_run_start),
                sustained_onset_before_final_failure_start=int(longest >= 5 and late and onset < final_run_start)))
    episodes = pd.DataFrame(rows)
    raw, risks = [], []
    groupings = [('pooled', ['method']), ('per_seed', ['method', 'seed']), ('per_cell', ['method', 'seed', 'k'])]
    for level, keys in groupings:
        for identifiers, group in episodes.groupby(keys, sort=False):
            if not isinstance(identifiers, tuple):
                identifiers = (identifiers,)
            base = dict(level=level, **dict(zip(keys, identifiers)))
            for scope in ('all_episodes', 'ever_successful'):
                sub = group if scope == 'all_episodes' else group[group.success_once == 1]
                for exposure in (0, 1):
                    x = sub[sub.sustained_elevation == exposure]
                    for outcome in (0, 1):
                        raw.append(dict(**base, scope=scope, sustained_elevation=exposure,
                                        late_failure=outcome, count=int((x.late_failure == outcome).sum()),
                                        exposure_denominator=len(x), scope_denominator=len(sub)))
                    risks.append(dict(**base, scope=scope, sustained_elevation=exposure,
                        late_failures=int(x.late_failure.sum()), exposure_denominator=len(x), scope_denominator=len(sub),
                        late_failure_fraction=(float(x.late_failure.mean()) if len(x) else np.nan),
                        never_successes=int(x.never_success.sum())))
    timing = episodes[(episodes.sustained_elevation == 1) & (episodes.late_failure == 1)].groupby(['method', 'seed']).agg(
        sustained_and_late_failures=('scene','size'),
        onset_after_final_loss=('sustained_onset_after_final_failure_start','sum'),
        onset_at_final_loss=('sustained_onset_same_final_failure_start','sum'),
        onset_before_final_loss=('sustained_onset_before_final_failure_start','sum'))
    timing=timing.reindex(pd.MultiIndex.from_product([METHODS,SEEDS],names=['method','seed']),fill_value=0).reset_index()
    return episodes, pd.DataFrame(raw), pd.DataFrame(risks), timing


def make_plot(curve_seed, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.65))
    axes=axes.ravel()
    specs = [('distance_to_goal_xy_mm', 'XY distance to goal (mm)', 'a'),
             ('displacement_3d_mm', 'Cube displacement (mm)', 'b'),
             ('cube_speed_mm_s', 'Cube speed (mm/s)', 'c'),
             ('arm_delta_outgoing_norm_rad', 'Arm command norm (rad)', 'd'),
             ('gripper_outgoing_target_mm', 'Per-finger target (mm)', 'e'),
             ('reward', 'Normalized step reward', 'f')]
    colors = {'B':'#176DAD','M':'#D78500','A':'#8F4A90'}
    styles = {'B':'-', 'M':'--', 'A':':' }
    for ax, (metric, label, panel) in zip(axes, specs):
        for method in METHODS:
            sub=curve_seed[curve_seed.method==method].groupby('lag')[metric].agg(['mean','std']).dropna()
            t=sub.index.to_numpy()/20
            ax.plot(t,sub['mean'],label=method,color=colors[method],ls=styles[method],lw=1.6)
            ax.fill_between(t,sub['mean']-sub['std'],sub['mean']+sub['std'],color=colors[method],alpha=.12,linewidth=0)
        ax.set_xlabel('Time after first success (s)')
        ax.set_ylabel(label)
        ax.text(-.20,1.04,panel,transform=ax.transAxes,fontweight='bold',fontsize=10)
        ax.set_xlim(0,1)
        ax.grid(axis='y',alpha=.2,lw=.5)
    axes[0].axhline(100,color='#555555',ls=':',lw=.8)
    axes[0].legend(frameon=False,ncol=3,loc='upper left',fontsize=7)
    for index in (0, 1, 2, 3):
        axes[index].set_ylim(bottom=0)
    axes[5].set_ylim(0,1.12)
    fig.suptitle('Matched early-success cohort: 1,392 shared combinations\nMean ± sample SD of 3 training seeds; five frictions equally weighted',fontsize=8,y=.99)
    fig.subplots_adjust(left=.09,right=.985,bottom=.11,top=.87,wspace=.60,hspace=.65)
    fig.savefig(out/'post_success_dynamics.pdf',bbox_inches='tight')
    fig.savefig(out/'post_success_dynamics.png',dpi=400,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference-analysis',type=Path)
    parser.add_argument('--figure',action='store_true')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cells, hashes=load_cells(a.cells)
    cohort, curves, endpoints=compute_dynamics(cells)
    assert int(cohort.eligible.sum()) == 1392
    assert len(endpoints) == 1392*3
    assert np.allclose(curves.loc[curves.lag==0,'reward'],1,rtol=0,atol=1e-7)
    assert np.array_equal(curves.loc[curves.lag==0,'success_fraction'],np.ones(45))
    curve_metrics=[x for x in curves if x not in ['method','seed','k','lag','elapsed_seconds','matched_scenes']]
    ep_metrics=[x for x in endpoints if x not in ['method','seed','k','scene']]
    curve_seed=curves.groupby(['method','seed','lag'],as_index=False)[curve_metrics].mean()
    curve_summary=summary_long(curve_seed,['method','lag'],curve_metrics)
    ep_cell=endpoints.groupby(['method','seed','k'],as_index=False)[ep_metrics].mean()
    ep_seed=ep_cell.groupby(['method','seed'],as_index=False)[ep_metrics].mean()
    ep_summary=summary_long(ep_seed,['method'],ep_metrics)
    episodes, raw, risks, timing=compute_associations(cells)
    association_seed_risks=risks[(risks.level=='per_seed') & (risks.scope=='all_episodes')].copy()
    association_summary=association_seed_risks.groupby(['method','sustained_elevation'],as_index=False).agg(
        mean_seed_late_failure_fraction=('late_failure_fraction','mean'),
        sample_sd_seed_late_failure_fraction=('late_failure_fraction','std'))
    checks=dict(cells=len(cells), heldout_episodes=len(episodes), matched_combinations=int(cohort.eligible.sum()),
                matched_method_episodes=len(endpoints), policy_seeds_per_method=3,
                success_reconstruction='exact', initial_state_matching='allclose atol=1e-6',
                clearance_rule='z - 0.02 * sum(abs(normalized-quaternion rotation row z))',
                state_action_alignment='state[t] follows actions[t-1], rewards[t-1], success[t-1]',
                source_paths='relative to --cells; no machine-specific path required')
    ref=a.reference_analysis
    if ref:
        old=pd.read_csv(ref/'post_success_cohort.csv').rename(columns={'training_seed':'seed'})
        assert cohort.equals(old[cohort.columns])
        old_curves=pd.read_csv(ref/'post_success_distance.csv').rename(columns={'arm':'method','training_seed':'seed'})
        merged=curves.merge(old_curves,on=['method','seed','k','lag'],validate='one_to_one')
        error=float(np.max(np.abs(merged.distance_to_goal_xy_mm/1000-merged.mean_xy_distance_m)))
        assert error < 1e-7
        assert np.allclose(merged.success_fraction,merged.fraction_success,rtol=0,atol=1e-14)
        checks.update(previous_cohort='exactly identical IDs', previous_distance_curve_max_error_m=error)
    for name, frame in dict(matched_cohort=cohort, aligned_per_cell=curves, aligned_per_seed=curve_seed,
        aligned_summary=curve_summary, endpoint_per_episode=endpoints, endpoint_per_cell=ep_cell,
        endpoint_per_seed=ep_seed, endpoint_summary=ep_summary, elevation_latefailure_per_episode=episodes,
        elevation_latefailure_2x2=raw, elevation_latefailure_risks=risks,
        elevation_latefailure_seed_summary=association_summary, elevation_latefailure_timing_per_seed=timing).items():
        frame.to_csv(a.out/f'{name}.csv',index=False)
    pd.DataFrame(hashes).to_csv(a.out/'source_hashes.csv',index=False)
    (a.out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    if a.figure:
        make_plot(curve_seed,a.out)
    print(json.dumps(checks,indent=2))
    print(ep_summary[ep_summary.metric.isin(['radial_change_lag20_mm','displacement_3d_lag20_mm','speed_lag20_mm_s','arm_delta_next20_mean_norm_rad','reward_lag20','success_lag20'])].to_string(index=False))
    print(risks[risks.level=='pooled'].to_string(index=False))


if __name__=='__main__':
    main()
