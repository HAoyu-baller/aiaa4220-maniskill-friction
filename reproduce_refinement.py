"""Reproduce the final offline report refinement using only this archive.

Use the separate environment defined by analysis/post_presentation/requirements.txt.
The original CPU pipeline uses its own config/cpu-requirements.txt environment.
No ManiSkill import, network request, policy execution or simulation occurs here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd


def run(script, args, log):
    command=[sys.executable,str(script),*map(str,args)]
    process=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log.write_text(process.stdout)
    if process.returncode:
        print(process.stdout,file=sys.stderr)
        raise RuntimeError(f'{script.name} failed; see {log}')
    print(f'Passed {script.name}; log: {log.name}')


def compare_csv(actual, expected):
    x,y=pd.read_csv(actual),pd.read_csv(expected)
    pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1e-10,atol=1e-9)
    return dict(file=expected.name,rows=len(x),columns=len(x.columns),status='passed',
                rtol=1e-10,atol=1e-9)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('generated_refinement'))
    a=parser.parse_args()
    root=Path(__file__).resolve().parent
    out=a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Use an empty --out directory; existing results are never overwritten.')
    out.mkdir(parents=True,exist_ok=True)
    new=root/'analysis/report_refinement'
    previous=root/'analysis/post_presentation'
    run(root/'verify_archive.py',['--root',root],out/'archive_verification.log')
    generated=out/'postsuccess_audit'
    run(new/'postsuccess_audit/analyze_postsuccess.py',[
        '--cells',previous/'raw/cells','--out',generated,
        '--reference-analysis',previous/'legacy_analysis','--figure'],out/'postsuccess.log')
    run(new/'postsuccess_audit/verify_against_existing.py',[
        '--new',generated,'--reference-elevation',previous/'trajectory_audit/elevation_per_episode.csv'],
        out/'independent_elevation_crosscheck.log')
    run(new/'make_compact_baseline.py',[
        '--data',root/'checks/nominal_learning_curve_per_seed.csv','--out',out/'figures'],out/'compact_baseline.log')
    csvs=sorted(p.name for p in (new/'postsuccess_audit').glob('*.csv') if p.name!='source_hashes.csv')
    comparisons=[compare_csv(generated/name,new/'postsuccess_audit'/name) for name in csvs]
    comparisons.append(compare_csv(out/'figures/figure1_baseline_data_percent.csv',new/'figures/figure1_baseline_data_percent.csv'))
    # Source metadata was intentionally made portable in the earlier release;
    # full original NPZ files must still match the analysis-time source hashes.
    hashes=pd.read_csv(new/'postsuccess_audit/source_hashes.csv')
    npz_hashes=hashes[hashes.path.str.endswith('/trajectory.npz')]
    assert len(npz_hashes)==45
    for row in npz_hashes.itertuples():
        actual=hashlib.sha256((previous/'raw/cells'/row.path).read_bytes()).hexdigest()
        assert actual==row.sha256, row.path
    verification=json.loads((generated/'verification.json').read_text())
    assert verification['heldout_episodes']==4500
    assert verification['matched_combinations']==1392
    assert verification['matched_method_episodes']==4176
    episodes=pd.read_csv(generated/'elevation_latefailure_per_episode.csv')
    totals=episodes.groupby('method')[['sustained_elevation','late_failure']].sum().loc[['B','M','A']]
    assert totals.sustained_elevation.tolist()==[56,127,159]
    assert totals.late_failure.tolist()==[241,374,691]
    independent=json.loads((generated/'independent_elevation_crosscheck.json').read_text())
    assert independent['episodes_compared']==4500
    checks=dict(status='passed',new_training_steps=0,new_simulator_episodes=0,
        heldout_episodes=4500,matched_shared_combinations=1392,matched_method_episodes=4176,
        original_full_npz_hash_matches=45,independent_previous_elevation_rows_matched=4500,
        csv_comparisons=comparisons,sustained_elevation_counts_B_M_A=[56,127,159],
        late_failure_counts_B_M_A=[241,374,691],
        numerical_comparison='All shipped new numerical CSVs, plus compact baseline data, matched with rtol=1e-10 and atol=1e-9.',
        figure_files=['postsuccess_audit/post_success_dynamics.png','postsuccess_audit/post_success_dynamics.pdf',
                      'figures/figure1_baseline_compact.png','figures/figure1_baseline_compact.pdf'],
        note='PDF/PNG bytes are not compared because rendering/library metadata can differ; numerical figure inputs are compared.',
        python=sys.version,numpy=np.__version__,pandas=pd.__version__)
    (out/'REFINEMENT_REPRODUCTION_CHECK.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(f'PASS: {len(comparisons)} numerical CSV comparisons, 45 original full NPZ hashes, '
          '4,500 prior elevation rows and 1,392 matched combinations. No new simulation.')


if __name__=='__main__':
    main()
