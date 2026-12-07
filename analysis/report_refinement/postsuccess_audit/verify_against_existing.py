"""Cross-check this audit against the separately implemented elevation audit.

python verify_against_existing.py --new /path/to/postsuccess_audit \
  --reference-elevation /path/to/trajectory_audit/elevation_per_episode.csv
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new',type=Path,required=True)
    p.add_argument('--reference-elevation',type=Path,required=True)
    a=p.parse_args()
    new=pd.read_csv(a.new/'elevation_latefailure_per_episode.csv')
    old=pd.read_csv(a.reference_elevation)
    merged=new.merge(old,on=['method','seed','k','scene'],validate='one_to_one',suffixes=('_new','_old'))
    checks={}
    for left,right in [('success_once_new','success_once_old'),('success_end_new','success_end_old'),
        ('late_failure','success_then_fail'),('sustained_elevation','sustained5_clearance_gt_2mm'),
        ('first_success_step_new','first_success_step_old'),('longest_elevation_samples','longest_clearance_gt_2mm')]:
        checks[left]=bool(np.array_equal(merged[left],merged[right]))
        assert checks[left]
    timing=pd.read_csv(a.new/'elevation_latefailure_timing_per_seed.csv')
    assert len(timing)==9
    assert np.array_equal(timing.sustained_and_late_failures,
                          timing.onset_after_final_loss+timing.onset_at_final_loss+timing.onset_before_final_loss)
    checks.update(episodes_compared=len(merged),nine_training_seed_rows=len(timing),timing_counts_partition=True)
    (a.new/'independent_elevation_crosscheck.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
