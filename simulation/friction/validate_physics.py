"""Validate corrected matched probe and material-order invariance, no policies."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def load(path):
    return list(csv.DictReader((path / 'sliding_trials.csv').open()))


def key(row):
    return float(row['k']), int(row['repeat']), int(row['position_index']), float(row['speed'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe-dir', type=Path, required=True)
    parser.add_argument('--reverse-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, reverse = load(args.probe_dir), load(args.reverse_dir)
    summary = json.loads((args.probe_dir / 'probe_summary.json').read_text())
    audit = json.loads((args.probe_dir / 'material_audit.json').read_text())
    assert len(rows) == len(reverse) == 210
    assert audit['pre_gpu_material_isolation']['status'] == 'passed'
    assert audit['pre_gpu_material_isolation']['cube_mutation_checks'] == 210
    for body, row in zip(audit['cube'], rows):
        mat = body['collision_shapes'][0]['material']
        assert abs(mat['static_friction'] - .3 * float(row['k'])) < 1e-6
        assert abs(mat['dynamic_friction'] - .3 * float(row['k'])) < 1e-6
        assert mat['restitution'] == 0
    keyed = {key(row): row for row in rows}
    reversed_keyed = {key(row): row for row in reverse}
    assert len(keyed) == 210 and keyed.keys() == reversed_keyed.keys()
    differences = {str(k): abs(float(row['projected_displacement_m']) -
                       float(reversed_keyed[k]['projected_displacement_m'])) for k, row in keyed.items()}
    # Reordering changes scene offsets in the shared GPU world. 0.1mm is an
    # engineering position-comparison bound, not a policy effect threshold.
    invariance_tolerance = 1e-4
    effects = []
    for index in range(10):
        for speed in [.2, .4, .6]:
            low, high = keyed[(.5, 0, index, speed)], keyed[(1.5, 0, index, speed)]
            effects.append(float(low['projected_displacement_m']) - float(high['projected_displacement_m']))
    noise = summary['max_nominal_repeat_displacement_range_m']
    passed = (summary['monotonic_displacement_scenarios'] == 30 and min(effects) > noise
              and summary['max_cube_robot_contact_force'] == 0 and max(differences.values()) < invariance_tolerance)
    report = dict(passed=passed, total_main_trials=210, extra_order_validation_trials=210,
        matched_scenarios=30, monotonic_scenarios=summary['monotonic_displacement_scenarios'],
        largest_nominal_repeat_displacement_range_m=noise,
        smallest_low_to_high_displacement_change_m=min(effects),
        largest_low_to_high_displacement_change_m=max(effects),
        mean_low_to_high_displacement_change_m=statistics.mean(effects),
        max_material_condition_order_displacement_difference_m=max(differences.values()),
        order_invariance_tolerance_m=invariance_tolerance,
        order_invariance_tolerance_purpose='Engineering float32 GPU scene-position comparison; no policy gate was changed',
        all210trials_including_first_and_last_compared=True,
        first_main_trial=rows[0], matched_reverse_first_main_trial=reversed_keyed[key(rows[0])],
        material_isolation='passed', actual_cube_coefficients_read_back='passed',
        zero_cube_robot_contact=True, effective_contact_coefficient_claim=False,
        policy_effect_claim=False)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
