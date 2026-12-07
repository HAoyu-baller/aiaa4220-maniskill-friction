# Final report refinement: offline evidence and reproducibility

This extension adds the requested baseline-protocol comparison, post-success
kinematics/actions/rewards, elevation–late-failure timing and an independent
reproduction audit. It reuses existing recordings; there are no new trained
models, simulator episodes, selected checkpoints or revised primary outcomes.

## Reproduce the new numerical results and figures

From the repository root, use the **post-presentation environment**, separate
from the original CPU environment:

```sh
python3 -m venv .venv-post
. .venv-post/bin/activate
python -m pip install -r analysis/post_presentation/requirements.txt
python verify_archive.py
python reproduce_refinement.py --out generated_refinement
```

The wrapper finds inputs relative to its own file and can also be invoked by
absolute path from another working directory. `--out` must be empty. It verifies
the release manifest, recalculates all new post-success tables from 45 complete
trajectory arrays, compares all 4,500 outcome/elevation labels with the previous
independent geometry analysis, and redraws the compact baseline and six-panel
dynamics figures. It then compares every new numerical CSV with the shipped
reference tables. CSV tolerances are `rtol=1e-10`, `atol=1e-9`; no rounding is
applied to calculations. `REFINEMENT_REPRODUCTION_CHECK.json` records results.

The comparison identifies 1,392 shared early-success combinations, representing
4,176 method trajectories from nine trained policies. It is not a count of
independent policy replications. Original full NPZ hashes must match; sanitized
portable metadata and the archive-wide manifest are checked separately.

## Contents

- `baseline_audit/`: pinned upstream and course source snapshots, 27-dimension
  comparison, numerical baseline validation, and source URLs/hashes. Official
  benchmark settings are documented; a comparable official numerical score
  was not retrieved, so no numerical benchmark gap is invented.
- `postsuccess_audit/`: portable scripts, full source CSVs, analysis plan,
  time alignment, explicit denominators, three-seed summaries and final figure.
- `repro_audit/`: focused prior-release audit evidence, clean pinned base-CPU
  run logs, selected check outputs, 63 GPU launcher dry-run commands, and the
  final refinement wrapper check. No virtual environment or duplicated full
  generated-output directory is included.
- `figures/` and `make_compact_baseline.py`: unchanged baseline numerical data
  reformatted for the six-page report.
- Course-facing supporting DOCX/PDF files are omitted from the public export. The source tables, methods, figures and scripts remain included.

`postsuccess_audit/methods.txt` documents action/state alignment: state `t`
follows action `t-1`; outgoing command curves have lags 0–19 and state/reward
curves have lags 0–20. Whole-episode elevation is a post-hoc association that
often follows the final loss of success, not proof of a causal grasp failure.
Only three independent training seeds are available for each method.

## Execution boundary

The original CPU report pipeline was actually rerun from a fresh extraction
under the pinned original requirements. This new wrapper was actually rerun
from the newly staged extraction under the pinned extension requirements.
Selected old behavioural analyses were independently rerun; the complete
earlier extension wrapper has a separately archived successful run.

GPU installation, PhysX/Vulkan initialization, new training and new evaluation
were **not** executed in this audit. The 63 GPU commands were generated and
checked in dry-run mode only. The ZIP is a computational reproduction package,
not a complete copy of all historical videos, TensorBoard logs, saved simulator
states, engineering aborts or private working files. The main report is
delivered separately; all computational inputs for these documented commands
are included.
