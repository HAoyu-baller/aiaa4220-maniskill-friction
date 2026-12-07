# PushCube friction and PPO

Haoyu Ruan and Danchen Liu — AIAA 4220, 2026.

[Watch the held-out demo](demo/BMA_Heldout_Demo.mp4) · [Simulation commands](GPU.md) · [Public export](PUBLIC_EXPORT.md) · [License](LICENSE)

This repository contains the B (nominal), M (wide friction training) and A (narrow friction training) experiments on ManiSkill PushCube-v1. Each model used one million training steps with training seeds 0, 1 and 2. The main comparison, M versus B, used the chance of reaching the goal at least once during a complete 50-step episode. The following commands assume a shell opened in this repository.

## Rebuild the report on a CPU

The CPU analysis was tested with Python 3.12.5, NumPy 1.26.4, Matplotlib 3.10.8, Pillow 11.2.1 and Poppler. Install Poppler via Homebrew on macOS or the package manager on Linux (the Debian/Ubuntu package is `poppler-utils`). The plotting program uses `pdfinfo` and `pdffonts` to validate PDF export.

```sh
python3 -m venv .venv-base
. .venv-base/bin/activate
python -m pip install -r config/cpu-requirements.txt
python verify_archive.py
python reproduce.py --out generated
```

Use an empty output directory for each replay. The script verifies the shipped input hashes, computes the phase 1 baseline and phase 2 sensitivity summaries, recounts 9,900 nominal development episodes and validates 4,500 held-out episodes against the original per-step success, pose and reward arrays. It verifies the numeric contents of ten archived held-out tables and separately checks the nominal curves and seed AUCs against the recorded development tables. All input data, weights and analysis code needed by this command are in this archive. Package installation is the only step requiring an external package source.

| Main result, equally averaged over five friction levels per training seed | B | M | A |
| --- | ---: | ---: | ---: |
| Final `success_once` | 97.80% | 97.40% | 98.47% |
| Final `success_at_end` | 81.73% | 72.47% | 52.40% |
| Development nominal `success_once` AUC | 85.50% | 89.12% | 87.18% |

The primary held-out paired effect M−B was −0.40 ± 4.78 percentage points, with sample SD across three individual seed differences. The development AUC is the trapezoidal integral over eleven scheduled checks from 0 to 1M steps, divided by 1M. An initial-state bank is a set of actual robot, cube and goal states. A symbol such as 40000 identifies the bank's generating seed.

## Outputs for the report

| File in the generated directory | Contents |
| --- | --- |
| `physics_probe_validation.json` | Forward/reverse sliding checks: 210 + 210 trials, 30 matched starting scenarios |
| `baseline_bank30000.csv` and `baseline_sensitivity_bank20000.csv` | Three baseline reproductions and the five-condition baseline scan |
| `nominal_learning_curve_per_seed.csv`, `nominal_auc_and_runtime_per_seed.csv` | Recomputed learning curves and success-once AUC; the archived runtime columns are in `checks/` |
| `five_k_summary.csv`, `five_k_per_seed.csv`, `cell_per_seed.csv` | Main table, seed points and 45 simulation cells |
| `paired_summary.csv`, `paired_per_seed.csv`, `condition_summary.csv` | Primary and secondary paired contrasts over all five levels, four stress levels and single levels |
| `terminal_diagnosis.csv`, `post_success_cohort.csv`, `post_success_distance.csv` | Failure counts, matched early-arrival cohort and 20-step follow-up |
| `01_learning_auc`, `02_heldout_endpoints`, `heldout_friction_response`, `heldout_paired_contrasts`, `post_success_distance` | Five figures, each exported as PNG and vector PDF |

Read [DATA.md](DATA.md) for the extraction rules, full-archive mapping and figure provenance. See [GPU.md](GPU.md) for simulator installation, baseline and randomized training, physical probe and frozen-policy evaluation.

## Attribution and research record

The GPU experiments use the official ManiSkill PPO implementation at commit `a4a4f9272ad64b1564035874b605ceb687b63ed8`. ManiSkill uses Apache License 2.0. Its source and license remain available at the pinned [upstream repository](https://github.com/mani-skill/ManiSkill/tree/a4a4f9272ad64b1564035874b605ceb687b63ed8). A copy of the upstream license is in [references/ManiSkill-LICENSE.txt](references/ManiSkill-LICENSE.txt). The task, Panda controller and original reward are upstream components. This archive references the upstream PPO script and checks its SHA-256 when launching a simulation. The student study code covers the cube-material intervention, controlled comparisons and analyses.

Relevant sources are [PushCube-v1](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/mani_skill/envs/tasks/tabletop/push_cube.py), the [official PPO code](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/examples/baselines/ppo/ppo.py), [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) and the [ManiSkill project](https://github.com/mani-skill/ManiSkill). Earlier analysis and plotting scripts drew on the scientific visualization workflow described by [Kassis et al.](https://doi.org/10.48550/arXiv.2609.00065).

Codex assisted with experiment code, analysis, result audits, plotting and packaging. The report contribution appendix should identify who reviewed the files and reran which commands. Simulation inputs in this archive are outputs of these project runs. The upstream license applies to upstream material; the team’s original code and generated research artifacts are released under the root MIT license, with third-party exclusions listed in THIRD_PARTY_NOTICES.md.

## 7 December 2026 behavioural-analysis extension

The updated report adds a post-hoc response to presentation feedback about grasp-like
behaviour. See [the extension README](analysis/post_presentation/README.md) for CPU
reproduction of the new figures, geometry and reward analyses. No training or
evaluation episodes were added; the original data and endpoint conclusions remain
unchanged. The extension is additional to the base repository commit.

## Final refinement and verified release status — 7 December 2026

The final report refinement is in [analysis/report_refinement](analysis/report_refinement/README.md).
It adds the specific official-versus-course protocol comparison, aligned
post-success cube motion, robot commands and reward, and an explicitly
non-causal elevation/late-failure association. Course report and supporting DOCX/PDF files are delivered separately and omitted from this public export; their numerical evidence and analysis scripts remain included.

Keep the base and extension environments separate. The original analysis uses
NumPy 1.26.4 and its own dependency file; the post-presentation/refinement
analysis uses NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.11.2 and Pillow 13.0.0.
Do not install both requirement files into the same environment.

```sh
# First verify the entire release with the Python standard library.
python3 verify_archive.py

# Original tables and figures: explicitly create the separate base environment.
python3 -m venv .venv-base
.venv-base/bin/python -m pip install -r config/cpu-requirements.txt
.venv-base/bin/python reproduce.py --out generated_base

# Behavioural and final-refinement analyses: use a separate CPU environment.
python3 -m venv .venv-post
.venv-post/bin/python -m pip install -r analysis/post_presentation/requirements.txt
.venv-post/bin/python analysis/post_presentation/reproduce_post_presentation.py --out generated_post_presentation
.venv-post/bin/python reproduce_refinement.py --out generated_refinement
```

Use fresh, empty output directories. No command above performs training or new
simulation, and no external connection is needed after dependency installation.
`REFINEMENT_REPRODUCTION_CHECK.json` verifies all new numerical CSVs, 45 original
full NPZ hashes, all 4,500 previous elevation/outcome labels and the fixed
1,392-combination matched cohort. Figure source data are compared numerically;
rendered image/PDF byte identity is not required across renderer versions.

Execution status in this release:

- **Actually executed:** fresh extraction and archive integrity checks; the
  complete original CPU pipeline in a newly created pinned base environment;
  9,900 development and 4,500 held-out episode checks; ten original held-out
  table comparisons; original learning curves/AUC and five figure pairs.
- **Actually executed:** reward reconstruction for all 225,000 recorded
  transitions, independent selected-case quaternion checks, and the final
  refinement wrapper from the new package extraction. The complete previous
  behavioural wrapper also has an archived successful execution record.
- **Dry-run only:** 63 GPU launcher command cases (nine training, 45 final
  evaluations and nine stock nominal checks). No GPU dependency installation,
  PhysX/Vulkan startup, retraining or new policy evaluation was performed in
  this audit. GPU instructions remain in [GPU.md](GPU.md).

Audit evidence is in `analysis/report_refinement/repro_audit/`; it distinguishes
prior-release checks from the new refinement checks. Original base inputs,
compact evaluation arrays, 45 full trajectories, nine final checkpoints, three
initial checkpoints and three fixed-state banks are preserved. Archive-wide
`ARCHIVE_FILES.sha256` covers all shipped files except itself, and
`verify_archive.py` checks that manifest before a reproduction run.

This ZIP is a **computational reproduction package**, complete for its documented
CPU outputs. It is not every historical file: full historical videos, TensorBoard
histories, simulator-state dumps, engineering aborts and the private working
directory are not all included. Pinned Panda/table assets come from the upstream
ManiSkill checkout; a new GPU host still requires the documented driver/Vulkan
configuration. See PUBLIC_EXPORT.md for the public-export scope and THIRD_PARTY_NOTICES.md for retained upstream licensing.

## Behavioural diagnosis

![Post-success motion, commands and reward](analysis/report_refinement/postsuccess_audit/post_success_dynamics.png)

This conditional, post-hoc figure uses 1,392 matched early-success combinations and three training seeds per method. It is not evidence of a causal grasping failure. See the analysis methods and complete CSVs in `analysis/report_refinement/postsuccess_audit/`.
