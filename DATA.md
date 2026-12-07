# Archive and data dictionary

The companion `06_原始实验记录/完整实验记录.zip` extracts to the original `outputs/` tree. Paths below use that extracted tree. The source records include machine-specific paths and are intended for private course review. The compact code repository uses relative paths.

| Repository location | Source in the full archive | Included fields and use |
| --- | --- | --- |
| `data/baseline/final_s*_bank30000.csv` | `ppo-baseline-20261031/seed_*/final_eval_episodes.csv` | All 300 phase 1 final nominal episodes, byte copies |
| `data/sensitivity/` | `friction-motivation-20261031/analysis/` | All 3,000 episodes, including controls. `custom` repeat 0 gives 1,500 principal episodes. The forward and reversed trials, summaries and forward material readbacks consumed by the validator are also included; the compact material file preserves the original coefficient and isolation fields. Full audit source: `friction-motivation-20261031/engineering/sliding_probe{,_reverse}/`. |
| `data/development/nominal_episodes.csv` | B: `ppo-baseline-20261031/seed_*/train_episodes.csv` (`eval` rows) plus `dev_final_episodes.csv`. M/A: `friction-{training,ablation}-20261102/seeds/seed_*/episodes.csv` (`eval` rows) plus `evaluation/stock_s*_k1/episodes.csv` | 9,900 records. Each row identifies arm, seed, nominal training checkpoint, initial state index and outcome. The separately evaluated endpoint carries step 1,000,000. |
| `data/development/final_friction_per_seed_B_M_A.csv` | `friction-ablation-20261102/analysis/final_friction_per_seed_B_M_A.csv` | Development comparison cells, used only for the development versus held-out summary |
| `data/final/cells/{B,M,A}/s*_k*/` | `heldout-final-20261109/cells/`, same subdirectory | The episode CSVs are byte copies. The compact NPZs preserve success, rewards, cube pose and goal position exactly, including dtypes. Compact metadata keeps the experiment identity, bank, checkpoint, evaluator and other fields used by the frozen analysis. |
| `checks/final_source_hashes.csv` | SHA-256 of each full and compact record | Links every final CSV, NPZ and compact metadata/status record to the full snapshot. The original metadata, full NPZs, simulator `states.pt`, logs and audits are retained in the companion archive. |
| `data/inputs/` | `heldout-final-20261109/inputs/` for the 9 final policies and final bank. Initial B weights come from `ppo-baseline-20261031/seed_*/checkpoints_and_tensorboard/ckpt_1.pt`. The other two banks come from `ppo-baseline-20261031/banks/`. | All nine 1M policies, three paired and untrained initial B states, and frozen banks for simulation replay |
| `config/`, `data/final/protocol.json` | Phase 1 manifest, phase 3/4 protocols and `heldout-final-20261109/protocol.json` | B/M/A extracts omit local machine identifiers. The final protocol is byte identical to the frozen run. The full M/A protocols are preserved in their phase directories. `gpu-pip-freeze.txt` is the historical inventory; its build-machine file reference is retained in this inventory only. |
| `analysis/`, `simulation/` | `heldout-final-20261109/analysis_code` and `code`, phase 1 scripts, and the frozen phase 2–4 code snapshots | Original final summarizer, final figure generator, simulation wrappers and material intervention. `report_figures.py` is the portable version of the two additional study-summary figures. Cluster launchers and job histories remain in the full archive. |

The included final poses have 51 time frames (reset then 50 actions). The 50 success flags and rewards correspond to the action results. One episode = one arm, one training seed, one friction multiplier and one initial state. Repeating an initial state across policies establishes a paired comparison.

Rates in CSVs are fractions. `success_once` means success at least once over 50 steps; `success_at_end` is success specifically at step 50. Success requires horizontal center-to-target distance <0.10 m and cube center height <0.025 m at the same step. `steps_to_first_success` is one-based in control steps and empty for failures. `return` sums the official normalized dense reward over 50 steps, with units of reward per episode. Each arm's final estimate first averages the five conditions equally within a training seed, then averages three seeds. Error bars over seeds describe training variation (sample SD, n=3). Source JSONs and plots retain the relevant conditional definitions. The final bank has been evaluated. Further method selection requires a separately designated test set for a new held-out claim.

## Full trajectory extension

The compact data/final/cells arrays are unchanged. The new behavioural analysis
also ships original full trajectory.npz copies under analysis/post_presentation/raw/cells
including obs, actions, cube_velocity and time_seconds. These preserve the original
evaluation SHA256 values and enable kinematic and reward diagnostics. New sources,
methods, exclusions and checks are recorded in the extension README and tables.
