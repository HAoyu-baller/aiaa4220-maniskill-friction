# Independent reproducibility audit — 7 December 2026

The 81,149,068-byte behavioural-extension ZIP has no blocking CPU reproduction defect. CRC validation and all 468 manifest entries passed. A fresh extraction contains nine final policies, three paired initial checkpoints, three state banks and all 45 original full trajectories, including observations and actions. All full-trajectory SHA-256 values match the original evaluation inventory, and their shared arrays exactly match the compact copies.

## Executed in this audit

- Created a fresh Python 3.12 environment and installed exactly the original CPU requirements: NumPy 1.26.4, Matplotlib 3.10.8 and Pillow 11.2.1. Poppler was supplied on PATH.
- Ran `python reproduce.py --out <fresh-directory>` from the fresh extraction. All checks passed: 9,900 development episodes, 4,500 held-out episodes, ten frozen held-out CSV comparisons, nominal curves/AUCs and five PNG/PDF figure pairs.
- Re-ran the reward decomposition from all 45 full trajectory files: all 225,000 recorded rewards agree with the source formula within 1.100 × 10⁻⁷.
- Re-ran the independent quaternion audit of the two selected A cases: 0.4406396007444016 and 0.5222638788424809 mm relative-position RMS.
- Generated and checked 63 dry-run launcher cases: nine training commands, 45 final-evaluation commands and nine stock nominal-development commands. These commands do not start the simulator.

The complete extension wrapper had already passed on the identical released scripts. Its recorded `REPRODUCTION_CHECK.json` is incorporated in `audit.json`; this audit deliberately used a complete fresh run for the original CPU pipeline and independent input/rerun checks for the extension, rather than repeating the same four figures again.

## Not executed

Linux/CUDA dependency installation, PhysX/Vulkan startup, GPU training, GPU evaluation, asset downloads, or any new simulation episode. CPU analysis success verifies the reported numbers and packaged data, not a newly trained policy or GPU installation on a different machine.

## Recommended small packaging changes

1. Copy `integration_files/verify_archive.py` to the repository root. After all report-analysis changes, regenerate `ARCHIVE_FILES.sha256` and run `python verify_archive.py` before either CPU workflow. This verifies new full raw arrays as well as the base inputs; the old `reproduce.py` already checks its own base-input manifest.
2. Add a short verification-status section to README. State exactly what was recomputed and identify GPU replay as command/input checked only.
3. Keep the two documented CPU environments separate. The base does not import pandas, while the extension correctly includes pandas in its requirements. No dependency fix is required.
4. Optional convenience fix: replace stale default `--cells` paths in individual extension scripts with their packaged `raw/cells` paths. The supported `reproduce_post_presentation.py` wrapper already passes valid paths to every stage, so this is not a blocker.
5. Describe the ZIP as a computational reproduction package. The companion archive retains full TensorBoard training histories, engineering aborts, saved simulator states and full videos. The ZIP is complete for its documented CPU outputs, but is not every historical file from the project.
6. Clarify GPU asset scope without inventing an untested download requirement: the pinned Panda agent uses `PACKAGE_ASSET_DIR/robots/panda/panda_v2.urdf`; the table scene builder uses its package-local `assets/table.glb`; the cube is procedural. Those assets come from the pinned upstream checkout. A fresh GPU host still needs the documented driver/Vulkan configuration.

Pinned upstream evidence for asset scope: [Panda](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/mani_skill/agents/robots/panda/panda.py), [table scene builder](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/mani_skill/utils/scene_builder/table/scene_builder.py).

## Suggested report wording

The reproduction archive supplies run commands, separate CPU/GPU environment records, nine final and three initial checkpoints, three fixed-state banks, and all 45 full evaluation trajectories. A fresh extraction reproduced the original report tables and figures from 9,900 development and 4,500 held-out episodes. New behavioural analyses reuse saved observations and actions. File hashes and recorded checks verify data provenance; GPU commands were inspected without rerunning training or simulation.

## Evidence files

`audit.json` distinguishes execution from source/command inspection. `inventory.json` and `content_checks.json` record archive checks. `base_cpu_pinned.log` and `base_cpu_pinned/` contain the fresh pinned-environment run. `cpu-audit-pip-freeze.txt` records the installed transitive dependencies. `dry_run_commands.txt` records all 63 generated simulator commands. `extension_reward_check/` and `extension_case_check/` contain the selected independent behavioural rechecks.

The audited ZIP SHA-256 is `bd0ba2ab0f38ab75d91c68828a1102b651f765fe7c373ea4a55244b04b5eb3cc`. This identifies the pre-refinement release only; regenerate hashes for the next release.
