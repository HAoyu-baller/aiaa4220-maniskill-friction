# Licensing and attribution

The root MIT license applies to the team's original study code, writing,
plots and generated experiment data/checkpoints. It does not replace any
third-party copyright or license.

ManiSkill code and documentation copied or adapted in this repository remain
subject to Apache License 2.0. The full upstream license is retained in
[references/ManiSkill-LICENSE.txt](references/ManiSkill-LICENSE.txt).
Pinned source: https://github.com/mani-skill/ManiSkill/tree/a4a4f9272ad64b1564035874b605ceb687b63ed8

Upstream source snapshots appear in:

- `analysis/post_presentation/mechanism_audit/sources/`
- `analysis/report_refinement/baseline_audit/sources/` (except files named `course_*`, which are study records/code).

The original task, Panda controller, normalized dense reward and PPO algorithm
implementation are upstream components. The friction environment and reward
diagnostics build on those task definitions; they do not claim authorship of
the original algorithms. Retain upstream notices when redistributing or adapting
these files. Source manifests identify their pinned origins. External research
papers and websites retain their original rights; citing them does not license
them under this repository's MIT license.

The adapted task-environment files `simulation/friction/friction_env.py` and
`simulation/final/friction_env.py` are excluded from the root MIT grant and
retain the upstream Apache-2.0 terms. Changes implement the study's cube-friction
intervention and material-allocation controls. The archived upstream PPO README
also retains its CleanRL/LeanRL attribution; that attribution is not replaced by
student authorship.

A source-specific Panda URDF model snapshot and W&B HTML response are not bundled
in this public export. Their upstream URLs and original source hashes remain in
`references/omitted_reference_snapshots.json`; offline analysis does not require
these files. The original course archive retains its complete audit snapshots.
