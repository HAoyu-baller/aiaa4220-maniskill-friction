# Public export, 7 December 2026

This is a separate public export of the verified course reproduction archive.
The course submission archive is retained without modification.

Included: baseline, friction intervention and ablation code; CPU analysis and
GPU replay commands; dependency records; original data; nine final and three
initial checkpoints; three state banks; all 45 full trajectories; behavioural
diagnostic code and figures; and the original illustrative held-out demo.

Omitted: course report/supporting Word and PDF documents containing student IDs.
Course handbooks, rubrics, templates, private server credentials and working
directory/Git history are not published. Historical private path prefixes in
audit/provenance text are replaced by `<WORKSPACE>`, `<COURSE_FOLDER>` or
`<LOCAL_USER>` / `<SERVER_PROJECT>`; these are provenance labels, not executable installation paths.
Original code, model, bank and raw trajectory bytes are preserved. A few source
manifests retain historical hashes for provenance; `ARCHIVE_FILES.sha256` is the
authoritative integrity manifest for this public export.

The existing `reproduce.py`, post-presentation wrapper and `reproduce_refinement.py`
remain the supported CPU workflows. No new training or simulation was performed
to create this export. GPU installation/retraining is not claimed to have been
rerun by the public-export process.

The base repository commit recorded in the study is historical provenance; the
initial public Git commit will have a different ID. Scientific conclusions and
the original primary comparison remain unchanged.

Two reference-only snapshots (Panda URDF and W&B HTML) are linked with original hashes rather than redistributed. No numerical analysis input or executable study script was removed.
