# Working in BEAT

This repository maintains three October 2026 experiment groups. Start with the
root README and the guide under `experiments/craftax_full`,
`experiments/minecraft`, or `experiments/robotics` before editing a domain.

- Keep archived results and literal source snapshots unchanged when improving
  current implementations. Record a new run separately; never silently relabel
  an old score as the output of changed code.
- Full Craftax's primary result is the retained <=800M comparison, including
  the corrected SCALAR Diamond runs. Earlier pilots and 1B continuations are
  historical, separate experiments.
- The Minecraft October main-table runtime is under
  `experiments/minecraft/runtime`. `beat/minecraft` is a distinct compact
  release implementation. Do not substitute one for the other without checking
  the experiment's configuration and task interface.
- Check live queue status before touching run directories. Keep running jobs,
  their imported code, source paths, and output paths stable during unrelated
  repository maintenance. Never clean up unrelated processes.
- Store full runs/checkpoints under ignored `runs/`. Commit small measured
  inputs, settings, report outputs and their original locations. Do not commit
  model weights, simulator assets, environments, credentials, session databases,
  or large execution logs.
- Rebuild reports using the documented existing scripts. Preserve per-seed
  counts, missing-data distinctions, and development/test separation. A live
  status snapshot is not a completed result. Do not fabricate missing rows.
- Prefer repository-relative paths and explicit environment variables for
  external assets. Historical frozen snapshots may retain their original paths;
  explain them rather than rewriting the source behind an old result.
- Use the smallest check that directly verifies a change. Documentation,
  migration and plotting edits do not require retraining or new planner calls.
