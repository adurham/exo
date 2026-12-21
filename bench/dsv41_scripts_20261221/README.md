# dsv41 workstation scripts — probe / experiment snapshot (2026-12-21)

One-off snapshot of the research and probe scripts that sat beside the live `dsv-mode` ops layer on
`amd-workstation` in `~/.hermes/scripts/dsv41/` (281 files, ~2.0 MB). Kept here because they belong
to the DSv4.1 engine work on this branch; the live ops layer they shared a directory with is
canonical in `adurham/homelab` `ansible/files/workstation/dsv41/` (dsv_mode.sh, dsv_mode_idle.sh,
extend_deadman.sh, aux_pin.py, m0/r1_env.sh r1_quiesce.sh r1_launch.sh r1_restore.sh r1_rigwatch.sh
r1_ping.py r1_replay.py stream_probe.py stream_compare.py piecrust_edit.npz remote/*,
depth/dsv_deadline.py, ops/*, bin/s1, systemd/dsv-mode-keep.*).

What is here (relative to the old `~/.hermes/scripts/dsv41/`):

- `depth/` — the 500K-depth tooling: lane probes, microbenchmarks, gate sims, jaccl benches,
  soak/decision scripts, `engram_gather.c`, `vmtrace.pl`.
- `m0/` — the M0/tap window tooling and the other r1 copies that are not part of the live ops
  closure (`m0_window.py`, `m0_schedule.sh`, `stream_window.py`, `r1_fetch.sh`, ...).
- `r1/` — the older R1 window copy (predates the live `m0/` closure; kept for the record).
- `lab/`, `ple/` — the subset lab and PLE offload experiments.
- top level — the archive/transfer/hf helpers, m0 tables and tap analysis, mutation and verification
  scripts, and `dsv_mode.sh.bak-20261220` (the pre-`keep` copy of the ops script).

Not included: `r1_replay.py` at the top level was a symlink to `m0/r1_replay.py` (ops copy, now in
homelab). The `__pycache__` / `.ruff_cache` dirs were dropped.

Paths inside these scripts assume the old workstation layout (`~/.hermes/scripts/dsv41/...`,
`$HOME/.hermes/bin/s1`). `depth/jaccl_bench_run.sh` was made script-relative (`D=$(dirname $0)`) so
it runs from this checkout; the rest are a record, not a turnkey install.
