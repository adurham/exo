# residency_counter

Counts every call a process makes into Apple's private `IOGPUMetalResidencySet` (`addAllocation:`, `removeAllocation:`, `commit`, `requestResidency`, `endResidency`, `addAllocations:count:`,
`removeAllocations:count:`, `removeAllAllocations`), split into calls made by the API's caller and calls Apple's own code makes from inside another counted method. Diagnostic only: it swizzles the
methods, forwards each call unchanged, and appends the totals to `/tmp/residency_counter_<pid>.log` (a line whenever a counter changed, checked every 5 s, and at least every 60 s).

Why it exists: `EXO_DSV41_RESIDENCY_PIN=1` freezes one residency set holding the weights so that nothing is added after the freeze, on the claim that this keeps the process out of the
`removeAllocation:` abort (docs/iogpu-residency-set-abort.md). `freeze_probe.py` showed at small scale that the claim does not hold by itself (a tracked buffer freed after the freeze reopens headroom
and later allocations are inserted again): unfrozen churn 274 adds / 16 removes / 290 commits, frozen 9-23 adds / 2 removes / 11-25 commits. This library measures it on the real lane.

    build (on a Studio):  bash build.sh /tmp/rc/out           # residency_counter.dylib + test_residency_counter
    self test:            DYLD_INSERT_LIBRARIES=/tmp/rc/out/residency_counter.dylib /tmp/rc/out/test_residency_counter     # expects add=8 rm=4 commit=2 req=1 end=1
    small-scale probe:    MLX_RESIDENCY_SETS=1 MLX_RESIDENCY_SET_MAX_PCT=100 DYLD_INSERT_LIBRARIES=... python freeze_probe.py nofreeze|freeze|freeze_clear
    in the lane:          EXO_RESIDENCY_COUNTER=$HOME/exo-r1-traces/bin/residency_counter.dylib (start_cluster.sh sets DYLD_INSERT_LIBRARIES for the exo processes)

macOS strips `DYLD_*` for hardened binaries; the exo runner's python is ad-hoc signed and keeps it. Never run `caffeinate -s python` (hardened) around it.
