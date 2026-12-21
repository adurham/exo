#!/usr/bin/env python3
"""soak_overnight.py -- WRAPPER (installed 2026-12-19 for chainF): the behavioural uncensor check, then the real soak driver.

chainF's own refusal stage crashed (m0_refusal.py could not find r1_replay.py; the symlink dsv41/r1_replay.py -> m0/r1_replay.py fixes that) and the 350K battery had already started on the plain lane. The check toggles
the hook flag file, so it cannot share the lane with the battery; the first moment after the battery and before the soak's own relaunch is right here. Run it on the lane that is up, then exec the real soak driver
(soak_overnight_real.py = the unchanged original) with the same arguments.

  SOAK_SKIP_REFUSAL=1     go straight to the real driver
  SOAK_WRAPPER_PRINT=1    print what would run and exit (a dry run that touches nothing)
  --help / -h / --selftest / --launchtest never run the check
Output: ~/.hermes/cache/scratch/refusal_F.out and ~/.hermes/cache/scratch/refusal_F/v2/{summary.json,refusal_v2.jsonl}.
"""
import os
import subprocess
import sys
import time

D = os.path.dirname(os.path.abspath(__file__))
S = os.path.expanduser("~/.hermes/cache/scratch")
API = "http://192.168.86.77:52415"
MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
S1 = os.path.expanduser("~/.hermes/bin/s1")
S2 = "ssh -o BatchMode=yes macstudio-m4-2"


def refusal_cmd() -> list[str]:
    return [sys.executable, os.path.expanduser("~/.hermes/scripts/dsv41/m0_refusal.py"), "--api", API, "--model", MODEL, "--ssh1", S1, "--ssh2", S2, "--out", os.path.join(S, "refusal_F")]


def main() -> None:
    real = os.path.join(D, "soak_overnight_real.py")
    skip = os.environ.get("SOAK_SKIP_REFUSAL") == "1" or any(a in sys.argv[1:] for a in ("--help", "-h", "--selftest", "--launchtest"))
    if os.environ.get("SOAK_WRAPPER_PRINT") == "1":
        print("refusal check: %s" % ("SKIPPED" if skip else " ".join(refusal_cmd())))
        print("then exec: %s %s %s" % (sys.executable, real, " ".join(sys.argv[1:])))
        return
    if not skip:
        print("[soak wrapper] behavioural uncensor check on the lane that is up: %s" % time.strftime("%T"), flush=True)
        rc = None
        try:
            with open(os.path.join(S, "refusal_F.out"), "w") as f:
                rc = subprocess.run(refusal_cmd(), stdout=f, stderr=subprocess.STDOUT, timeout=3300).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        except Exception as e:  # noqa: BLE001 - the soak must still run
            print("[soak wrapper] refusal check could not run: %r" % (e,), flush=True)
        print("[soak wrapper] refusal check rc=%s at %s (0 = valid, 3 = hook state not as expected, 124 = timed out)" % (rc, time.strftime("%T")), flush=True)
        for argv in ([S1], S2.split()):       # the check leaves the hook flag OFF; the soak's own launch re-proves it, but never leave the lane un-hooked a moment longer than needed
            try:
                subprocess.run(argv + ["touch ~/exo-r1-traces/HOOK"], capture_output=True, timeout=60)
            except Exception as e:  # noqa: BLE001
                print("[soak wrapper] could not touch HOOK via %s: %r" % (argv[-1], e), flush=True)
    os.execv(sys.executable, [sys.executable, real] + sys.argv[1:])


if __name__ == "__main__":
    main()
