#!/usr/bin/env python3
"""verify_defaults.py START_CLUSTER_SH --affine 0|1 --agree coord|main -- prove the FINAL DEFAULTS block of start_cluster.sh does what it says, without launching anything.

  1. `bash -n` on the whole file;
  2. the block evaluated in an EMPTY environment gives exactly the expected value for every defaulted variable; with a variable exported EMPTY it stays empty (the documented way to switch one off);
  3. every defaulted variable reaches the runners: an EXO_ENV forwarding line (or the R1 loop's name list for the hook kernel, or the --force-master condition for the master node);
  4. no other line assigns one of them unconditionally (a later `VAR=...` would silently beat the default);
  5. EXO_PREFILL_STEP_SIZE defaults to 4096.
Exit 0 = all good; every failed check is printed.
"""
import argparse
import re
import subprocess
import sys

VARS = ["EXO_WORKER_PLAN_EVENT_WAKE", "EXO_FORCE_MASTER_NODE", "EXO_API_SLIM_INPUT", "DSV41_SPARSE_PREFILL_MIN_ROWS", "DSV41_ENGRAM_WKV_TP", "EXO_UNCENSOR_HOOK_KERNEL",
        "EXO_DSV41_CONF_GATE", "EXO_DSV41_CONF_GATE_RULE", "EXO_DSV41_CONF_GATE_MIN_G", "EXO_DSV41_GATE_AGREE", "DSV41_AFFINE_FUSE", "DSV41_RMS_SPLIT", "DSV41_GATE_COMPILE"]


def run_block(block_file: str, env_extra: list[str]) -> dict[str, str]:
    prog = 'source "$1"; for v in %s; do printf "%%s=%%s\\n" "$v" "${!v-<unset>}"; done' % " ".join(VARS)
    out = subprocess.run(["env", "-i", "PATH=/usr/bin:/bin"] + env_extra + ["bash", "-c", prog, "_", block_file], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise SystemExit("verify_defaults: evaluating the block failed: %s" % out.stderr[:300])
    return dict(ln.split("=", 1) for ln in out.stdout.splitlines() if "=" in ln)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--affine", required=True)
    ap.add_argument("--agree", required=True)
    a = ap.parse_args()
    text = open(a.path).read()
    bad: list[str] = []

    r = subprocess.run(["bash", "-n", a.path], capture_output=True, text=True)
    if r.returncode != 0:
        bad.append("bash -n failed: %s" % r.stderr[:300])

    m = re.search(r"# ===== BEGIN FINAL DEFAULTS.*?# ===== END FINAL DEFAULTS =====\n", text, flags=re.S)
    if not m:
        print("verify_defaults: FAIL: no FINAL DEFAULTS block")
        return 1
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(m.group(0))
        block_file = f.name

    want = {"EXO_WORKER_PLAN_EVENT_WAKE": "1", "EXO_FORCE_MASTER_NODE": "macstudio-m4-1", "EXO_API_SLIM_INPUT": "1", "DSV41_SPARSE_PREFILL_MIN_ROWS": "256", "DSV41_ENGRAM_WKV_TP": "1",
            "EXO_UNCENSOR_HOOK_KERNEL": "1", "EXO_DSV41_CONF_GATE": "0.4", "EXO_DSV41_CONF_GATE_RULE": "product", "EXO_DSV41_CONF_GATE_MIN_G": "1", "EXO_DSV41_GATE_AGREE": a.agree,
            "DSV41_AFFINE_FUSE": a.affine, "DSV41_RMS_SPLIT": "1", "DSV41_GATE_COMPILE": "1"}
    got = run_block(block_file, [])
    for k, v in want.items():
        if got.get(k) != v:
            bad.append("default of %s is %r, expected %r" % (k, got.get(k), v))
    off = run_block(block_file, ["EXO_DSV41_CONF_GATE=", "EXO_API_SLIM_INPUT=0"])
    if off.get("EXO_DSV41_CONF_GATE") != "" or off.get("EXO_API_SLIM_INPUT") != "0":
        bad.append("an exported empty / 0 value does not survive the defaults: %r" % {k: off.get(k) for k in ("EXO_DSV41_CONF_GATE", "EXO_API_SLIM_INPUT")})

    for v in VARS:
        if v == "EXO_UNCENSOR_HOOK_KERNEL":
            ok = re.search(r"for _r1v in [^\n]*\bEXO_UNCENSOR_HOOK_KERNEL\b", text) is not None
        elif v == "EXO_FORCE_MASTER_NODE":
            ok = re.search(r'\[ "\$NODE" == "\$EXO_FORCE_MASTER_NODE" \]', text) is not None
        else:
            ok = re.search(r'EXO_ENV="\$EXO_ENV %s=\$%s"' % (v, v), text) is not None
        if not ok:
            bad.append("%s has no forwarding to the runners" % v)
        # an unconditional later assignment (outside the block) would beat the default
        outside = text.replace(m.group(0), "")
        if re.search(r"^\s*(export\s+)?%s=" % v, outside, flags=re.M):
            bad.append("%s is also assigned unconditionally elsewhere in the file" % v)

    if ': "${EXO_PREFILL_STEP_SIZE:=4096}"' not in text:
        bad.append("EXO_PREFILL_STEP_SIZE does not default to 4096")
    if bad:
        print("verify_defaults: FAIL")
        for b in bad:
            print("  -", b)
        return 1
    print("verify_defaults: OK (%d variables, affine=%s agree=%s, step 4096, bash -n clean)" % (len(VARS), a.affine, a.agree))
    return 0


if __name__ == "__main__":
    sys.exit(main())
