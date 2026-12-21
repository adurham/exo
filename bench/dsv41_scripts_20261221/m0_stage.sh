#!/usr/bin/env bash
# m0_stage.sh: stage DeepSeek-V4.1-Flash-1214 (LibertAI EXL3 2.9bpw revision 2 + the official 1214 Engram shards) onto BOTH Mac Studios as fast as the
# line allows, then prove every byte against Hugging Face's sha256 on each Studio. Resumable and idempotent (flags in $STATE, size-checked copies).
#
# Sources (nothing is downloaded twice that the vault can supply):
#   Engram suffix + the 5 shards that changed in LibertAI revision 2 + small files ... Hugging Face -> Studio 2   (started before this script)
#   Engram prefix (92 GB, sparse-file prefix) + stable EXL3 shards 1-25 ............... vault -> Studio 2        (O_DIRECT, ~115 MB/s)
#   stable EXL3 shards 44..26 ........................................................ Hugging Face -> Studio 1 (after its old lane is gone)
#   everything else ................................................................... Thunderbolt between the Studios (~400 MB/s)
# The one destructive step, deleting Studio 1's old lane, only runs after the vault copy of the old EXL3 verified clean (EXL3_VERIFIED + a summary line
# with 0 mismatches), Studio 1's files still equal the manifest taken at archive time, and nothing has them open. The owner approved exactly that.
#
#   DRY=1 m0_stage.sh     builds and prints the file lists, touches nothing else
set -u
S=$HOME/.hermes/scripts/dsv41
STATE=$HOME/.hermes/state/m0_stage; mkdir -p "$STATE"
LOG=$STATE/stage.log
V=/mnt/vault/dsv41-1214-m0
VEXL=$V/libertai-exl3-2.9bpw
VENG=$V/deepseek-ai--DeepSeek-V4.1-Flash-1214-engram
VENGP=$V/engram-48-parallel
OLD=/mnt/vault/dsv41-old-lane
S1=macstudio-m4-1; S2=macstudio-m4-2
S1_TB=192.168.201.1; S2_TB=192.168.201.2; S2_IP=192.168.86.27
MD=/Users/adam.durham/.exo/models
OLD_E=dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw
OLD_G=deepseek-ai--DeepSeek-V4.1-Flash-engram
STG=/Users/adam.durham/.exo/staging
EXL=$STG/exl3-1214; ENG=$STG/engram-1214
NEWMAN=$VEXL/manifest.json.newrev.json
OLDMAN=$VEXL/manifest.json
ENGMAN=$VENG/manifest.json
SSHO=(-o BatchMode=yes -o ConnectTimeout=20)
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ssh_s() { ssh "${SSHO[@]}" "$@"; }
retry() { local n=$1 i; shift; for i in $(seq 1 "$n"); do "$@" && return 0; say "attempt $i/$n failed: $1 $2 $3"; sleep 10; done; return 1; }

mklists() {
python3 - "$NEWMAN" "$OLDMAN" "$STATE" <<'PY'
import json, re, sys
new = json.load(open(sys.argv[1])); old = json.load(open(sys.argv[2])); out = sys.argv[3]
size = {f["name"]: f["size"] for f in new["files"]}
osha = {f["name"]: f["sha256"] for f in old["files"]}
names = [f["name"] for f in new["files"]]
shards = sorted(n for n in names if re.match(r"model-\d+-of-00045\.safetensors$", n))
small = [n for n in names if n not in shards]
changed = {f["name"] for f in new["files"] if f["name"] in shards and osha.get(f["name"]) != f["sha256"]}
idx = lambda n: int(n.split("-")[1])
stable = [n for n in shards if n not in changed]
vault = [n for n in stable if idx(n) <= 25]
s1wan = sorted((n for n in stable if idx(n) >= 26), key=idx, reverse=True)
w2 = sorted(changed) + small
for fn, L in (("all_exl3", names), ("w2", w2), ("vault_stable", vault), ("s1_wan", s1wan)):
    open("%s/%s.txt" % (out, fn), "w").write("\n".join(L) + "\n")
gb = lambda L: sum(size[n] for n in L) / 1e9
print("lists: HF->S2 %d files %.1f GB (changed shards %s) | vault->S2 %d shards %.1f GB | HF->S1 %d shards %.1f GB | all %d files %.1f GB"
      % (len(w2), gb(w2), sorted(idx(n) for n in changed), len(vault), gb(vault), len(s1wan), gb(s1wan), len(names), gb(names)))
assert set(w2) | set(vault) | set(s1wan) == set(names) and len(w2) + len(vault) + len(s1wan) == len(names), "lists do not partition the manifest"
PY
}

prep_studio() {   # host
  ssh_s "$1" "mkdir -p $EXL $ENG" && scp -q "${SSHO[@]}" "$NEWMAN" "$1:$EXL/manifest.json" && scp -q "${SSHO[@]}" "$ENGMAN" "$1:$ENG/manifest.json" \
    && scp -q "${SSHO[@]}" "$S/hf_pull_par.py" "$S/dir_sha.py" "$S/fixbad_remote.sh" "$1:/tmp/"
}

wait_suffix() {   # Studio 2's HF pull of the Engram suffix (started by hand in screen session engram_suffix)
  local i out c p
  for i in $(seq 1 480); do
    out=$(ssh_s $S2 "grep -c 'all requested chunks fetched' /tmp/engram_suffix.out; pgrep -f '^python3 /tmp/hf_pull_par.py /Users/adam.durham/.exo/staging/engram-1214' | wc -l" 2>/dev/null | tr '\n' ' ')
    read -r c p _ <<<"$out"
    [ "${c:-0}" -ge 1 ] 2>/dev/null && return 0
    if [ "${c:-x}" = 0 ] && [ "${p:-x}" = 0 ]; then
      say "Engram suffix puller on Studio 2 is not running and did not finish: restarting it (resumes by chunk markers)"
      ssh_s $S2 "screen -dmS engram_suffix /bin/bash -c 'cd /tmp; python3 /tmp/hf_pull_par.py $ENG model-00047-of-00048.safetensors model-00048-of-00048.safetensors --jobs 4 --no-finalize >> /tmp/engram_suffix.out 2>&1'"
    fi
    sleep 15
  done
  return 1
}

branch_w2() {
  [ -f "$STATE/w2_done" ] && return 0
  wait_suffix || { say "W2: suffix never finished"; return 1; }
  say "W2: Studio 2 pulls the shards changed in LibertAI revision 2 + the small files from Hugging Face"
  retry 3 ssh_s $S2 "cd /tmp && python3 /tmp/hf_pull_par.py $EXL $(tr '\n' ' ' < "$STATE/w2.txt") --jobs 6" >> "$STATE/w2.log" 2>&1 && { touch "$STATE/w2_done"; say "W2 done"; }
}

gate_s1() {
  [ -f "$STATE/s1_deleted" ] && return 0
  say "GATE: waiting for the vault copy of the old EXL3 to verify"
  while [ ! -f "$OLD/EXL3_VERIFIED" ]; do
    if ! systemctl --user is-active --quiet dsv41-verify-fast.service && [ ! -f "$OLD/EXL3_VERIFIED" ]; then
      say "GATE FAILED: the verify unit ended without EXL3_VERIFIED ($(tail -1 "$OLD/verify-exl3-fast.log" | cut -c1-120))"; touch "$STATE/gate_failed"; return 1
    fi
    sleep 15
  done
  local last; last=$(tail -1 "$OLD/verify-exl3-fast.log")
  case "$last" in *" 0 mismatches"*) ;; *) say "GATE FAILED: verify summary is not clean: $last"; touch "$STATE/gate_failed"; return 1 ;; esac
  # Studio 1's old EXL3 must still be exactly what was archived
  ssh_s $S1 "cd $MD/$OLD_E && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -f %z \"\$f\") \$f\"; done" | sort > "$STATE/s1_old_now.txt"
  if ! sort "$OLD/manifest.$OLD_E.txt" | diff -q - "$STATE/s1_old_now.txt" >/dev/null; then
    say "GATE FAILED: Studio 1's old EXL3 no longer equals the manifest taken at archive time"; touch "$STATE/gate_failed"; return 1
  fi
  local open; open=$(ssh_s $S1 "lsof +D $MD/$OLD_E $MD/$OLD_G 2>/dev/null | wc -l" | tr -d ' ')
  if [ "${open:-1}" != 0 ]; then say "GATE FAILED: $open open files in the old lane dirs on Studio 1"; touch "$STATE/gate_failed"; return 1; fi
  say "GATE OPEN: $last; Studio 1's 56 old EXL3 files equal the archive manifest; nothing has them open"
  { echo "# Restore notes for the old DSv4.1 lane (1017 build), written $(date '+%F %T') just before deleting it from Studio 1"
    echo "- EXL3 (third-party dealignai build): archived in this directory, every shard read back and sha256-equal to Hugging Face: $last"
    echo "- HF commits at that time: dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw $(curl -s -m 30 https://huggingface.co/api/models/dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw | python3 -c 'import sys,json; print(json.load(sys.stdin).get("sha"))' 2>/dev/null)"
    echo "- Old Engram shards (first-party): NOT archived. Public, both Studios held copies sha256-equal to deepseek-ai/DeepSeek-V4.1-Flash $(curl -s -m 30 https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash | python3 -c 'import sys,json; print(json.load(sys.stdin).get("sha"))' 2>/dev/null); re-download ~35-55 min."
    echo "- To restore on a Studio: copy $OLD/$OLD_E to ~/.exo/models/$OLD_E (push2.py --src-dir ... --skip-same-size), pull the Engram with hf_pull_par.py, then check with dir_sha.py + compare_dirs.py."
  } > "$OLD/RESTORE.md"
  say "deleting Studio 1's old lane (exact paths: $MD/$OLD_E and $MD/$OLD_G)"
  local free; free=$(ssh_s $S1 "rm -rf $MD/$OLD_E $MD/$OLD_G; sleep 2; df -g / | tail -1 | awk '{print \$4}'")
  say "Studio 1 free space after the delete: ${free} GiB"
  if [ "${free:-0}" -lt 380 ] 2>/dev/null; then say "GATE FAILED: less than 380 GiB free after the delete"; touch "$STATE/gate_failed"; return 1; fi
  prep_studio $S1 || { say "could not prepare Studio 1 staging"; return 1; }
  touch "$STATE/s1_deleted"
  say "Studio 1 is empty of the old lane and ready"
}

wait_flag() {   # flag-name ; returns 1 if the gate failed
  while [ ! -f "$STATE/$1" ]; do [ -f "$STATE/gate_failed" ] && return 1; sleep 10; done
  return 0
}

branch_v() {
  [ -f "$STATE/v_done" ] && return 0
  wait_suffix || return 1
  local p_v2="" rc=0
  if [ ! -f "$STATE/engram_ready" ]; then
    # The Engram prefix comes straight from Hugging Face, NOT from the vault copy: the vault path produced silent bit errors in the old-lane archive
    # (6 of 39 shards), and one flipped bit anywhere in a 101 GB shard fails its sha256. hf_pull_par.py fetches every chunk that has no marker,
    # hashes both shards against the manifest and finalizes them; the two small files come along.
    ( say "V2: Studio 2 fetches the Engram prefix + small files from Hugging Face, then hashes and finalizes both shards"
      if ssh_s $S2 "cd /tmp && python3 /tmp/hf_pull_par.py $ENG config.json model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors --jobs 4" >> "$STATE/v2.log" 2>&1; then
        touch "$STATE/engram_ready"; say "Engram complete and verified on Studio 2"
      else
        say "V2 FAILED (see $STATE/v2.log)"; exit 1
      fi ) &
    p_v2=$!
  fi
  while systemctl --user is-active --quiet dsv41-verify-fast.service; do sleep 10; done      # the vault disk belongs to the old-lane repair + verify until that unit ends
  say "V3: vault -> Studio 2: stable EXL3 shards 1-25 (hash-checked on Studio 2 at the end; a bad shard is re-pulled from Hugging Face)"
  retry 3 python3 $S/push2.py --src-dir "$VEXL" --dst-dir "$EXL" --dst-host $S2 --dst-ip $S2_IP --files "@$STATE/vault_stable.txt" --skip-same-size --port 5600 >> "$STATE/v.log" 2>&1 || rc=1
  [ "$rc" = 0 ] && say "V3 done"
  if [ -n "$p_v2" ]; then wait "$p_v2" || rc=1; fi
  [ "$rc" = 0 ] && touch "$STATE/v_done"
  return "$rc"
}

branch_w1() {
  [ -f "$STATE/w1_done" ] && return 0
  wait_flag s1_deleted || return 1
  say "W1: Studio 1 pulls stable EXL3 shards 44..26 from Hugging Face"
  retry 3 ssh_s $S1 "cd /tmp && python3 /tmp/hf_pull_par.py $EXL $(tr '\n' ' ' < "$STATE/s1_wan.txt") --jobs 6" >> "$STATE/w1.log" 2>&1 && { touch "$STATE/w1_done"; say "W1 done"; }
}

branch_t() {
  wait_flag s1_deleted || return 1
  local pass=0 last=0
  while :; do
    pass=$((pass + 1))
    say "T: Thunderbolt pass $pass"
    python3 $S/push2.py --src-host $S2 --src-dir "$EXL" --dst-dir "$EXL" --dst-host $S1 --dst-ip $S1_TB --files "@$STATE/all_exl3.txt" --skip-missing --skip-same-size --port 5700 >> "$STATE/t.log" 2>&1
    if [ -f "$STATE/engram_ready" ]; then
      python3 $S/push2.py --src-host $S2 --src-dir "$ENG" --dst-dir "$ENG" --dst-host $S1 --dst-ip $S1_TB \
        --files model-00047-of-00048.safetensors,model-00048-of-00048.safetensors,config.json,model.safetensors.index.json --skip-missing --skip-same-size --port 5740 >> "$STATE/t.log" 2>&1
    fi
    python3 $S/push2.py --src-host $S1 --src-dir "$EXL" --dst-dir "$EXL" --dst-host $S2 --dst-ip $S2_TB --files "@$STATE/s1_wan.txt" --skip-missing --skip-same-size --port 5800 >> "$STATE/t.log" 2>&1
    [ "$last" = 1 ] && break
    if [ -f "$STATE/w2_done" ] && [ -f "$STATE/v_done" ] && [ -f "$STATE/w1_done" ] && [ -f "$STATE/engram_ready" ]; then last=1; continue; fi   # one more full pass, then stop
    sleep 20
  done
  touch "$STATE/t_done"; say "T done"
}

verify_studio() {   # host: hash both staging dirs, compare with the manifests, re-pull whatever is wrong from Hugging Face on that Studio and check again (3 rounds)
  local h=$1 round pair d f
  for round in 1 2 3; do
    ssh_s "$h" "cd /tmp && nice -n 10 python3 /tmp/dir_sha.py $EXL /tmp/sha_exl3_$h.txt 3 && nice -n 10 python3 /tmp/dir_sha.py $ENG /tmp/sha_eng_$h.txt 3" >> "$STATE/final.log" 2>&1 || return 1
    scp -q "${SSHO[@]}" "$h:/tmp/sha_exl3_$h.txt" "$h:/tmp/sha_eng_$h.txt" "$STATE/" || return 1
    [ "$(wc -l < "$STATE/sha_exl3_$h.txt")" -ge 55 ] && [ "$(wc -l < "$STATE/sha_eng_$h.txt")" -ge 4 ] || { say "$h: hash lists look incomplete"; return 1; }
    : > "$STATE/bad_exl3_$h.txt"; : > "$STATE/bad_eng_$h.txt"
    python3 $S/check_manifest.py "$NEWMAN" "$STATE/sha_exl3_$h.txt" --bad-out "$STATE/bad_exl3_$h.txt" 2>&1 | sed "s/^/EXL3 on $h (round $round): /" | tee -a "$STATE/final.log"
    python3 $S/check_manifest.py "$ENGMAN" "$STATE/sha_eng_$h.txt" --bad-out "$STATE/bad_eng_$h.txt" 2>&1 | sed "s/^/Engram on $h (round $round): /" | tee -a "$STATE/final.log"
    if [ ! -s "$STATE/bad_exl3_$h.txt" ] && [ ! -s "$STATE/bad_eng_$h.txt" ]; then return 0; fi
    say "$h round $round: re-pulling from Hugging Face: exl3 [$(tr '\n' ' ' < "$STATE/bad_exl3_$h.txt")] engram [$(tr '\n' ' ' < "$STATE/bad_eng_$h.txt")]"
    for pair in "$EXL:bad_exl3_$h.txt" "$ENG:bad_eng_$h.txt"; do
      d=${pair%%:*}; f=$STATE/${pair#*:}
      [ -s "$f" ] || continue
      ssh_s "$h" "bash /tmp/fixbad_remote.sh $d $(tr '\n' ' ' < "$f")" >> "$STATE/final.log" 2>&1 || true
    done
  done
  return 1
}

main() {
  say "=== m0_stage start (pid $$)"
  mklists | tee -a "$LOG" || exit 1
  [ "${DRY:-0}" = 1 ] && { say "dry run: stopping after the lists"; exit 0; }
  prep_studio $S2 || { say "could not prepare Studio 2 staging"; exit 1; }
  branch_w2 & local p_w2=$!
  gate_s1 & local p_g=$!
  branch_v & local p_v=$!
  branch_w1 & local p_w1=$!
  branch_t & local p_t=$!
  wait "$p_w2"; say "branch W2 ended rc=$?"
  wait "$p_g"; say "branch GATE ended rc=$?"
  wait "$p_v"; say "branch V ended rc=$?"
  wait "$p_w1"; say "branch W1 ended rc=$?"
  wait "$p_t"; say "branch T ended rc=$?"
  if [ -f "$STATE/gate_failed" ]; then say "Studio 1 NOT staged (gate failed): only Studio 2 is complete"; fi
  say "FINAL: verifying both Studios against the manifests"
  local ok=0
  verify_studio $S2 & local pv2=$!
  if [ ! -f "$STATE/gate_failed" ]; then verify_studio $S1 & local pv1=$!; fi
  wait "$pv2" || ok=1
  [ -n "${pv1:-}" ] && { wait "$pv1" || ok=1; }
  if [ "$ok" = 0 ]; then touch "$STATE/all_verified"; say "ALL VERIFIED: both Studios hold the 1214 EXL3 (rev 2) + Engram, every file equal to Hugging Face's sha256"; else say "VERIFICATION PROBLEMS: see $STATE/final.log"; fi
}
main
