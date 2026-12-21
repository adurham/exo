#!/bin/bash
# lane_prefill_lines.sh [N] -- PREFILLMEM lines (rows > 1500) of the last N archived exo logs on Studio 1, newest last, with the launch env flags seen in each log
N=${1:-4}
~/.hermes/bin/s1 "~/repos/exo/.venv/bin/python - $N <<'PY'
import zstandard, glob, os, re, sys
n = int(sys.argv[1])
fs = sorted(glob.glob(os.path.expanduser('~/.exo/exo_log/exo.*.log.zst')))[-n:]
for f in fs:
    data = zstandard.ZstdDecompressor().stream_reader(open(f, 'rb')).read().decode('utf-8', 'replace')
    data = re.sub(r'\x1b\[[0-9;]*m', '', data)
    pm = [p for p in re.findall(r'PREFILLMEM\] chunk=1 rows=(\d+)/\d+ off=\d+ step=\d+ t=([\d.]+)s gpu=([\d.]+)s', data) if int(p[0]) > 1500]
    print(os.path.basename(f)[4:23], ' | '.join('rows %s t=%s gpu=%s' % p for p in pm))
PY"
