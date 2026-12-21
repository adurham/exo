#!/bin/bash
# install_soak_wrapper.sh -- put soak_overnight_wrapper.py in front of the real soak driver (idempotent; the original is kept as soak_overnight_real.py and soak_overnight.py.orig-20261219).
D=$HOME/.hermes/scripts/dsv41
cd "$D/depth" || exit 1
[ -L "$D/r1_replay.py" ] || [ -e "$D/r1_replay.py" ] || ln -s m0/r1_replay.py "$D/r1_replay.py"
ls -la "$D/r1_replay.py" | awk '{print "   replay:", $9, $10, $11}'
if [ -e soak_overnight_real.py ]; then echo "   wrapper already installed"; exit 0; fi
grep -q "WRAPPER (installed" soak_overnight.py && { echo "   soak_overnight.py is already the wrapper but soak_overnight_real.py is missing: refusing"; exit 2; }
cp -p soak_overnight.py soak_overnight.py.orig-20261219 || exit 3
cp -p soak_overnight.py soak_overnight_real.py || exit 3
cp soak_overnight_wrapper.py soak_overnight.py || exit 3
chmod 755 soak_overnight.py soak_overnight_real.py
echo "   installed: soak_overnight.py = wrapper, soak_overnight_real.py = the original"
