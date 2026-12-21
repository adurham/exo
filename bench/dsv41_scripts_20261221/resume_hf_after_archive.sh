#!/usr/bin/env bash
# The two HF pulls (dsv41-pull-m0, dsv41-pull-m0b) are SIGSTOPped while the old-lane archive writes to the vault (one 5400-rpm disk, ~40 MB/s sustained:
# every concurrent writer slows the archive that gates the Studio-side deletion). Resume them when the archive unit ends, verified or not.
while systemctl --user is-active --quiet dsv41-archive-chunk.service; do sleep 20; done
systemctl --user kill --signal=SIGCONT dsv41-pull-m0.service dsv41-pull-m0b.service 2>/dev/null
echo "$(date -Is) archive unit ended: HF pulls resumed"
