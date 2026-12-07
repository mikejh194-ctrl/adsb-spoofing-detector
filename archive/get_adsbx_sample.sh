#!/usr/bin/env bash
# get_adsbx_sample.sh - download part of one ADS-B Exchange free sample day (readsb-hist).
# Archived: not used for the final results.
#
# Free samples exist for the 1st of each month only. Files are global 5-second snapshots
# named HHMMSSZ.json.gz (UTC). Re-running skips files already downloaded.
#
# Usage:  bash get_adsbx_sample.sh <YYYY/MM/DD> <first UTC hour> <last UTC hour> [dest root]
#   e.g.  bash get_adsbx_sample.sh 2026/11/01 14 17          # 14:00:00Z - 17:59:55Z, 2,880 files
#
# Output: <dest root>/readsb-hist/YYYY/MM/DD/  (default dest root: data/raw/adsbx)

set -uo pipefail
DAY=${1:?usage: bash get_adsbx_sample.sh YYYY/MM/DD FIRST_HOUR LAST_HOUR [dest]}
H0=${2:?first UTC hour}; H1=${3:?last UTC hour}
DEST="${4:-data/raw/adsbx}/readsb-hist/$DAY"
BASE="https://samples.adsbexchange.com/readsb-hist/$DAY"
mkdir -p "$DEST"

total=$(( (10#$H1 - 10#$H0 + 1) * 720 )); n=0; got=0; miss=0
for h in $(seq -w "$H0" "$H1"); do
  for m in $(seq -w 0 59); do
    for s in $(seq -w 0 5 55); do
      f="${h}${m}${s}Z.json.gz"; n=$((n + 1))
      if [[ -s "$DEST/$f" ]]; then got=$((got + 1)); continue; fi
      if curl -sf --retry 3 --retry-delay 2 -o "$DEST/.$f.part" "$BASE/$f"; then
        mv "$DEST/.$f.part" "$DEST/$f"; got=$((got + 1))
      else
        rm -f "$DEST/.$f.part"; miss=$((miss + 1))
      fi
    done
    printf '\r  %s:%s  %d/%d files  (%d missing)  %s' "$h" "$m" "$n" "$total" "$miss" "$(du -sh "$DEST" | cut -f1)"
  done
done
echo; echo "Done: $got files in $DEST, $miss not available."
