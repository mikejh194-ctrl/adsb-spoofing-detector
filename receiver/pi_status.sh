#!/usr/bin/env bash
# pi_status.sh - one-screen health check for the CPSC 303 receiver Pi.
#
#     bash ~/adsb/bin/pi_status.sh        (no sudo needed)
#
# Checks: readsb / adsb-logger / OpenSky feeder running, aircraft being received,
# snapshots being saved, disk space, clock sync, and power (under-voltage).

ADSB_DIR="$HOME/adsb"
DATA="$ADSB_DIR/raw/readsb-hist"
OK="\e[32mOK\e[0m"; BAD="\e[31m!!\e[0m"; WARN="\e[33m??\e[0m"
line() { printf "  %b  %s\n" "$1" "$2"; }

echo "Receiver Pi status - $(date -u '+%Y-%m-%d %H:%M:%SZ')"

OSKY=$(cat "$ADSB_DIR/opensky_service" 2>/dev/null || systemctl list-unit-files --type=service --no-legend | awk 'tolower($1) ~ /opensky/ {print $1; exit}')
for svc in readsb adsb-logger ${OSKY:-}; do
  if systemctl is-active --quiet "$svc"; then line "$OK" "$svc running"; else line "$BAD" "$svc NOT running  (sudo systemctl restart $svc; journalctl -u $svc -n 50)"; fi
done
[[ -z "${OSKY:-}" ]] && line "$WARN" "OpenSky feeder not installed (run opensky_feed_setup.sh)"

# Aircraft right now
if [[ -r /run/readsb/aircraft.json ]]; then
  read -r NOW_AC POS_AC < <(python3 -c "
import json; d=json.load(open('/run/readsb/aircraft.json')); a=d.get('aircraft',[])
print(len(a), sum(1 for x in a if 'lat' in x))" 2>/dev/null)
  NOW_AC=${NOW_AC:-0}; POS_AC=${POS_AC:-0}
  if (( POS_AC > 0 )); then line "$OK" "receiving: $NOW_AC aircraft, $POS_AC with positions"
  else line "$WARN" "receiving: $NOW_AC aircraft, none with positions (quiet hour, or antenna/dongle problem)"; fi
else
  line "$BAD" "no /run/readsb/aircraft.json - readsb not decoding"
fi

# Snapshots
TODAY="$DATA/$(date -u +%Y/%m/%d)"
NEWEST=$(ls -1t "$TODAY" 2>/dev/null | grep -m1 '\.json\.gz$')
if [[ -n "$NEWEST" ]]; then
  AGE=$(( $(date +%s) - $(stat -c %Y "$TODAY/$NEWEST") ))
  N=$(ls -1 "$TODAY" | grep -c '\.json\.gz$')
  SIZE=$(du -sh "$TODAY" | cut -f1)
  if (( AGE < 60 )); then line "$OK" "logger: $N snapshots today ($SIZE), newest ${AGE}s ago"
  else line "$BAD" "logger: newest snapshot is ${AGE}s old"; fi
else
  line "$BAD" "logger: no snapshots in $TODAY yet"
fi
TOTAL=$(du -sh "$DATA" 2>/dev/null | cut -f1); DAYS=$(find "$DATA" -mindepth 3 -maxdepth 3 -type d 2>/dev/null | wc -l)
line "  " "all captures: $TOTAL over $DAYS day(s)"

# Feeder connection
if [[ -n "${OSKY:-}" ]]; then
  if ss -tn state established '( dport = :10004 )' 2>/dev/null | grep -q 10004; then line "$OK" "OpenSky: connected to collector"
  else line "$BAD" "OpenSky: no connection to collector (port 10004) - journalctl -u $OSKY -n 50"; fi
  SERIAL=$(journalctl -u "$OSKY" --no-pager 2>/dev/null | grep -oiE 'serial number:? *-?[0-9]+' | tail -1 | grep -oE -- '-?[0-9]+$')
  [[ -n "$SERIAL" ]] && line "  " "OpenSky serial: $SERIAL"
fi

# Disk
FREE_GB=$(df -BG --output=avail "$ADSB_DIR" 2>/dev/null || df -BG --output=avail "$HOME")
FREE_GB=$(echo "$FREE_GB" | tail -1 | tr -dc 0-9); FREE_GB=${FREE_GB:-0}
if (( FREE_GB > 5 )); then line "$OK" "disk: ${FREE_GB} GB free"
elif (( FREE_GB > 2 )); then line "$WARN" "disk: ${FREE_GB} GB free - copy data off soon"
else line "$BAD" "disk: ${FREE_GB} GB free - logger pauses below 2 GB, copy data off now"; fi

# Clock (timestamps in the data come from this)
if [[ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" == "yes" ]]; then line "$OK" "clock synced (NTP)"
else line "$WARN" "clock not NTP-synced - timestamps may drift"; fi

# Power
if command -v vcgencmd >/dev/null; then
  T=$(vcgencmd get_throttled | cut -d= -f2)
  if [[ "$T" == "0x0" ]]; then line "$OK" "power OK (no under-voltage)"
  else line "$WARN" "power: get_throttled=$T - under-voltage/throttling seen, use the official power supply"; fi
  line "  " "CPU temp: $(vcgencmd measure_temp | cut -d= -f2)"
fi
line "  " "up $(uptime -p | sed 's/^up //')"
