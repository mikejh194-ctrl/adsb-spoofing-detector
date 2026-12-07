#!/usr/bin/env bash
# opensky_feed_setup.sh - add the OpenSky Network feeder to the project Raspberry Pi.
#
# CPSC 303 ADS-B spoofing project. Run ON THE PI, after pi_setup.sh, with readsb running:
#
#     sudo bash opensky_feed_setup.sh
#
# What it does:
#   * checks readsb is serving Beast data on port 30005 (the feeder reads from there)
#   * adds OpenSky's apt repository and installs opensky-feeder (it updates itself
#     with normal `apt upgrade` from then on)
#   * the installer asks a few questions - the answers are printed below before it starts
#   * starts the feeder and tails its log to confirm it connects and receives a serial number
#
# The feeder only reads data readsb already decoded and uploads it over the internet
# (collector.opensky-network.org, TCP port 10004). Nothing is transmitted on any radio
# frequency. The adsb-logger service is unaffected.

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2; exit 1
fi
USER_NAME=${SUDO_USER:-pi}
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
RECEIVER_JSON="$HOME_DIR/adsb/receiver.json"

echo "==> Checking readsb"
if ! systemctl is-active --quiet readsb; then
  echo "readsb is not running. Run pi_setup.sh first (or: sudo systemctl start readsb)." >&2; exit 1
fi
if ! ss -ltn | grep -q ':30005 '; then
  echo "readsb is running but nothing listens on port 30005 (Beast output)." >&2
  echo "Check /etc/default/readsb has --net and --net-bo-port 30005, then: sudo systemctl restart readsb" >&2
  exit 1
fi
echo "    readsb OK, Beast output on 30005"

LAT="?"; LON="?"
if [[ -f "$RECEIVER_JSON" ]]; then
  read -r LAT LON < <(python3 -c "import json;d=json.load(open('$RECEIVER_JSON'));print(d['lat'],d['lon'])")
fi

cat <<EOF

==> The installer will ask these questions. Answers:
      Latitude ........ $LAT
      Longitude ....... $LON
      Altitude ........ antenna height in METRES above mean sea level
                        (ground elevation + how high the antenna is; Daytona Beach
                        ground is only a few metres, so a window antenna is roughly 5-20)
      Username ........ your OpenSky username (exactly as on the website)
      Serial number ... leave EMPTY - the feeder requests a new one on first connect
      Input host ...... 127.0.0.1   (readsb runs on this Pi)
      Input port ...... 30005
    If you mistype one later:  sudo dpkg-reconfigure opensky-feeder

EOF
read -r -p "Press Enter to continue..." _

echo "==> Adding OpenSky apt repository"
apt-get update
apt-get install -y ca-certificates wget gnupg
TMP_KEY=$(mktemp)
wget -qO "$TMP_KEY" https://opensky-network.org/files/firmware/opensky.gpg.pub
if grep -q "BEGIN PGP" "$TMP_KEY"; then
  gpg --dearmor < "$TMP_KEY" > /etc/apt/trusted.gpg.d/opensky.gpg
else
  install -m 644 "$TMP_KEY" /etc/apt/trusted.gpg.d/opensky.gpg
fi
rm -f "$TMP_KEY"
chmod 644 /etc/apt/trusted.gpg.d/opensky.gpg
echo "deb https://opensky-network.org/repos/debian opensky custom" > /etc/apt/sources.list.d/opensky.list
apt-get update

echo "==> Installing opensky-feeder (answer the questions)"
apt-get install -y opensky-feeder

SVC=$(systemctl list-unit-files --type=service --no-legend | awk 'tolower($1) ~ /opensky/ {print $1; exit}')
if [[ -z "$SVC" ]]; then
  echo "Installed, but no opensky systemd service found. Check: dpkg -L opensky-feeder | grep service" >&2; exit 1
fi
systemctl enable "$SVC" >/dev/null 2>&1 || true
systemctl restart "$SVC"
echo "$SVC" > "$HOME_DIR/adsb/opensky_service"
chown "$USER_NAME:$USER_NAME" "$HOME_DIR/adsb/opensky_service"
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -f "$HERE/pi_status.sh" ]]; then
  install -D -m 755 -o "$USER_NAME" -g "$USER_NAME" "$HERE/pi_status.sh" "$HOME_DIR/adsb/bin/pi_status.sh"
fi

echo "==> Waiting 30 s for the feeder to connect..."
sleep 30
journalctl -u "$SVC" -n 40 --no-pager || true

cat <<EOF

Look in the log above for:
  [INPUT] connected to '127.0.0.1'                     <- reading from readsb
  [NET]   connected to 'collector.opensky-network.org' <- reaching OpenSky
  [SERIAL] Got a new serial number: <number>           <- WRITE THIS DOWN
If [NET] keeps failing, the network blocks outbound TCP port 10004 (common on
campus Wi-Fi) - use a home network or ask IT to allow it.

Follow the log any time:   journalctl -u $SVC -f
Health check:              bash ~/adsb/bin/pi_status.sh
EOF
