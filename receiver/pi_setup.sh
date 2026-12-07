#!/usr/bin/env bash
# pi_setup.sh - set up the Raspberry Pi as a receive-only ADS-B receiver + data logger.
#
# CPSC 303 ADS-B spoofing project. Run ON THE PI, from the folder holding this script
# and adsb_logger.py, with the FlightAware Pro Stick Plus plugged in:
#
#     sudo bash pi_setup.sh <ANTENNA_LAT> <ANTENNA_LON>
#     e.g.  sudo bash pi_setup.sh 29.2 -81.1
#
# Installs:
#   readsb   decoder (wiedehopf build) - turns the dongle's samples into aircraft.json
#   tar1090  live web map at http://<pi>/tar1090 - quick check that reception works
#   adsb-logger systemd service - saves a snapshot every 5 s to ~/adsb/raw/readsb-hist
#
# Nothing here transmits. readsb only receives on 1090 MHz.

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0 <LAT> <LON>" >&2; exit 1
fi
if [[ $# -ne 2 ]]; then
  echo "Usage: sudo bash $0 <ANTENNA_LAT> <ANTENNA_LON>   (decimal degrees, west is negative)" >&2; exit 1
fi
LAT=$1; LON=$2
HERE=$(cd "$(dirname "$0")" && pwd)
USER_NAME=${SUDO_USER:-pi}
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
ADSB_DIR="$HOME_DIR/adsb"

[[ -f "$HERE/adsb_logger.py" ]] || { echo "adsb_logger.py must be next to this script" >&2; exit 1; }

echo "==> Packages"
apt-get update
apt-get install -y python3 wget rsync

echo "==> readsb decoder"
bash -c "$(wget -O - https://github.com/wiedehopf/adsb-scripts/raw/master/readsb-install.sh)"
readsb-set-location "$LAT" "$LON"

echo "==> tar1090 web map"
bash -c "$(wget -nv -O - https://github.com/wiedehopf/tar1090/raw/master/install.sh)"

echo "==> Logger"
install -d -o "$USER_NAME" -g "$USER_NAME" "$ADSB_DIR" "$ADSB_DIR/bin" "$ADSB_DIR/raw/readsb-hist"
install -m 755 -o "$USER_NAME" -g "$USER_NAME" "$HERE/adsb_logger.py" "$ADSB_DIR/bin/adsb_logger.py"

# Receiver position, needed later for the signal-strength-vs-distance feature.
cat > "$ADSB_DIR/receiver.json" <<EOF
{"lat": $LAT, "lon": $LON, "hostname": "$(hostname)", "setup_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "receiver": "FlightAware Pro Stick Plus", "decoder": "readsb"}
EOF
chown "$USER_NAME:$USER_NAME" "$ADSB_DIR/receiver.json"

cat > /etc/systemd/system/adsb-logger.service <<EOF
[Unit]
Description=CPSC 303 ADS-B snapshot logger
After=readsb.service
Wants=readsb.service

[Service]
User=$USER_NAME
ExecStart=/usr/bin/python3 $ADSB_DIR/bin/adsb_logger.py --src /run/readsb/aircraft.json --out $ADSB_DIR/raw/readsb-hist --interval 5
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now adsb-logger

echo
echo "Done."
echo "  Live map:      http://$(hostname).local/tar1090"
echo "  Logger status: journalctl -u adsb-logger -f"
echo "  Data:          $ADSB_DIR/raw/readsb-hist/YYYY/MM/DD/"
echo "If the map shows no aircraft after a few minutes, reboot once (sudo reboot):"
echo "the install blacklists the default TV-tuner driver, which needs a reboot to release the dongle."
