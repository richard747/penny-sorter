#!/usr/bin/env bash
# Install Penny Watch on Raspberry Pi OS Bookworm (64-bit), or prepare a
# laptop venv for the mock camera. Run it from anywhere; it finds the repo.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run this as your normal user. It will call sudo for apt and systemd." >&2
  exit 1
fi

ON_PI=0
if [[ -f /proc/device-tree/model ]] && tr -d '\0' < /proc/device-tree/model | grep -qi "raspberry pi"; then
  ON_PI=1
fi

echo "Installing system packages..."
sudo apt-get update
sudo apt-get install -y \
  python3-pip \
  python3-venv \
  python3-opencv \
  python3-numpy \
  tesseract-ocr
if [[ "$ON_PI" -eq 1 ]]; then
  sudo apt-get install -y python3-picamera2 rpicam-apps || sudo apt-get install -y python3-picamera2 libcamera-apps
fi

echo "Creating a virtualenv that can see the apt Python packages..."
python3 -m venv --system-site-packages "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --upgrade pip
"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"

if ! "$ROOT/.venv/bin/python" -c "import cv2, numpy" >/dev/null 2>&1; then
  echo "apt did not provide OpenCV; installing the dev requirements instead."
  "$ROOT/.venv/bin/pip" install -r "$ROOT/requirements-dev.txt"
fi

"$ROOT/.venv/bin/python" -c "import cv2, flask, yaml, pytesseract; print('imports ok', cv2.__version__)"

if [[ "$ON_PI" -eq 1 ]]; then
  SERVICE_USER="${SUDO_USER:-$USER}"
  sudo usermod -aG video "$SERVICE_USER" || true
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$SERVICE_USER|g" "$ROOT/scripts/pennywatch.service" \
    | sudo tee /etc/systemd/system/pennywatch.service >/dev/null
  sudo systemctl daemon-reload
  echo
  echo "Service installed for user ${SERVICE_USER}."
  echo "Start it with:  sudo systemctl enable --now pennywatch"
  echo "Logs:            journalctl -u pennywatch -f"
  echo "Then open http://<pi-address>:8080 on your phone."
else
  echo
  echo "Not a Raspberry Pi. Mock-camera demo:"
  echo "  $ROOT/.venv/bin/python -m pennywatch generate-samples"
  echo "  $ROOT/.venv/bin/python -m pennywatch all --config $ROOT/config.demo.yaml"
fi
