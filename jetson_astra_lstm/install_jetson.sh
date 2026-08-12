#!/usr/bin/env bash
set -euo pipefail

# Install system dependencies and the NVIDIA Jetson PyTorch wheel. The legacy
# Astra S OpenNI2 native SDK/driver must be supplied separately.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Project: ${PROJECT_DIR}"
echo "Installing JetPack-compatible system packages..."
sudo apt-get update
sudo apt-get install -y python3-pip python3-numpy python3-opencv libopenblas-dev libusb-1.0-0 v4l-utils

python3 -m pip install --user --upgrade 'numpy==1.26.1'

echo "Installing the Jetson/NVIDIA PyTorch build..."
bash "${SCRIPT_DIR}/install_jetson_torch.sh"

echo "Installing the Astra/OpenNI2 Python binding..."
bash "${SCRIPT_DIR}/install_openni2_astra.sh"

if [[ -n "${OPENNI2_REDIST:-}" ]]; then
  if [[ ! -f "${OPENNI2_REDIST}/libOpenNI2.so" ]]; then
    echo "OPENNI2_REDIST is set but libOpenNI2.so was not found: ${OPENNI2_REDIST}" >&2
    exit 1
  fi
  export OPENNI2_DRIVER="${OPENNI2_DRIVER:-${OPENNI2_REDIST}/OpenNI2/Drivers}"
  echo "Using OpenNI2 runtime: ${OPENNI2_REDIST}"
  echo "Using OpenNI2 drivers: ${OPENNI2_DRIVER}"
else
  echo "WARNING: OPENNI2_REDIST is not set. Install the Linux ARM64 Orbbec"
  echo "OpenNI2 legacy SDK for Astra S, then export OPENNI2_REDIST before running."
fi

cd "${PROJECT_DIR}"
python3 -m jetson_astra_lstm.check_jetson
echo
echo "Next steps:"
echo "  1. Set OPENNI2_REDIST=/path/to/OpenNI-Linux-Arm-2.2/Redist"
echo "  2. Run: bash jetson_astra_lstm/install_openni2_astra.sh --camera"
echo "  3. Run: python3 -m jetson_astra_lstm.check_jetson --camera"
echo "  4. Calibrate: python3 -m jetson_astra_lstm.calibrate_astra --output jetson_astra_lstm/config/astra_s_calibration.json --display"
echo "  5. Start: ./jetson_astra_lstm/run_jetson.sh --display"
