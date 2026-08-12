#!/usr/bin/env bash
set -euo pipefail

# Install system dependencies without replacing the NVIDIA Jetson PyTorch
# wheel.  The legacy Astra S OpenNI2 SDK/driver must be supplied separately.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Project: ${PROJECT_DIR}"
echo "Installing JetPack-compatible system packages..."
sudo apt-get update
sudo apt-get install -y python3-pip python3-numpy python3-opencv libusb-1.0-0 v4l-utils

python3 -m pip install --user --upgrade 'numpy>=1.19,<2.0'

if [[ -n "${OPENNI2_REDIST:-}" ]]; then
  if [[ ! -f "${OPENNI2_REDIST}/libOpenNI2.so" ]]; then
    echo "OPENNI2_REDIST is set but libOpenNI2.so was not found: ${OPENNI2_REDIST}" >&2
    exit 1
  fi
  export OPENNI2_DRIVER="${OPENNI2_DRIVER:-${OPENNI2_REDIST}/OpenNI2/Drivers}"
  echo "Using OpenNI2 runtime: ${OPENNI2_REDIST}"
  echo "Using OpenNI2 drivers: ${OPENNI2_DRIVER}"
else
  echo "OPENNI2_REDIST is not set. Install the Orbbec OpenNI2 legacy SDK for Astra S,"
  echo "then export OPENNI2_REDIST=/path/to/OpenNI2/Redist before running."
fi

cd "${PROJECT_DIR}"
python3 -m jetson_astra_lstm.check_jetson
echo
echo "Next steps:"
echo "  1. Install the Astra S OpenNI2 Python binding (primesense/openni)."
echo "  2. Run: python3 -m jetson_astra_lstm.check_jetson --camera"
echo "  3. Calibrate: python3 -m jetson_astra_lstm.calibrate_astra --output jetson_astra_lstm/config/astra_s_calibration.json --display"
echo "  4. Start: ./jetson_astra_lstm/run_jetson.sh --display"
