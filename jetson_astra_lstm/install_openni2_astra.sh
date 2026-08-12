#!/usr/bin/env bash
set -euo pipefail

# Install the pure-Python OpenNI2 binding and validate the external native
# OpenNI2 runtime used by Astra S. The SDK itself is distributed separately
# by Orbbec because it contains binary drivers and firmware-specific files.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECK_CAMERA=0

for arg in "$@"; do
  case "${arg}" in
    --camera) CHECK_CAMERA=1 ;;
    -h|--help)
      echo "Usage: $0 [--camera]"
      echo "  --camera  open one Astra S device after validating the SDK"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${OPENNI2_REDIST:-}" ]]; then
  for candidate in \
    "${HOME}/OpenNI2/Redist" \
    "${HOME}/OpenNI-Linux-Arm-2.2/Redist" \
    "${HOME}/OpenNI-Linux-Arm-2.3/Redist" \
    "${PROJECT_DIR}/third_party/OpenNI2/Redist"; do
    if [[ -f "${candidate}/libOpenNI2.so" ]]; then
      export OPENNI2_REDIST="${candidate}"
      break
    fi
  done
fi

echo "Installing OpenNI2 Python binding (primesense)..."
if ! python3 -c 'from primesense import openni2' >/dev/null 2>&1 && \
   ! python3 -c 'from openni import openni2' >/dev/null 2>&1; then
  python3 -m pip install --user --upgrade 'primesense==2.2.0.30.post5'
fi

if ! python3 -c 'from primesense import openni2' >/dev/null 2>&1 && \
   ! python3 -c 'from openni import openni2' >/dev/null 2>&1; then
  echo "OpenNI2 Python binding could not be imported." >&2
  exit 1
fi
echo "OK OpenNI2 Python binding"

if [[ -z "${OPENNI2_REDIST:-}" ]]; then
  echo "OpenNI2 Python binding is installed, but the native Astra SDK is not configured."
  echo "Download the Linux ARM64 OpenNI2 SDK from Orbbec and set:"
  echo "  export OPENNI2_REDIST=/path/to/OpenNI-Linux-Arm-2.2/Redist"
  echo "  export OPENNI2_DRIVER=\${OPENNI2_REDIST}/OpenNI2/Drivers"
  if [[ "${CHECK_CAMERA}" == 1 ]]; then
    exit 1
  fi
  exit 0
fi

if [[ ! -f "${OPENNI2_REDIST}/libOpenNI2.so" ]]; then
  echo "libOpenNI2.so not found under OPENNI2_REDIST: ${OPENNI2_REDIST}" >&2
  exit 1
fi
export OPENNI2_DRIVER="${OPENNI2_DRIVER:-${OPENNI2_REDIST}/OpenNI2/Drivers}"
if [[ ! -d "${OPENNI2_DRIVER}" ]]; then
  echo "WARNING: OpenNI2 driver directory not found: ${OPENNI2_DRIVER}" >&2
fi
echo "Using OpenNI2 runtime: ${OPENNI2_REDIST}"
echo "Using OpenNI2 drivers: ${OPENNI2_DRIVER}"

OPENNI2_REDIST="${OPENNI2_REDIST}" OPENNI2_DRIVER="${OPENNI2_DRIVER}" CHECK_CAMERA="${CHECK_CAMERA}" python3 - <<'PY'
import os

try:
    from primesense import openni2
except ImportError:
    from openni import openni2

runtime = os.environ["OPENNI2_REDIST"]
openni2.initialize(runtime)
try:
    if os.environ.get("CHECK_CAMERA") == "1":
        device = openni2.Device.open_any()
        print("OK Astra S device: {}".format(device.get_device_info().name))
    else:
        print("OK OpenNI2 native runtime loaded")
finally:
    openni2.unload()
PY

echo "OpenNI2/Astra setup complete."
