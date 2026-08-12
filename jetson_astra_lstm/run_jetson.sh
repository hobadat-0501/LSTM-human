#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

# NVIDIA's Jetson PyTorch verification notes include this path on systems
# where LLVM supplies a runtime dependency. Keep it optional for JetPack
# images that do not ship llvm-8.
if [[ -d /usr/lib/llvm-8/lib ]]; then
  export LD_LIBRARY_PATH="/usr/lib/llvm-8/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
if [[ -d /usr/local/cuda/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ -z "${OPENNI2_REDIST:-}" ]]; then
  for candidate in "${HOME}/OpenNI2/Redist" "${HOME}/OpenNI-Linux-Arm-2.2/Redist"; do
    if [[ -f "${candidate}/libOpenNI2.so" ]]; then
      export OPENNI2_REDIST="${candidate}"
      break
    fi
  done
fi
if [[ -n "${OPENNI2_REDIST:-}" ]]; then
  export OPENNI2_DRIVER="${OPENNI2_DRIVER:-${OPENNI2_REDIST}/OpenNI2/Drivers}"
fi

if [[ -z "${OPENNI2_REDIST:-}" ]]; then
  echo "ERROR: OPENNI2_REDIST is not set and no Astra OpenNI2 runtime was found." >&2
  echo "Set it to the Redist directory from the Linux ARM64 Orbbec SDK." >&2
  exit 1
fi

if [[ ! -f "${OPENNI2_REDIST}/libOpenNI2.so" ]]; then
  echo "ERROR: libOpenNI2.so not found under ${OPENNI2_REDIST}" >&2
  exit 1
fi

OPENNI_ARGS=()
if [[ -n "${OPENNI2_REDIST:-}" ]]; then
  OPENNI_ARGS+=(--openni-path "${OPENNI2_REDIST}")
fi

exec python3 -m jetson_astra_lstm.run_astra_lstm \
  --model "${SCRIPT_DIR}/models/best_probabilistic_lstm.pt" \
  --detector-prototxt "${SCRIPT_DIR}/weights/MobileNetSSD_deploy.prototxt" \
  --detector-model "${SCRIPT_DIR}/weights/MobileNetSSD_deploy.caffemodel" \
  --calibration "${SCRIPT_DIR}/config/astra_s_calibration.json" \
  --csv "${SCRIPT_DIR}/logs/astra_tracks.csv" \
  "${OPENNI_ARGS[@]}" \
  "$@"
