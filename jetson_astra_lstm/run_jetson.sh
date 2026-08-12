#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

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
