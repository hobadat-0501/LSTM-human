#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS_DIR="${SCRIPT_DIR}/../weights"
mkdir -p "${WEIGHTS_DIR}"

curl -L --fail --retry 3 \
  "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt" \
  -o "${WEIGHTS_DIR}/MobileNetSSD_deploy.prototxt"
curl -L --fail --retry 3 \
  "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel" \
  -o "${WEIGHTS_DIR}/MobileNetSSD_deploy.caffemodel"

echo "Downloaded MobileNet-SSD files to ${WEIGHTS_DIR}"
