#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS_DIR="${SCRIPT_DIR}/../weights"
mkdir -p "${WEIGHTS_DIR}"

PROTOTXT="${WEIGHTS_DIR}/MobileNetSSD_deploy.prototxt"
CAFFE_MODEL="${WEIGHTS_DIR}/MobileNetSSD_deploy.caffemodel"
PROTOTXT_SHA256="2D180F723B3109E21F8287F6B3C691390D07B60EED998327CD3259FFA0E50608"
CAFFE_MODEL_SHA256="52EED8BE80522C152A17FB56740DE705B79881BDE1A167E0E747310523685FC7"

check_hash() {
  local path="$1"
  local expected="$2"
  [[ -f "${path}" ]] || return 1
  [[ "$(sha256sum "${path}" | awk '{print toupper($1)}')" == "${expected}" ]] || return 1
}

if check_hash "${PROTOTXT}" "${PROTOTXT_SHA256}" && check_hash "${CAFFE_MODEL}" "${CAFFE_MODEL_SHA256}"; then
  echo "MobileNet-SSD files already present and verified."
  exit 0
fi

curl -L --fail --retry 3 \
  "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt" \
  -o "${PROTOTXT}.tmp"
curl -L --fail --retry 3 \
  "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel" \
  -o "${CAFFE_MODEL}.tmp"
mv "${PROTOTXT}.tmp" "${PROTOTXT}"
mv "${CAFFE_MODEL}.tmp" "${CAFFE_MODEL}"

check_hash "${PROTOTXT}" "${PROTOTXT_SHA256}" || { echo "prototxt checksum failed" >&2; exit 1; }
check_hash "${CAFFE_MODEL}" "${CAFFE_MODEL_SHA256}" || { echo "caffemodel checksum failed" >&2; exit 1; }

echo "Downloaded MobileNet-SSD files to ${WEIGHTS_DIR}"
