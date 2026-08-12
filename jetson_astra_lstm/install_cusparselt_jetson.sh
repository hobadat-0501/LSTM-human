#!/usr/bin/env bash
set -euo pipefail

# cuSPARSELt is a native dependency of the NVIDIA JetPack 6.1 PyTorch wheel.
# The archive is downloaded from NVIDIA and is not redistributed in this repo.

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "cuSPARSELt Jetson setup requires aarch64; found $(uname -m)." >&2
  exit 1
fi

if ldconfig -p 2>/dev/null | grep -q 'libcusparseLt.so.0'; then
  echo "cuSPARSELt already available through ldconfig."
  exit 0
fi

for library_dir in /usr/local/cuda/lib64 /usr/lib/aarch64-linux-gnu; do
  if [[ -f "${library_dir}/libcusparseLt.so.0" ]]; then
    echo "cuSPARSELt already available: ${library_dir}/libcusparseLt.so.0"
    exit 0
  fi
done

VERSION="${CUSPARSELT_VERSION:-0.6.3.2}"
ARCHIVE_NAME="libcusparse_lt-linux-aarch64-${VERSION}-archive.tar.xz"
ARCHIVE_URL="${CUSPARSELT_URL:-https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64/${ARCHIVE_NAME}}"
EXPECTED_SHA256="${CUSPARSELT_SHA256:-91501d0c05d1ff0dd67399ecd7c1bf76a620e842dce54ae4c8a1f07cec0673e5}"

if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
  echo "Need curl or wget to download cuSPARSELt." >&2
  exit 1
fi
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "Need sha256sum to verify cuSPARSELt." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE_NAME}"

echo "Downloading cuSPARSELt ${VERSION} from NVIDIA..."
if command -v curl >/dev/null 2>&1; then
  curl --fail --location --retry 3 --output "${ARCHIVE_PATH}" "${ARCHIVE_URL}"
else
  wget --tries=3 --output-document="${ARCHIVE_PATH}" "${ARCHIVE_URL}"
fi

echo "${EXPECTED_SHA256}  ${ARCHIVE_PATH}" | sha256sum --check --status
echo "cuSPARSELt archive SHA-256 verified."

tar -xJf "${ARCHIVE_PATH}" -C "${TMP_DIR}"
ARCHIVE_ROOT="${TMP_DIR}/libcusparse_lt-linux-aarch64-${VERSION}-archive"
if [[ ! -d "${ARCHIVE_ROOT}/lib" || ! -d "${ARCHIVE_ROOT}/include" ]]; then
  echo "Unexpected cuSPARSELt archive layout: ${ARCHIVE_ROOT}" >&2
  exit 1
fi

CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
sudo mkdir -p "${CUDA_ROOT}/include" "${CUDA_ROOT}/lib64"
sudo cp -a "${ARCHIVE_ROOT}/include/." "${CUDA_ROOT}/include/"
sudo cp -a "${ARCHIVE_ROOT}/lib/." "${CUDA_ROOT}/lib64/"
sudo ldconfig

if ! ldconfig -p 2>/dev/null | grep -q 'libcusparseLt.so.0' && \
   [[ ! -f "${CUDA_ROOT}/lib64/libcusparseLt.so.0" ]]; then
  echo "cuSPARSELt installation completed but libcusparseLt.so.0 was not found." >&2
  exit 1
fi
echo "cuSPARSELt setup complete."
