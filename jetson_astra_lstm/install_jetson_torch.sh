#!/usr/bin/env bash
set -euo pipefail

# Install the NVIDIA aarch64 PyTorch build that matches the JetPack release.
# Do not replace this with a normal ``pip install torch``: PyPI does not ship
# the CUDA-enabled Jetson wheel used by this project.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if python3 -c 'import torch' >/dev/null 2>&1; then
  python3 -c 'import torch; print("PyTorch already installed: {}".format(torch.__version__))'
  exit 0
fi

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "This installer is for Jetson aarch64, found: $(uname -m)" >&2
  exit 1
fi

PYTHON_VERSION="$(python3 -c 'import sys; print("{}.{}".format(sys.version_info[0], sys.version_info[1]))')"
if [[ "${PYTHON_VERSION}" != "3.10" ]]; then
  echo "JetPack 6.1 PyTorch wheel requires Python 3.10; found ${PYTHON_VERSION}." >&2
  echo "Use Python 3.10 or set TORCH_INSTALL to a wheel built for this Python." >&2
  exit 1
fi

# L4T 36.4 is JetPack 6.1. NVIDIA's current compatibility table points to
# the 24.09 build, while the downloadable wheel is published with the
# 24.08 build suffix below. The URL is intentionally overridable for another
# JetPack release or an offline wheel.
L4T_VERSION=""
if command -v dpkg-query >/dev/null 2>&1; then
  L4T_VERSION="$(dpkg-query -W -f='${Version}' nvidia-l4t-core 2>/dev/null || true)"
fi

TORCH_INSTALL="${TORCH_INSTALL:-}"
if [[ -z "${TORCH_INSTALL}" && "${L4T_VERSION}" == 36.4* ]]; then
  TORCH_INSTALL="https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"
fi

if [[ -z "${TORCH_INSTALL}" ]]; then
  echo "Cannot select a PyTorch wheel automatically." >&2
  echo "Detected nvidia-l4t-core: ${L4T_VERSION:-unknown}" >&2
  echo "Set TORCH_INSTALL to the NVIDIA wheel matching this JetPack/Python." >&2
  echo "Example for JetPack 6.1/Python 3.10:" >&2
  echo "  export TORCH_INSTALL=https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl" >&2
  exit 1
fi

if [[ "${L4T_VERSION}" == 36.4* || "${INSTALL_CUSPARSELT:-0}" == 1 ]]; then
  echo "Checking cuSPARSELt dependency..."
  bash "${SCRIPT_DIR}/install_cusparselt_jetson.sh"
fi

echo "Installing Jetson PyTorch wheel: ${TORCH_INSTALL}"
python3 -m pip install --user --no-cache-dir "${TORCH_INSTALL}"

python3 -c 'import torch; print("PyTorch installed: {}".format(torch.__version__)); print("CUDA available: {}".format(torch.cuda.is_available()))'
echo "PyTorch setup complete."
