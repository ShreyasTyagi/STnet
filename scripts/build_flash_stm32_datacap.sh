#!/usr/bin/env bash
#
# Build and flash the data-collection-only (no-flight + 1:1 Frontnet KF) STM32 firmware.
#
# Usage:
#   ./scripts/build_flash_stm32_datacap.sh [build|flash]
#
set -euo pipefail

ACTION="${1:-build}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_DIR="${REPO_ROOT}/firmware/stm32_datacap"
IMAGE="${STM32_BUILDER_IMAGE:-bitcraze/builder:latest}"

if [[ "${ACTION}" != "build" && "${ACTION}" != "flash" ]]; then
    echo "Usage: $0 [build|flash]" >&2
    exit 2
fi

if [[ "${ACTION}" == "build" || ! -f "${APP_DIR}/cf2.bin" ]]; then
    echo "==> Building STM32 data-collection firmware (${IMAGE})"
    docker run --rm \
        --user "$(id -u):$(id -g)" \
        -v "${REPO_ROOT}:/work" \
        -w /work/firmware/stm32_datacap \
        "${IMAGE}" \
        /bin/bash -c "set -e; make clean && rm -rf bin && make all -j\$(nproc)"
fi

if [[ ! -f "${APP_DIR}/cf2.bin" ]]; then
    echo "ERROR: Expected cf2.bin at ${APP_DIR}/cf2.bin" >&2
    exit 1
fi

if [[ "${ACTION}" == "flash" ]]; then
    echo "==> Flashing ${APP_DIR}/cf2.bin to Crazyflie STM32 bootloader via Crazyradio PA"
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        "${REPO_ROOT}/.venv/bin/python" "${SCRIPT_DIR}/flash_stm32.py" "${APP_DIR}/cf2.bin"
    elif command -v python3 >/dev/null 2>&1; then
        python3 "${SCRIPT_DIR}/flash_stm32.py" "${APP_DIR}/cf2.bin"
    else
        echo "ERROR: No Python environment with cflib found." >&2
        exit 1
    fi
fi

echo "==> Done (${ACTION}): ${APP_DIR}/cf2.bin"
