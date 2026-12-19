#!/usr/bin/env bash
#
# Build and flash the GAP8 streamer (NanoCockpit pulp-frontnet overlay with
# hardware Auto-Exposure enabled via HIMAX_AE=1 by default) so the AI-deck
# streams 160x160 Himax frames + live GAP8 Frontnet predictions.
#
# Usage:
#   HIMAX_AE=1 ./scripts/build_flash_gap8_streamer.sh [build|flash]
#
set -euo pipefail

ACTION="${1:-flash}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_DIR="${REPO_ROOT}/firmware/gap8_streamer"

if [[ ! -d "${APP_DIR}" ]]; then
    echo "ERROR: Expected GAP8 streamer overlay dir at ${APP_DIR}" >&2
    exit 1
fi

if [[ "${ACTION}" != "build" && "${ACTION}" != "flash" ]]; then
    echo "Usage: $0 [build|flash]" >&2
    exit 2
fi

GAP_SDK_VERSION="${GAP_SDK_VERSION:-3.8.1}"
UBUNTU_VERSION="${UBUNTU_VERSION:-22.04}"
GAP_CONFIG="${GAP_CONFIG:-ai_deck}"
HIMAX_AE="${HIMAX_AE:-1}"
NETWORK_NAME="${NETWORK_NAME:-frontnet-160x32-bgaug}"
GAPY_OPENOCD_CABLE_GAP8="${GAPY_OPENOCD_CABLE_GAP8:-interface/ftdi/olimex-arm-usb-tiny-h.cfg}"
IMAGE="registry.gitlab.com/eliacereda/gapsdk:${UBUNTU_VERSION}-${GAP_SDK_VERSION}"

echo "==> NanoCockpit GAP8 pulp-frontnet overlay (${ACTION}, HIMAX_AE=${HIMAX_AE}, NETWORK_NAME=${NETWORK_NAME})"
echo "    App dir: ${APP_DIR}"
echo "    Image:   ${IMAGE}"

MAKE_TARGET="clean build image"
DOCKER_USB_ARGS=()
if [[ "${ACTION}" == "flash" ]]; then
    MAKE_TARGET="clean all flash"
    DOCKER_USB_ARGS=(--device-cgroup-rule="c 189:* rmw" -v /dev/bus:/dev/bus -v /dev/serial:/dev/serial:ro)
fi

docker run --rm \
    -v "${REPO_ROOT}:/work" \
    -e "HIMAX_AE=${HIMAX_AE}" \
    -e "NETWORK_NAME=${NETWORK_NAME}" \
    -e "GAPY_OPENOCD_CABLE=${GAPY_OPENOCD_CABLE_GAP8}" \
    "${DOCKER_USB_ARGS[@]}" \
    "${IMAGE}" \
    /bin/bash -c "
        set -e
        source /gap_sdk/configs/${GAP_CONFIG}.sh
        cd /work/firmware/gap8_streamer
        make ${MAKE_TARGET} NETWORK_NAME=\"\${NETWORK_NAME}\"
        chown -R $(id -u):$(id -g) /work/firmware/gap8_streamer/BUILD
    "

# Restore host ownership on files created inside the container
if command -v sudo >/dev/null 2>&1; then
    sudo -n chown -R "$(id -u):$(id -g)" "${APP_DIR}" 2>/dev/null || true
fi

echo "==> Done (${ACTION}): ${APP_DIR}/BUILD/GAP8_V2/GCC_RISCV/target.board.devices.flash.img"
