#!/bin/bash
# Build the original Gemini capture protocol against Orbbec's native Mac library.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/.runtime/orbbec"
mkdir -p "$out/headers"
if [[ ! -e "$out/headers/libobsensor/ObSensor.hpp" ]]; then
    tar -xf 备份/Gemini335Le_本机精简交接_20261216.tar.zst --strip-components 4 -C "$out/headers" '*/OrbbecSDK_v2.9.3/include/*'
fi
wheel="$out/pyorbbecsdk2-2.1.3-cp313-cp313-macosx_11_0_universal2.whl"
if [[ ! -f "$wheel" ]]; then
    .venv/bin/python -m pip download --only-binary=:all: --no-deps -d "$out" 'pyorbbecsdk2==2.1.3'
fi
echo "d7233c13f5987b01fd7e26c7954c0a9e030c9a4867cd1687cf46cd409aeba69b  $wheel" | shasum -a 256 -c -
unzip -qo "$wheel" 'pyorbbecsdk/libOrbbecSDK.2.dylib' 'pyorbbecsdk/extensions/*' 'pyorbbecsdk/config/*' 'pyorbbecsdk/OrbbecSDKConfig.xml' 'pyorbbecsdk/licenses/*' -d "$out"
clang++ -std=c++17 -O2 -Wall -Wextra -isystem "$out/headers" part_pose_rgbd/mac_camera.cpp \
  "$out/pyorbbecsdk/libOrbbecSDK.2.dylib" -Wl,-rpath,@executable_path/pyorbbecsdk -o "$out/gemini_rgbd_capture"
"$out/gemini_rgbd_capture" --version
