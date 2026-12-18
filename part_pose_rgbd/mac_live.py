"""Direct Ethernet live camera service. Never substitute a recorded frame."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BRIDGE = ROOT.parent / ".runtime/orbbec/gemini_rgbd_capture"
DATA = ROOT.parent / "Mac工位"
HOST = "192.168.123.222"
TARGET = "192.168.123.10"
LINK_TARGET = "169.254.97.10"


def check_adapter():
    interfaces = subprocess.check_output(["/sbin/ifconfig", "-a"], text=True)
    # Prefer the original static setup. A direct USB adapter using DHCP may
    # instead select an IPv4 link-local address when there is no DHCP server.
    fixed, local = [], []
    for block in interfaces.split("\n"):
        if block and not block[0].isspace():
            interface = block.split(":")[0]
            continue
        fields = block.split()
        if fields[:1] != ["inet"] or len(fields) < 4:
            continue
        addr, mask = fields[1], fields[3].lower()
        if addr == HOST and mask == "0xffffff00":
            fixed.append((interface, addr, TARGET))
        elif (interface.startswith("en") and addr.startswith("169.254.")
              and mask == "0xffff0000" and addr != LINK_TARGET):
            local.append((interface, addr, LINK_TARGET))
    candidates = fixed or local
    if len(candidates) != 1:
        raise RuntimeError("请检查 USB 网卡，或将其手动设置为 192.168.123.222 / 255.255.255.0")
    return candidates[0]


def ping_adapter(interface, host, target):
    # Scope ARP and ping to the direct interface even when Wi-Fi has a
    # competing link-local route. Never change global routes or Wi-Fi.
    return subprocess.run(["/sbin/ping", "-n", "-c", "1", "-W", "1000",
                           "-b", interface, "-S", host, target],
                          capture_output=True, timeout=5)


def prepare_direct():
    interface, host, target = check_adapter()
    os.environ["GEMINI_CAMERA_IP"] = target
    if target == LINK_TARGET:
        ping_adapter(interface, host, target)


def restore():
    interface, host, target = check_adapter()
    probe = ping_adapter(interface, host, target)
    if probe.returncode == 0:
        raise RuntimeError("目标地址已有设备响应，未修改。请直接启动实时识别。")
    if probe.returncode != 2:
        raise RuntimeError("无法核实目标地址是否可用，未修改。")
    subprocess.run([BRIDGE, "--restore-ip"], check=True, timeout=20,
                   env={**os.environ, "GEMINI_RESTORE_HOST": host})


def prepare_data():
    if not DATA.exists():
        with tempfile.TemporaryDirectory(dir=DATA.parent) as tmp:
            dst = Path(tmp) / "data"
            for folder in ("recipes", "scene_configs"):
                shutil.copytree(ROOT / "data" / folder, dst / folder)
            for name in ("scene.json", "background_depth.npy"):
                shutil.copy2(ROOT / "data" / name, dst / name)
            # Robot extrinsics depend on the mounting position. Leave unconfigured.
            dst.rename(DATA)
    if not (DATA / "recipes").is_dir():
        raise RuntimeError(f"工位数据不完整，请检查 {DATA}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-ip", action="store_true")
    parser.add_argument("--port", type=int, default=5002)
    args = parser.parse_args()
    if not os.access(BRIDGE, os.X_OK):
        subprocess.run(["/bin/bash", ROOT / "build_mac_camera.sh"], check=True)
    if args.restore_ip:
        restore()
        return

    prepare_data()
    os.environ.update(PART_POSE_DATA_ROOT=str(DATA), GEMINI_RGBD_BRIDGE=str(BRIDGE),
                      GEMINI_CAMERA_IP=TARGET, GEMINI_MAC_DIRECT="1")
    import mac
    import app
    import camera
    import accelerated_segmenter as segmenter
    import core

    mac.configure_accelerator("auto")
    app.ensure_data_dirs()
    signal.signal(signal.SIGTERM, app._handle_shutdown_signal)
    try:
        print("FastSAM", segmenter.warm_accelerated_segmenter(), flush=True)
        camera.start_camera()
        app.app.run(host="127.0.0.1", port=args.port, use_reloader=False, threaded=True)
    finally:
        camera.shutdown_camera()
        app._DETECTION_EXECUTOR.shutdown(wait=True, cancel_futures=True)
        core.shutdown_match_processes()
        segmenter.shutdown_accelerated_segmenter()


if __name__ == "__main__":
    main()
