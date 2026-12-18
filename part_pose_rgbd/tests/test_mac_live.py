"""Network guards only. No actual network traffic or camera reconfiguration."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import tempfile

import mac_live


class DirectEthernetTests(TestCase):
    @patch("mac_live.subprocess.check_output")
    def test_adapter_requires_unique_address_and_mask(self, output):
        valid = "en7: flags\n\tinet 192.168.123.222 netmask 0xffffff00 broadcast 192.168.123.255\n"
        output.return_value = valid
        mac_live.check_adapter()
        for bad in ("", valid + valid, valid.replace("ffffff00", "ffff0000")):
            output.return_value = bad
            with self.assertRaises(RuntimeError):
                mac_live.check_adapter()

    @patch("mac_live.subprocess.check_output")
    def test_link_local_direct_adapter(self, output):
        net = "en7: flags\n\tinet 169.254.97.65 netmask 0xffff0000 broadcast 169.254.255.255\n"
        output.return_value = net
        self.assertEqual(mac_live.check_adapter(), ("en7", "169.254.97.65", "169.254.97.10"))
        for bad in (net.replace("97.65", "97.10"), net + net.replace("en7", "en8")):
            output.return_value = bad
            with self.assertRaises(RuntimeError):
                mac_live.check_adapter()

    @patch("mac_live.check_adapter", return_value=("en7", "169.254.97.65", "169.254.97.10"))
    @patch("mac_live.subprocess.run")
    def test_restore_scopes_link_local_check_to_usb(self, run, check):
        run.return_value.returncode = 2
        mac_live.restore()
        args = run.call_args_list[0].args[0]
        self.assertEqual(args[-5:], ["-b", "en7", "-S", "169.254.97.65", "169.254.97.10"])
        self.assertEqual(run.call_args.kwargs["env"]["GEMINI_RESTORE_HOST"], "169.254.97.65")

    @patch("mac_live.check_adapter")
    @patch("mac_live.subprocess.run")
    def test_restore_stops_if_address_used_or_probe_failed(self, run, check):
        check.return_value = ("en7", mac_live.HOST, mac_live.TARGET)
        for code in (0, 1):
            run.reset_mock()
            run.return_value.returncode = code
            with self.assertRaises(RuntimeError):
                mac_live.restore()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], "/sbin/ping")

    def test_live_data_never_imports_recordings_or_robot_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data"
            for name in ("recipes", "scene_configs", "captures"):
                (source / name).mkdir(parents=True)
            for name in ("scene.json", "background_depth.npy", "robot_coordinate.json"):
                (source / name).write_text("archive")
            dst = root / "station"
            with patch.object(mac_live, "DATA", dst), patch.object(mac_live, "ROOT", root):
                mac_live.prepare_data()
                self.assertFalse((dst / "robot_coordinate.json").exists())
                self.assertFalse((dst / "captures").exists())
                (dst / "scene.json").write_text("new")
                mac_live.prepare_data()
                self.assertEqual((dst / "scene.json").read_text(), "new")
