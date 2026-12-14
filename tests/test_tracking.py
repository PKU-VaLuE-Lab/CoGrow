"""Check Minecraft tracking without starting MineStudio or contacting SwanLab."""
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("numpy"), "Minecraft runtime requires NumPy")
class MinecraftTrackingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = Path(__file__).resolve().parents[1] / "minecraft" / "runtime"
        with patch.object(sys, "path", [str(runtime), *sys.path]):
            from self_evolution.components.rl import tracking
        cls.tracking = tracking

    def start(self, output):
        settings = self.tracking.settings_from_environment(
            project="test", run_name="bucket", output=output)
        return self.tracking.initialize_tracking(settings, config={})

    def test_disabled_without_installation(self):
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ), \
                patch.dict(sys.modules, swanlab=None):
            os.environ.pop("COGROW_SWANLAB_MODE", None)
            tracker = self.start(Path(output))
            self.assertFalse(tracker.enabled)
            tracker.log({"success": 1})
            tracker.finish()
            self.assertFalse(list(Path(output).iterdir()))

    def test_explicit_mode_only_logs_in_for_online(self):
        for mode in ("local", "offline", "online"):
            swanlab = Mock()
            swanlab.get_run.return_value = None
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as output, \
                    patch.dict(os.environ, COGROW_SWANLAB_MODE=mode), \
                    patch.dict(sys.modules, swanlab=swanlab), patch("builtins.print"):
                tracker = self.start(Path(output))
                self.assertTrue(tracker.enabled)
                self.assertEqual(swanlab.init.call_args.kwargs["mode"], mode)
                self.assertEqual(swanlab.login.call_count, int(mode == "online"))
                tracker.finish()
                swanlab.finish.assert_called_once()
