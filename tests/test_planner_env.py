"""Check proxy selection without launching a planner or simulator."""
import os
import unittest
from unittest.mock import patch

from cogrow_core.planning.client import _codex_subprocess_env


class PlannerEnvironmentTest(unittest.TestCase):
    def test_no_implicit_proxy(self):
        with patch.dict(os.environ, {"HTTPS_PROXY": "ambient", "all_proxy": "ambient"}, clear=True):
            for isolated in (False, True):
                env = _codex_subprocess_env(isolated_evidence_only=isolated)
                self.assertFalse(any(name.lower().endswith("_proxy") for name in env))

    def test_explicit_proxy_takes_precedence_in_both_modes(self):
        with patch.dict(os.environ, {"COGROW_PROXY": "env", "UNRELATED": "value"}, clear=True):
            for isolated in (False, True):
                for option, expected in [("", "env"), ("override", "override")]:
                    env = _codex_subprocess_env(option, isolated_evidence_only=isolated)
                    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                        self.assertEqual(env[name], expected)
                        self.assertEqual(env[name.lower()], expected)
                    self.assertEqual("UNRELATED" in env, not isolated)
                    self.assertNotIn("COGROW_PROXY", env)
            self.assertEqual(os.environ["COGROW_PROXY"], "env")
