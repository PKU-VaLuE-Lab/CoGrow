"""Storage and recovery checks for isolated planner invocations."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beat import planner


class LocalPlannerStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / "call"
        evidence = self.output / "evidence"
        evidence.mkdir(parents=True)
        (evidence / "statistics.json").write_text('{"frames": 123}\n')
        self.kwargs = dict(repo_root=self.directory.name,
                           output_dir=self.output, model="gpt-6.1-sol",
                           reasoning_effort="xhigh", proxy="test-proxy",
                           timeout_seconds=1800, isolated_evidence_only=True)

    def fake_call(self, prompt, **kwargs):
        local = Path(kwargs["output_dir"])
        self.local = local
        self.assertEqual(local.parent, Path("/tmp"))
        self.assertNotEqual(local, self.output)
        for key, expected in self.kwargs.items():
            if key != "output_dir":
                self.assertEqual(kwargs[key], expected)
        self.assertEqual(prompt, "Return JSON")
        self.assertEqual((local / "evidence/statistics.json").read_bytes(),
                         (self.output / "evidence/statistics.json").read_bytes())
        home = local / "codex_session/home"
        (home / "sessions").mkdir(parents=True)
        (home / "auth.json").write_text("MUST NOT ARCHIVE")
        (home / "cache.db").write_text("PRIVATE CLI CACHE")
        (home / "sessions/rollout.jsonl").write_text('{"type":"turn_context"}\n')
        (local / "codex_session/session.json").write_text('{"thread_id":"test"}')
        (local / "codex_result").mkdir()
        response = '{"status":"ok"}'
        (local / "codex_result/last_message.txt").write_text(response)
        (local / "codex_stdout.log").write_text(response)
        (local / "codex_stderr.log").write_text("diagnostic\n")
        (local / "codex_events.jsonl").write_text('{"type":"turn.completed"}\n')
        # The existing learner recovery path must work before archival too.
        self.assertTrue((self.output / "codex_stdout.log").is_symlink())
        self.assertEqual(json.loads((self.output / "codex_stdout.log").read_text()),
                         {"status": "ok"})
        return response

    def test_completed_reply_is_recoverable_then_archived_without_credentials(self):
        with patch.object(planner, "_run_codex_once", side_effect=self.fake_call):
            result = planner.run_codex_json("Return JSON", **self.kwargs)
        self.assertEqual(result, {"status": "ok"})
        self.assertFalse(self.local.exists())
        for name in ("codex_stdout.log", "codex_stderr.log", "codex_events.jsonl"):
            self.assertTrue((self.output / name).is_file())
            self.assertFalse((self.output / name).is_symlink())
        home = self.output / "codex_session/home"
        self.assertTrue((home / "sessions/rollout.jsonl").exists())
        self.assertFalse((home / "auth.json").exists())
        self.assertFalse((home / "cache.db").exists())
        self.assertEqual(json.loads((self.output / "local_io.json").read_text())["status"],
                         "archived")
        with patch.object(planner, "_run_codex_once") as call:
            with self.assertRaises(FileExistsError):
                planner.run_codex_json("Return JSON", **self.kwargs)
            call.assert_not_called()

    def test_timeout_preserves_logs_but_does_not_deliver_a_partial_reply(self):
        def timeout(prompt, **kwargs):
            local = Path(kwargs["output_dir"])
            self.local = local
            (local / "codex_stderr.log").write_text("timeout evidence\n")
            (local / "codex_events.jsonl").write_text('{"type":"thread.started"}\n')
            raise subprocess.TimeoutExpired("codex", 1800)
        with patch.object(planner, "_run_codex_once", side_effect=timeout):
            with self.assertRaises(subprocess.TimeoutExpired):
                planner.run_codex_json("Return JSON", **self.kwargs)
        self.assertEqual((self.output / "codex_stderr.log").read_text(), "timeout evidence\n")
        self.assertEqual((self.output / "codex_stdout.log").read_text(), "")
        self.assertFalse(self.local.exists())

    def test_archive_failure_retains_the_complete_reply_and_live_links(self):
        with patch.object(planner, "_run_codex_once", side_effect=self.fake_call), \
                patch.object(planner, "_archive_local_call", side_effect=OSError("storage unavailable")):
            with self.assertRaisesRegex(OSError, "storage unavailable"):
                planner.run_codex_json("Return JSON", **self.kwargs)
        self.addCleanup(shutil.rmtree, self.local)
        self.assertTrue(self.local.is_dir())
        self.assertTrue((self.output / "codex_stdout.log").is_symlink())
        self.assertEqual(json.loads((self.output / "codex_stdout.log").read_text()),
                         {"status": "ok"})

    def test_staging_does_not_follow_evidence_symlinks_to_host_files(self):
        outside = Path(self.directory.name) / "private.txt"
        outside.write_text("not planner evidence")
        (self.output / "evidence/external_link").symlink_to(outside)
        def verify(prompt, **kwargs):
            staged = Path(kwargs["output_dir"]) / "evidence/external_link"
            self.assertTrue(staged.is_symlink())
            self.assertEqual(staged.readlink(), outside)
            return self.fake_call(prompt, **kwargs)
        with patch.object(planner, "_run_codex_once", side_effect=verify):
            planner.run_codex_json("Return JSON", **self.kwargs)

    def test_session_resume_is_rejected_before_creating_a_call(self):
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            planner.run_codex_json("Return JSON", session_dir="existing", **self.kwargs)
        self.assertFalse((self.output / "codex_session").exists())


if __name__ == "__main__":
    unittest.main()
