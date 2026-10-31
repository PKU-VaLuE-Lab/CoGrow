"""Verify provenance-selected planner evidence boundaries without any rollouts."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.audit_craftax_online import (
    EVIDENCE_FILES, OBSERVATION_CONTRACT_ASSET, evidence_contract_checks,
)


class EvidenceContractTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        for name in EVIDENCE_FILES:
            path = self.directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("original evidence\n")
        self.contract = b"fixed existing observation implementation\n"
        self.legacy = {"sha256": {}}
        self.current = {"sha256": {
            OBSERVATION_CONTRACT_ASSET: hashlib.sha256(self.contract).hexdigest(),
        }}

    def write_contract(self, raw=None):
        (self.directory / "observation_contract.txt").write_bytes(
            self.contract if raw is None else raw)

    def test_legacy_seven_files_stay_valid(self):
        self.assertTrue(all(evidence_contract_checks(self.directory, self.legacy).values()))

    def test_new_contract_requires_the_declared_hash(self):
        self.write_contract()
        self.assertTrue(all(evidence_contract_checks(self.directory, self.current).values()))
        self.write_contract(b"modified observation description\n")
        checks = evidence_contract_checks(self.directory, self.current)
        self.assertTrue(checks["evidence_whitelist"])
        self.assertFalse(checks["observation_contract_matches_provenance"])

    def test_missing_declared_contract_fails(self):
        checks = evidence_contract_checks(self.directory, self.current)
        self.assertFalse(checks["evidence_whitelist"])
        self.assertFalse(checks["observation_contract_matches_provenance"])

    def test_presence_does_not_authorize_legacy_extra_file(self):
        self.write_contract()
        self.assertFalse(evidence_contract_checks(self.directory, self.legacy)["evidence_whitelist"])

    def test_unlisted_evidence_stays_forbidden_in_both_versions(self):
        (self.directory / "other_run_results.json").write_text("{}")
        self.assertFalse(evidence_contract_checks(self.directory, self.legacy)["evidence_whitelist"])
        self.write_contract()
        self.assertFalse(evidence_contract_checks(self.directory, self.current)["evidence_whitelist"])

    def test_new_contract_does_not_mutate_legacy_whitelist(self):
        before = EVIDENCE_FILES.copy()
        self.write_contract()
        evidence_contract_checks(self.directory, self.current)
        self.assertEqual(EVIDENCE_FILES, before)
        (self.directory / "observation_contract.txt").unlink()
        self.assertTrue(all(evidence_contract_checks(self.directory, self.legacy).values()))


if __name__ == "__main__":
    unittest.main()
