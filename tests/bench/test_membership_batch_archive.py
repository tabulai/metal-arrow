"""Verify the integrity and performance gates of the archived membership experiment."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "bench" / "results" / "polars-relational"
PREFIX = "m4-max-2026-11-08-membership-batch"


class MembershipBatchArchiveTests(unittest.TestCase):
    def test_report_and_evidence_match_the_historical_audit(self):
        bundle = json.loads(gzip.decompress((ARCHIVE / f"{PREFIX}-audit-evidence.json.gz").read_bytes()))
        report_audit = json.loads(bundle["files"]["mr30-batch-independent-report-check.json"]["text"])
        report = (ARCHIVE / f"{PREFIX}.md").read_bytes()
        self.assertEqual(sha256(report).hexdigest(), report_audit["report_sha256"])

        links = set(re.findall(r"\]\((" + PREFIX + r"[^\s)]+)\)", report.decode()))
        self.assertEqual(links, {entry["link"] for entry in report_audit["local_links_verified"]})
        for name in links:
            self.assertTrue((ARCHIVE / name).is_file(), name)

        for name, receipt in bundle["copied_artifacts"].items():
            with self.subTest(artifact=name):
                self.assertEqual(sha256((ARCHIVE / name).read_bytes()).hexdigest(), receipt["sha256"])

    def test_performance_gate_matches_archived_repeat_samples(self):
        samples = (ARCHIVE / f"{PREFIX}.json.gz").read_bytes()
        policy = (ARCHIVE / f"{PREFIX}-policy.json").read_bytes()
        result = json.loads((ARCHIVE / f"{PREFIX}-performance-result.json").read_bytes())
        self.assertEqual(sha256(samples).hexdigest(), result["raw_sha256"])
        self.assertEqual(sha256(policy).hexdigest(), result["policy_sha256"])
        records = json.loads(gzip.decompress(samples))["samples"]
        self.assertEqual(len(records), json.loads(policy)["fresh_timing_workers"])

        repeats = defaultdict(dict)
        for record in records:
            key = tuple(record[field] for field in ("case", "version", "how", "engine"))
            repeat, = (call for call in record["measurements"] if call["regime"] == "repeat")
            repeats[key][record["block"]] = repeat["total_ms"]

        def medians(cell, *engines):
            key = tuple(cell[field] for field in ("case", "version", "how"))
            matched = [repeats[key + (engine,)] for engine in engines]
            for engine, times in zip(engines, matched):
                self.assertEqual(times.keys(), matched[0].keys())
                self.assertEqual(len(times), cell["blocks"])
                self.assertAlmostEqual(median(times.values()), cell[f"{engine}_median_ms"], places=12)
            return [median(times.values()) for times in matched]

        unique_passes = 0
        for cell in result["unique_targets"]:
            candidate, pr28, pr27 = medians(cell, "candidate", "pr28", "pr27")
            passed = candidate <= 0.90 * pr28 and candidate <= pr27 + max(0.10 * pr27, 0.15)
            self.assertEqual(passed, cell["passed"])
            unique_passes += passed
        duplicate_passes = 0
        for cell in result["duplicate_guards"]:
            candidate, pr28 = medians(cell, "candidate", "pr28")
            passed = candidate <= pr28 + max(0.05 * pr28, 0.20)
            self.assertEqual(passed, cell["passed"])
            duplicate_passes += passed
        self.assertEqual(unique_passes, result["unique_target_cells_passed"])
        self.assertEqual(duplicate_passes, result["duplicate_guard_cells_passed"])
        self.assertFalse(result["numeric_gate_passed"])
