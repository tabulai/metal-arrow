"""Offline release evaluator checks. No adapters, GPU work or timings."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from bench.pandas_dropin import p4_gate as gate
except FileNotFoundError:
    gate = None


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if gate is None:
            raise unittest.SkipTest('bench/results archive absent in isolated copy')
        path = gate.ROOT / 'bench/results/pandas-dropin/r3-m4-max-2026-11-06/16M-arrow.json.gz'
        with gzip.open(path, 'rt') as stream:
            cls.reference = json.load(stream)

    def setUp(self):
        # The production gate always uses both frozen 100,000-resample settings.
        self.addCleanup(patch.stopall)
        patch.object(gate, 'RESAMPLES', 1000).start()

    def fixture(self):
        r = copy.deepcopy(self.reference)
        r['repeat'] = 2
        r['requested']['regimes'] = ['fresh']
        r['trials'] = [t for t in r['trials'] if t['regime'] == 'fresh' and t['pair'] < 2]
        return r

    def staged_311(self):
        r = self.fixture()
        r.update(r4_pilot=True, runner_sha256=gate.digest(gate.ROOT / 'bench/pandas_dropin/p2.py'))
        r['versions']['pandas'] = '3.1.1'
        for src in r['source'].values():
            src['pyproject_sha256'] = '2' * 64
        r['source']['baseline']['unavailable'] = 'installed pandas 3.1.1 outside shipped pandas<3.1,>=3.0'
        r['trials'] = [t for t in r['trials'] if t['arm'] != 'baseline']
        return r

    def test_historical_binding_never_promotes(self):
        report = self.fixture()
        with self.assertRaisesRegex(ValueError, 'staged candidate flag missing'):
            gate.audit_report(report)
        cell = gate.audit_report(report, historical=True)[('16M', 'arrow', 'fresh')]
        self.assertIn('20 binding pairs', cell['missing'])
        self.assertEqual(len(cell['binding']['stock']['bonferroni_95pct_ci']), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'archive.json'
            path.write_text(json.dumps(report))
            result = gate.evaluate([], [path])
        self.assertEqual(result['invalid_reports'], [])
        self.assertFalse(result['release_qualified'])
        self.assertEqual([c['status'] for c in result['cells']], ['incomplete', 'incomplete', 'withheld', 'withheld'])
        self.assertTrue(result['historical'])

    def test_excluded_baseline_and_complete_matched_blocks(self):
        r = self.staged_311()
        cell = gate.audit_report(r)[('16M', 'arrow', 'fresh')]
        self.assertNotIn('baseline', cell['binding'])
        self.assertEqual(cell['missing'], ['20 binding pairs'])
        with self.subTest('missing matched arm'), self.assertRaisesRegex(ValueError, 'incomplete paired'):
            gate.audit_report(dict(r, trials=r['trials'][:-1]))
        with self.subTest('duplicate arm'), self.assertRaisesRegex(ValueError, 'duplicate trial'):
            gate.audit_report(dict(r, trials=r['trials'] + r['trials'][:1]))
        with self.subTest('manufactured exclusion'), self.assertRaisesRegex(ValueError, 'dependency exclusion'):
            r['source']['baseline']['unavailable'] = 'skipped'
            gate.audit_report(r)

    def test_reject_corrupt_frozen_evidence(self):
        for kind, message in [('oracle', 'result digest'), ('budget', 'budget'), ('layout', 'layout'),
                              ('counters', 'attributed counters'), ('threshold', 'threshold'), ('source', 'different candidate')]:
            r = self.fixture()
            t = next(t for t in r['trials'] if t['arm'] == 'candidate')
            if kind == 'oracle':
                t['result']['output_sha256'] = '0' * 64
            elif kind == 'budget':
                t['memory_budgets']['native_charged'].update(peak_bytes=1 << 37, within_limit=True)
            elif kind == 'layout':
                t['stages']['layouts'][0]['columns']['amount']['chunks'] = [1]
            elif kind == 'counters':
                t['relational_routes']['group_sum']['gpu_dispatches'] = 12345
            elif kind == 'threshold':
                t['after']['min_rows']['frame_filter'] = 0
            else:
                r['source']['no-left-join']['library_sha256'] = '0' * 64
            with self.subTest(kind), self.assertRaisesRegex(ValueError, message):
                gate.audit_report(r, historical=True)

    def test_paired_median_and_nearest_rank_p95(self):
        stock = np.arange(1., 21.)
        for ratio, status in [(1., 'passed'), (1.25, 'failed')]:
            actual = gate.control_effect(stock, stock * ratio)
            self.assertEqual(actual['status'], status)
            self.assertAlmostEqual(actual['median_upper_95'], ratio)
            self.assertAlmostEqual(actual['p95_upper_95'], ratio)
        candidate = stock.copy()
        candidate[-1] = 200
        result = gate.control_effect(stock, candidate)
        self.assertEqual(result['p95_candidate_over_stock'], 1.)
        self.assertGreater(result['p95_upper_95'], 1.1)
        self.assertEqual(gate.control_effect(stock[:2], stock[:2])['status'], 'insufficient_pairs')
        self.assertEqual(gate.control_effect(stock[:2], 2*stock[:2])['status'], 'failed_screen')

    def test_candidate_identity_and_overlapping_blocks(self):
        r = self.staged_311()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'staged.json'
            path.write_text(json.dumps(r))
            result = gate.evaluate([path, path])
            self.assertIn('overlapping experiments', result['invalid_reports'][0])
            wrong = {k: r['source']['candidate'][k] for k in gate.R4_SOURCE_KEYS}
            wrong['pyproject_sha256'] = 'f' * 64
            self.assertIn('supplied policy source', gate.evaluate([path], expected_source=wrong)['invalid_reports'][0])

    def test_supplied_host_requires_explicit_policy_and_own_cutoffs(self):
        # Deliberately synthetic local record to exercise the reader only.
        r = self.staged_311()
        r['chip'], r['python'] = 'Apple M1 Ultra', '3.13.11'
        with self.assertRaisesRegex(ValueError, 'withheld'):
            gate.audit_report(r)
        cutoffs = gate.LEGACY_MIN_ROWS | gate.PILOT_MIN_ROWS | {'take': 1234567, 'left_join': 200000}
        cell = {'chip': r['chip'], 'pandas': '3.1.1', 'python': '3.13.11', 'runners': gate.RUNNERS,
                'source': {k: r['source']['candidate'][k] for k in gate.R4_SOURCE_KEYS}, 'min_rows': cutoffs,
                'baseline': 'version_excluded', 'r0_sha256': 'a' * 64}
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'policy.json'
            def policy(entry):
                p.write_text(json.dumps({'manifest_sha256': gate.digest(gate.MANIFEST), 'cells': [entry]}))
                return gate.read_policy(p)
            with self.assertRaisesRegex(ValueError, 'seven measured'):
                policy(dict(cell, min_rows=gate.PILOT_MIN_ROWS))
            with self.assertRaisesRegex(ValueError, 'Python'):
                policy(dict(cell, python='3.13.3'))
            with self.assertRaisesRegex(ValueError, 'baseline decision'):
                policy(dict(cell, baseline='eligible'))
            with self.assertRaisesRegex(ValueError, 'published R0 record'):
                policy(dict(cell, chip=gate.M4, python='3.13.3', pandas='3.0.5', baseline='oracle_failed'))
            params = policy(cell)
            with self.assertRaisesRegex(ValueError, 'threshold'):
                gate.audit_report(r, policy=params)
            for row in r['trials']:
                if row['after']:
                    row['after']['min_rows'] = cutoffs
            self.assertIn(('16M', 'arrow', 'fresh'), gate.audit_report(r, policy=params))
            raw = Path(folder) / 'synthetic.json'
            raw.write_text(json.dumps(r))
            judged = gate.evaluate([raw], policy=params)
            self.assertEqual(judged['invalid_reports'], [])
            self.assertEqual(judged['cells'][-1]['status'], 'incomplete')
            self.assertFalse(judged['full_performance_gate_pass'])

    def test_full_matrix_admits_a_review_only_when_all_evidence_passes(self):
        # Run the actual per-cell judge over a synthetic full coverage matrix.
        binding, controls, diagnostics = gate.required_cases()
        proof = {k: {'pairs': 20, 'failures': [], 'missing': []} for k in binding}
        proof.update({k: {'pairs': 20, 'control': {'status': 'passed'}} for k in controls})
        proof.update({k: {} for k in diagnostics})
        proof[('64M', 'arrow', 'resident')] = {}
        passing = gate.judge(proof, [])
        cells = [{'chip': host, 'pandas': pandas, **passing} for host, pandas in gate.TARGETS]
        result = gate.performance_decision(cells, [])
        self.assertTrue(result['full_performance_gate_pass'])
        self.assertIsNone(result['release_qualified'])
        self.assertEqual(result['release_status'], 'eligible_for_human_release_review')
        self.assertFalse(gate.performance_decision(cells[:-1], [])['full_performance_gate_pass'])
        self.assertFalse(gate.performance_decision(cells, ['a rejected input'])['full_performance_gate_pass'])
        proof.pop(next(iter(controls)))
        cells[0].update(gate.judge(proof, []))
        self.assertFalse(gate.performance_decision(cells, [])['full_performance_gate_pass'])

    def test_predeclared_baseline_oracle_changes_family(self):
        key = ('Apple M1 Ultra', '3.0.5')
        self.assertEqual(gate.family_size(gate.DEFAULT_POLICY), 12)
        self.assertEqual(gate.family_size({**gate.DEFAULT_POLICY, key: {'baseline': 'oracle_failed'}}), 10)
        r = self.fixture()
        r['source'].pop('baseline')
        r['requested']['arms'].remove('baseline')
        r['trials'] = [t for t in r['trials'] if t['arm'] != 'baseline']
        key = gate.M4, '3.0.5'
        for state in ('oracle_failed', 'unknown'):
            policy = dict(gate.DEFAULT_POLICY)
            policy[key] = dict(policy[key], baseline=state)
            evidence = gate.audit_report(r, historical=True, policy=policy)[('16M', 'arrow', 'fresh')]
            self.assertEqual('frozen R0 shipped-baseline oracle decision' in evidence['missing'], state == 'unknown')


if __name__ == '__main__':
    unittest.main()
