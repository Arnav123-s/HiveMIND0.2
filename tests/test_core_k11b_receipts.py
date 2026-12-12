"""File-based RECONCILE regressions for the archived K11b selection."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from training.experiments.k11b import data, gates, run
if __package__:
    from .test_core_k11b_reconcile import mock_child
    from .test_core_k11b_selection import ORIGINAL
else:
    from test_core_k11b_reconcile import mock_child
    from test_core_k11b_selection import ORIGINAL


# Envelope, binary and block orders from 48905487138-20261212T012420Z/cpu-blocks.json.
# Use synthetic lifecycles so the fixture needs neither a runner nor a network fetch.
CPU_BINARY = '6a6146bb14d45d0baa65b3b7fa19ebb44475d5229015f990cc55287f71b87f83'
ORDERS = ('NRCP', 'PCRN', 'RPCN', 'NCPR', 'CNPR', 'RPNC')


class ArchivedReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.selection, self.digest = run.check_selection(ORIGINAL)
        data.write_json(self.root/'selection.json', self.selection)
        for seed in (101, 202, 303):
            plan = dict(seed=seed, ordinary_tape_hash=str(seed),
                        bank_hashes={a: f'{seed}-{a}' for a in 'NRCP'},
                        draw_tape_hashes={a: '' if a == 'N' else str(seed) for a in 'NRCP'})
            data.write_json(self.root/'seeds'/str(seed)/'reference-plan.json', plan)

    def blocks(self, seed, binary, orders):
        env = dict(runner_environment='github-hosted', os='Linux', vcpu=4, ram_bytes=16464277504,
                   image='ubuntu24', image_version='20261129.29.1', cpu_model='mock', binary=binary,
                   thread_settings=dict(OMP=4, MKL=4, interop=1, torch=4), job_id='j', boot_id='b', runner_id='r')
        envfile = self.root/'environment.json'
        data.write_json(envfile, env)
        blocks = []
        for i, order in enumerate(orders, 1):
            rows = []
            for arm in order:
                dest = self.root/str(seed)/f'block-{i}'/arm
                process = mock_child(['cpu-child', '--seed', seed, '--arm', arm, '--dim', self.selection['dim'],
                                      '--environment', envfile, '--out', dest], None, device='cpu', ram_stop=True)
                row = data.load_json(dest/'cpu-arm.json')
                row.update(process_tree=process, memory_peak_verified=True, peak_host_bytes=process['peak_tree_sampled_bytes'])
                rows.append(row)
            blocks.append(dict(block=i, seed=seed, order=order, complete=True, target_class_verified=True,
                               environment=env, selection_sha256=self.digest, lifecycles=rows))
        return blocks

    def bundle(self):
        seeds = {str(seed): dict(blocks=self.blocks(seed, CPU_BINARY, ORDERS), cost={}, failures=[],
                                 overruns=[], reduction={}) for seed in (101, 202, 303)}
        return dict(binary=CPU_BINARY, schema='k11b-cpu-v2', seeds=seeds, selection_sha256=self.digest)

    def reconcile(self, receipt):
        path = self.root/'cpu-blocks.json'
        data.write_json(path, receipt)
        with contextlib.redirect_stdout(io.StringIO()):
            return run.reduce_run(self.root, path)['details']

    def test_published_v2_layout_reduces_each_seed(self):
        details = self.reconcile(self.bundle())
        for seed in (101, 202, 303):
            timing = details[seed]['CPU_timing']
            self.assertEqual(timing['scope_seed'], seed)
            self.assertEqual([b['order'] for b in timing['blocks']], list(ORDERS))
            self.assertEqual(timing['invalid'], [])
            for arm in 'NRCP':
                self.assertEqual(details[seed]['CPU_resources'][arm]['wall'], gates.PASS)

    def test_wrong_bundle_selection_rejected_before_reduction(self):
        receipt = self.bundle()
        receipt['selection_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'CPU receipt belongs to another selection'):
            self.reconcile(receipt)
        self.assertFalse((self.root/'verdict.json').exists())

    def test_legacy_top_level_blocks_only_cover_seed_101_nrc(self):
        blocks = self.blocks(101, self.selection['code_fingerprint'], gates.CPU_ORDERS)
        details = self.reconcile(dict(seed=101, selection_sha256=self.digest, blocks=blocks,
                                      overruns=[], failures=[], resources={}, reduction={}))
        self.assertEqual(len(details[101]['CPU_timing']['blocks']), 6)
        for arm in 'NRC':
            self.assertEqual(details[101]['CPU_resources'][arm]['wall'], gates.PASS)
        self.assertEqual(details[101]['CPU_resources']['P'], gates.resource_defaults()['P'])
        for seed in (202, 303):
            self.assertEqual(details[seed]['CPU_resources'], gates.resource_defaults())


class NotebookPins(unittest.TestCase):
    def test_reconcile_uses_publishing_revision_and_preserves_t4(self):
        notebook = data.load_json(data.HERE/'core_k11b_colab.ipynb')
        code = ''.join(line for cell in notebook['cells'] if cell['cell_type'] == 'code'
                       for line in cell['source'])
        self.assertIn('T4_PIN = "1acea19856e23051f1d2cdc22fe042702e8acf35"', code)
        self.assertIn('REDUCER_PIN = "c84c51e509441422e4fa411aa39174e7d500a59b"', code)
        self.assertIn('PIN = REDUCER_PIN if MODE=="RECONCILE" else T4_PIN', code)
