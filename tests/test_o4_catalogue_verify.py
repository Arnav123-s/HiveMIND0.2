"""Hand-constructed structural fixtures for the independent census verifier."""
import base64
import collections
import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest

from training.experiments import o4_catalogue_verify as v


def b64(b):
    return base64.b64encode(b).decode('ascii')


def fixture(root, tamper=None):
    p = Path(root)/'add-1'
    (p/'checkpoints').mkdir(parents=True)
    panel = [['1+2', '3'], ['1+3', '4'], ['1+4', '5']]
    # Three simultaneous births at step 1 would select index 0, but index 2
    # starts correct, so no observed fixing commit exists for that case.
    # Index 0 loses while one bit has reverted; then rebirth with empty delta.
    # Index 1 never loses. Last-step loss lacks next-commit horizon.
    correctness = [(False, False, True), (True, True, True),
                   (False, True, True), (True, True, False), (False, True, False)]
    coordinates = [None, [0, 1], [1], [], []]
    primary = [None, 0, None, 0, None]
    records = []
    for step, right in enumerate(correctness):
        row = dict(step=step, correct=right, prediction_hex=[
            (ans if ok else 'z').encode('ascii').hex()
            for (_, ans), ok in zip(panel, right)], primary_target=primary[step],
            state_digest='1'*64, python_rng_digest='2'*64, batch_digest='3'*64)
        if step == 0:
            row['initial_bits_b64'] = b64(bytes(v.N_BITS//8))
        else:
            row['changes_b64'] = b64(struct.pack('<'+'I'*len(coordinates[step]), *coordinates[step]))
        records.append(row)
    if tamper is not None:
        tamper(records)
    with gzip.open(p/'steps.jsonl.gz', 'wt') as f:
        for row in records:
            f.write(json.dumps(row)+'\n')
    for name in ('0000.pt', '0004.pt'):
        (p/'checkpoints'/name).write_text('synthetic checkpoint fixture')
    (p/'native_endpoint.pt').write_text('synthetic native endpoint fixture')
    m = dict(panel=panel, names=v.NAMES, shapes=v.SHAPES, task='add', seed=1,
             gamma=.98, native_endpoint_equal=True, checkpoints={
                 n:v.sha256(p/'checkpoints'/n) for n in ('0000.pt', '0004.pt')},
             native_endpoint_sha256=v.sha256(p/'native_endpoint.pt'),
             steps_sha256=v.sha256(p/'steps.jsonl.gz'), observed_flips=3,
             native_result={'total_flip_count':3}, counts={'all_births':3, 'primary_births':2})
    (p/'trajectory.json').write_text(json.dumps(m))


class IndependentVerifierFixtures(unittest.TestCase):
    def test_first_loss_rebirth_censor_and_cap(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t)
            events, receipt = v.replay_trajectory(Path(t),'add',1,collections.Counter({1:4}),4)
            self.assertEqual(len(events),3)
            self.assertEqual([(e['fix_step'],e['target_index'],e['loss_step'],e['r'],
                               e['horizon_available'],e['admitted']) for e in events], [
                   (1,0,2,1,True,False), (1,1,None,None,False,False),
                   (3,0,4,0,False,True)])
            self.assertEqual(receipt['all_fix_births'],3)
            self.assertEqual(receipt['all_never_lost_censored'],1)
            self.assertEqual(receipt['admitted_complete_r_zero'],1)
            self.assertEqual(receipt['all_birth_empty_delta'],1)

    def test_wrong_primary_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t, lambda r:r[1].update(primary_target=1))
            with self.assertRaisesRegex(ValueError, 'prospective primary'):
                v.replay_trajectory(Path(t),'add',1,collections.Counter(),4)

    def test_duplicate_delta_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t, lambda r:r[1].update(changes_b64=b64(struct.pack('<II',0,0))))
            with self.assertRaisesRegex(ValueError, 'duplicate or out-of-bounds'):
                v.replay_trajectory(Path(t),'add',1,collections.Counter(),4)

    def test_bitmatch_is_not_behavioral_match(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t, lambda r:r[2]['prediction_hex'].__setitem__(0,'33'))
            with self.assertRaisesRegex(ValueError, 'prediction/correctness mismatch'):
                v.replay_trajectory(Path(t),'add',1,collections.Counter(),4)

    def test_released_mode_is_explicit(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t)
            folder = Path(t)/'add-1'
            (folder/'native_endpoint.pt').unlink()
            for checkpoint in (folder/'checkpoints').iterdir():
                checkpoint.unlink()
            with self.assertRaisesRegex(ValueError, 'checkpoint catalogue mismatch'):
                v.replay_trajectory(Path(t),'add',1,collections.Counter(),4)
            _, report = v.replay_trajectory(Path(t),'add',1,collections.Counter(),4,released=True)
            self.assertEqual(report['checkpoint_files_verified'],0)
            self.assertEqual(report['checkpoint_files_expected'],3)

    def test_checkpoint_hash_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            fixture(t)
            (Path(t)/'add-1'/'checkpoints'/'0004.pt').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                v.replay_trajectory(Path(t),'add',1,collections.Counter(),4)


if __name__ == '__main__':
    unittest.main()
