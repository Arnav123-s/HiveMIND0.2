"""Small acceptance fixtures for independent diagnostic ledger checks."""
import unittest

from training.experiments import o4_diagnostic_verify as v


class DiagnosticFixtures(unittest.TestCase):
    def test_offsupport_sham_excludes_all_support_and_matches_directions(self):
        packed=bytearray(v.N_BITS//8)
        # One of two support switches and one off-support switch currently 1.
        packed[0] = 0b101
        layers=v.capacities(packed,(0,1),b'\0\1')
        p=layers[0]
        self.assertEqual((p['up'],p['down'],p['outside_S_one']), (1,1,1))
        self.assertEqual(p['outside_S_zero'],v.OFFSETS[1]-3)
        self.assertTrue(p['realized_feasible'])

    def test_partial_singles_cannot_establish_B_or_C(self):
        row=dict(m=2,attribution=dict(**{'class':'UNRESOLVED'},singles_total=2,singles_tested=1,
                                      exhaustive_singles=False,single_break_witnessed=False,
                                      no_single_break_proven=False,joint_preserves_target=False,
                                      joint_breaks=True,nonmonotone_A_with_joint_preserved=False))
        v.check_attribution(row,{})
        row['attribution']['class']='B'
        with self.assertRaisesRegex(ValueError,'class inconsistent'):
            v.check_attribution(row,{})

    def test_MC_zero_is_not_proven(self):
        r=7; seed=831177; event_id='add-1:1:0'; limits=dict(exact_r_max=6,mc_draws=2)
        rng=v.stable_rng(seed,event_id,'chance-iid-mask')
        outcomes=[dict(mask=str(rng.getrandbits(r)),recovered=False,prediction='wrong') for _ in range(2)]
        endpoint=dict(recovered=False,prediction='wrong')
        chance=dict(r=r,assignment_space=str(1<<r),method='iid_uniform_mc',tested=2,hits=0,planned=2,
                    complete=True,assignments=outcomes,endpoints={'0':endpoint,'127':endpoint},
                    proven_zero=False,q_exact=None,q_mc=0.0,zero_mc_one_sided_95_upper=1-.05**.5)
        row=dict(r=r,id=event_id,chance=chance)
        v.check_chance(row,seed,limits)
        chance['proven_zero']=True
        with self.assertRaisesRegex(ValueError,'sampled zero called proof'):
            v.check_chance(row,seed,limits)


if __name__=='__main__':
    unittest.main()
