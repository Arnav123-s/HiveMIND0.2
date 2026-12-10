"""Regression checks for sealed boundary-matched readings and separate menu effects."""
import json
from pathlib import Path

from training.fractal import round11_matched_ablation as experiment
from training.fractal import round11_matched_decoder as component
from training.fractal import round11_stream as wire, round11_sequential as sequential


REPORT = Path(experiment.REPORT_DIR) / "fractal_round11_boundary_matched_ablation.json"


def test_fixed_sealed_boundary_ablation_both_contracts():
    result = experiment.measure(fixed_only=True)
    for key, before, after, boundary, physical in (
            ("reading_1_original_boundary_matched", 2528, 3423, 309, (2544,3432)),
            ("reading_2_improved_boundary_matched", 2460, 3349, 240, (2472,3360))):
        r = result[key]
        a,b = r['context_on'],r['context_off']
        assert a['record_bits']==before and b['record_bits']==after
        assert r['matched_indexed_gain_bits']==after-before
        assert r['boundary_component_assertions_passed']==32
        assert a['charge']['jagged']['boundary_attributed_bits']==b['charge']['jagged']['boundary_attributed_bits']==boundary
        assert a['charge']['jagged']['boundary_ideal_bits']==b['charge']['jagged']['boundary_ideal_bits']
        assert a['indexed']['scales']==b['indexed']['scales']==160
        assert a['sequential']['bits']==physical[0] and b['sequential']['bits']==physical[1]
        assert bytes.fromhex(a['sequential']['hex'])[0:1]==sequential.HEADER
        assert bytes.fromhex(b['sequential']['hex'])[0:1]==sequential.SINGLE_HEADER
        assert b['interior_counts_zero_one'][0]==[2974,626]
        assert all(p==[0,0] for p in b['interior_counts_zero_one'][1:])
        assert all(row['boundary_component_identical'] for row in r['rows'])
        assert sum(row['gain_bits'] for row in r['rows'])==after-before
        for i, row in enumerate(r['rows']):
            assert row['slot']==i
            if row['family']=='parity':assert row['gain_bits']==0
        assert r['per_record_interval']['resamples']==256
        assert r['per_record_interval']['count']==16
    assert abs(result['reading_1_original_boundary_matched']['matched_ideal_interior_gain_bits']-
               result['reading_2_improved_boundary_matched']['matched_ideal_interior_gain_bits'])<1e-9


def test_committed_receipt_fixed_and_optimized_wires_replay():
    report=json.loads(REPORT.read_text());fixed=experiment.measure(fixed_only=True)
    for k,v in fixed.items():assert v==report[k]
    stream,_,_,_,_=experiment.load_seals()
    for boundary,arm in report['allocator_consequences_not_selected_boundary_matched'].items():
        for name,force in [('context_on',False),('context_off',True)]:
            item=arm[name]
            for kind in ('full','budget'):
                spec=item['indexed'][kind]
                data=bytes.fromhex(spec['accounting']['hex'])
                d=wire.decode_stream(data,force_single=force)
                assert wire.encode_stream([r.record for r in d.records],d.tables)==data
                assert d.accounting==spec['accounting']
                e=wire.evaluate(d,stream)
                assert e['exact_pattern_scales']==spec['exact_pattern_scales']
                assert e['actual_complete_scales']==spec['actual_complete_scales']
                assert e['patterns']==spec['patterns']
                if kind=='full':assert all(r.grid==g for r,(_,g) in zip(d.records,stream))
                else:assert d.accounting['indexed_bits']<=report['budget_bits']
            s=item['sequential'];raw=bytes.fromhex(s['hex'])
            independent=component.decode_sequential(raw)
            assert independent['physical_bits']==s['bits']
            native=sequential.decode_stream(raw)
            assert [r.grid for r in native.records]==[g for _,g in stream]
            assert sequential.encode_stream([r.record for r in native.records],force_single=force)==raw
        assert arm['context_on']['indexed']['full']['exact_pattern_scales']==160
        assert arm['context_off']['indexed']['full']['exact_pattern_scales']==160
        assert arm['context_off']['indexed']['budget']['exact_pattern_scales']==147
        assert sum(r['gain_bits'] for r in arm['full_record_gains'])==arm['full_indexed_gain_bits']
    original=report['allocator_consequences_not_selected_boundary_matched']['original']
    improved=report['allocator_consequences_not_selected_boundary_matched']['improved']
    assert original['full_indexed_gain_bits']==779
    assert improved['full_indexed_gain_bits']==819
    assert improved['context_off']['indexed']['full']['accounting']['indexed_bits']==3279
