"""Mandatory data-only pre-flight. No Torch import, no model training."""
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from . import data, gates, separation

ROOT=data.HERE.parents[1]
PRESET=data.HERE/'core_k11b_preset.json'


def fingerprint():
    paths=sorted((data.HERE/'k11b').glob('*.py'))+[PRESET,ROOT/'tests/test_core_k11b_preflight.py',ROOT/'tests/test_core_k11b_reconcile.py',data.HERE/'micro_lab.py',data.HERE/'core_k1.py',data.HERE/'core_k1_manifest.json',data.HERE/'CORE_K1.md',data.HERE/'core_k11_pin_corpus.py',data.HERE/'K12_V5_K11B.md',data.HERE/'core_k11_corpus_manifest.json',data.HERE/'core_k11_disjointness.json']
    hashes={str(p.relative_to(ROOT)):data.sha(p.read_bytes()) for p in paths}
    return data.sha(data.jbytes(hashes)),hashes


def run(archive,xml,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); receipt_path=out/'preflight.json'
    if receipt_path.exists(): raise ValueError('fresh preflight directory required')
    start=time.monotonic(); rec={'status':'FAIL','training_updates':0}
    try:
        data.verify_locked_files()
        code,files=fingerprint(); rec.update(code_fingerprint=code,code_sha256=files,preset_sha256=data.sha(PRESET.read_bytes()))
        env=dict(os.environ,K11B_ARCHIVE=str(Path(archive).resolve()),K11B_PACKAGE_XML=str(Path(xml).resolve()),PYTHONHASHSEED='0')
        command=[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_core_k11b_*.py','-v']
        p=subprocess.run(command,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
        (out/'preflight-tests.log').write_text(p.stdout); print(p.stdout,end='',flush=True)
        rec.update(unit_test_exit=p.returncode,unit_tests_sha256=data.sha(p.stdout.encode()))
        gates.require(p.returncode==0,'mandatory §4.3/corpus tests failed; no T4 training')
        fx=data.Fixture(archive,xml); data.write_json(out/'source-audit.json',fx.source_receipt())
        # Registered panels and all supervised contexts are checked before any model.
        counts={a:fx.audit(a+'_eval',fx.panel_offsets[a],fx.payloads(a+'_eval',fx.panel_offsets[a])) for a in ('A','B','D')}
        rec['audited_panel_prefix_targets']=counts
        sep=separation.run(fx); data.write_json(out/'D-separation.json',sep)
        gates.require(sep['status']==gates.PASS and sep['reference_match'],'§2.3 rerun disagrees with reference; preflight invalid, no T4 training')
        rec.update(status='PASS',archive_sha256=fx.source_receipt()['archive_sha256'],manifest_sha256=data.MANIFEST_SHA,
                   D_separation_sha256=data.sha((out/'D-separation.json').read_bytes()),D_separation_status=sep['status'])
    except Exception as exc:
        rec['error']=repr(exc); raise
    finally:
        rec['elapsed_s']=time.monotonic()-start; data.write_json(receipt_path,rec)
    print('MANDATORY K11b PREFLIGHT: PASS; no training performed',flush=True)
    return rec


def require_pass(path,archive,xml):
    """Internal profile/lifecycle entrypoints cannot run without accepted preflight."""
    path=Path(path); r=data.load_json(path)
    data.verify_locked_files()
    gates.require(r['status']=='PASS' and r['unit_test_exit']==0 and r['training_updates']==0,'no passing mandatory preflight')
    gates.require(r['code_fingerprint']==fingerprint()[0] and r['preset_sha256']==data.sha(PRESET.read_bytes()),'preflight code/preset drift')
    gates.require(data.sha(Path(archive).read_bytes())==r['archive_sha256'] and r['manifest_sha256']==data.MANIFEST_SHA,'preflight archive/manifest drift')
    gates.require(data.sha(Path(xml).read_bytes())==data.pin.XML_SHA256,'package metadata changed')
    gates.require(data.sha((path.parent/'preflight-tests.log').read_bytes())==r['unit_tests_sha256'],'preflight test log changed')
    s=path.parent/'D-separation.json'; gates.require(data.sha(s.read_bytes())==r['D_separation_sha256'] and data.load_json(s)['status']=='PASS','separation receipt changed')
    return r
