import json, pathlib, subprocess
root=pathlib.Path(__file__).resolve().parent
base='3dfea6b250ddceae01127f0c8f2e57677fbadfcb'
def git(*args):
    return subprocess.check_output(['git',*args]).decode().strip()
assert git('merge-base', 'HEAD', base)==base
assert not git('diff','--name-only',base,'HEAD','--','training/experiments/k20b','training/experiments/train.py','bench/cpu','tests')
print('K20b implementation, trainer, original tests and native engine unchanged from',base)
for path in ['.github/workflows/grow.yml','training/reports/retained-skills/work-order-cases.json']:
    assert not git('ls-tree','-r','--name-only',base,'--',path)
    print('Absent at base:',path)
def failures(log):
    return [s.split()[1] for s in log.splitlines() if s.startswith('ERROR tests/')]
baseline = failures(git('show',base+':results/k20b-learned-long-range/logs/pytest.log'))
actual = failures((root/'repo-tests.log').read_text())
assert actual==baseline and len(actual)==4
print('Collection errors match archived log:', *actual)
prior = json.loads(pathlib.Path('results/k20b-falsifier/receipts/pilot/falsifier.json').read_bytes())['body']
current = json.loads((root/'pilot.json').read_bytes())['body']
arms={a['arm']:a for w in current for a in w['arms']}
for lane in ['control','treatment']:
    a=prior[lane]
    b=arms[a['arm']]
    for key in ['initial','initial_head','initial_head_bits','panels','batches','rng','extra_rng','losses','b_c','a_after_a','a_after_b','final_head_bits','final_bits','ablation','clocks']:
        print(a['arm'], key, 'identical' if a[key]==b[key] else 'different')
