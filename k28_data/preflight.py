"""Small, isolated mechanical tests. These byte strings can never become D."""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import packet
from .assembly import Limits
from .common import (CELLS, CUTOFF, HERE, WEIGHTS, canonical, file_hash,
                     read, require, save)


def controls():
    # Deterministic codec test patterns, not source documents. The language
    # coordinates test byte accounting only. Test under the actual encoder.
    tokens = {
        'en': 'carpet trumpet peach beach furnace camera market trousers window lake '
              'banana science freedom flight windmill dog violet fork hotel answer '
              'bicycle astronomy cheese cloud chess glasses curtain narrow sugar painting '
              'green train comet railway school village ship knife island freezer',
        'es': 'elefante cine pino barco música tierra lámpara cama sol tormenta '
              'chocolate globo jardín teclado calle fruta casa torre marzo papel '
              'rey pan nube lluvia estadio nacimiento domingo agua reloj pared '
              'aceite sopa vecino saltar médico perro bosque parque cielo puerta',
        'zh': '月亮 火车 影子 鲸鱼 汽车 大桥 游泳 老虎 茶叶 森林 '
              '水杯 医院 书包 电影 羽毛 太阳 孩子 城市 耳朵 机场 '
              '时间 飞机 草地 星星 鱼肉 手机 公园 电脑 大象 风筝 '
              '小鸟 太阳镜 雪花 水果 铅笔 足球 鸭子 黄河 沙发 帽子',
    }
    vocab = {k: iter(v.split()) for k, v in tokens.items()}
    for share, lang in CELLS:
        for j in range(5):
            key = f'{share}/{lang}/{j}'
            length = 48 * WEIGHTS[lang]
            token = next(vocab[lang]).encode()
            raw = (token+b' ') * (length // (len(token)+1))
            raw += b'.' * (length - len(raw))
            yield dict(source_id='test', native_id=key, share=share, lang=lang,
                       first_pub_date=CUTOFF, family_keys=['test:'+key], raw=raw,
                       evidence=dict(test_pattern=True))


def run(encoder, provenance, catalog_digest):
    """Use the production control, allocation, pool, manifest and readback paths."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        canary = packet.canary(encoder)
        save(root/'canary.json', canary)
        limits = Limits(families=1, min_document=48, min_quarter=48)
        policy = read(HERE/'policy.json')
        sample = list(controls())
        # Keep auxiliary handling active in this test, even when the fresh
        # production build declares no dictionaries or replay.
        policy['auxiliary'] = {name: [['test', sample[i*5]['native_id']]]
                               for i, name in enumerate(policy['auxiliary'])}
        policy['explanation'] = 'isolated fixture only'
        policy['family_links'], policy['excluded_keys'] = [], []
        sources = {'test': dict(published_before=CUTOFF, scope='codec test only')}
        save(root/'policy.json', policy)
        save(root/'catalog.json', dict(fixture=True, tested_catalog_sha256=catalog_digest))
        save(root/'sources.jsonl', sources)
        with (root/'exclusions.jsonl').open('w', encoding='utf8') as log:
            counts = packet.assemble(root, sample, sources, policy, encoder,
                                     lambda r: log.write(canonical(r)), limits)
        packet.finalize(root, {**provenance, 'mode': 'isolated fixture'})
        packet.verify(root, limits)
        summary = dict(scope='offline preflight, no corpus overlap claim',
                       catalog_sha256=catalog_digest, limits=vars(limits), counts=counts,
                       roots=read(root/'return.json'), inventory_sha256=file_hash(root/'SHA256.json'),
                       canary=canary, fixture_overlap=read(root/'overlap.json'),
                       coverage=read(root/'coverage.json')['comparison_documents'])
        # Negative control: even one bit of damage must invalidate readback.
        raw = next((root/'D_dev').glob('*.utf8'))
        raw.write_bytes(raw.read_bytes() + b'!')
        try:
            packet.verify(root, limits)
        except ValueError as err:
            require('manifest does not match' in str(err), 'unexpected verifier failure')
            summary['tamper_rejected'] = True
        else:
            raise RuntimeError('undetected mutation')
        return summary
