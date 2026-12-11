"""Data-only K11 registration. Verify a pinned NLTK Gutenberg archive.

No model import or update. Raw members, assignment, and source hashes are
immutable. The 8-byte-context audit is a reference to the old v2 window rule,
not a sampling schedule or a decision about the pending spec amendment.
"""
import argparse
import hashlib
import io
import itertools
import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_URL = 'https://raw.githubusercontent.com/nltk/nltk_data/'
REVISION = '550b6625bcef1f2abff2ff770a5a0d272c9c6b2a'
ARCHIVE_PATH = 'packages/corpora/gutenberg.zip'
XML_PATH = 'packages/corpora/gutenberg.xml'
ARCHIVE_SHA256 = '2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611'
ARCHIVE_GIT_BLOB = 'f99e4d857456daefc5ae075d10bdde5f57083a9c'
XML_SHA256 = 'c55ce954c5651299558f4419551844424b79b2d0074f3b9faf102e317ce4e3c9'
XML_GIT_BLOB = '439c04f96d082ea50308dbde1fbb1292aefc3434'
MANIFEST_FILENAME = 'core_k11_corpus_manifest.json'
CERTIFICATE_FILENAME = 'core_k11_disjointness.json'
REFERENCE_CONTEXT = 8
PANEL_SPANS = 32
PANEL_TARGETS = 1024
# Enough last-eighth space for 32 disjoint target spans and their contexts.
MIN_DOCUMENT_BYTES = 8 * PANEL_SPANS * (PANEL_TARGETS + REFERENCE_CONTEXT)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def strictly_utf8(data):
    try:
        data.decode('utf-8', errors='strict')
    except UnicodeDecodeError:
        return False
    return True


def source_receipt(path, data, expected_sha, expected_blob):
    require(sha256(data) == expected_sha, f'{path}: archive/package SHA-256 mismatch')
    require(git_blob_sha1(data) == expected_blob, f'{path}: Git blob mismatch')
    return {'repository_path': path, 'url': f'{BASE_URL}{REVISION}/{path}',
            'sha256': expected_sha, 'git_blob_sha1': expected_blob, 'bytes': len(data)}


def train_cut(n):
    return (7 * n) // 8


def intersect_bytes(x, y):
    """Length of the intersection between two half-open intervals."""
    return max(0, min(x[1], y[1]) - max(x[0], y[0]))


def panel_spans(n, context=REFERENCE_CONTEXT, count=PANEL_SPANS, targets=PANEL_TARGETS):
    """Disjoint, evenly spaced, context-inclusive footprints in held-out tail.

    All offsets are half-open and stream-local. Each target at offset t uses
    raw bytes [t-context,t) and its true next byte at t. No train-tail crossing.
    """
    cut = train_cut(n)
    footprint = context + targets
    require(count >= 2 and context > 0 and targets > 0 and n - cut >= count * footprint,
            'insufficient held-out tail for nonoverlapping spans')
    starts = [cut + (j * (n - cut - footprint)) // (count - 1) for j in range(count)]
    spans = []
    end = cut
    for base in starts:
        stop = base + footprint
        require(end <= base and stop <= n, 'overlapping/out-of-tail panel footprint')
        spans.append({'context_range': [base, base + context],
                      'target_range': [base + context, stop],
                      'footprint': [base, stop]})
        end = stop
    return spans


def raw_payloads(data, context):
    """Exact fixed-width byte strings, never hashes for equality."""
    return {data[start:start + context + 1] for start in range(max(0, len(data) - context))}


def background_eligibility(a, b, d, context=REFERENCE_CONTEXT):
    """Reference view of D offset eligibility, NOT any training/draw schedule.

    Exclude exact context-target duplicates against *all* within-stream A/B
    windows, including cut-crossing windows (a strict superset of any legal
    A/B train/eval windows). D candidates stay entirely in D's train prefix.
    Return the ascending admissible start offsets and the exact audit receipt.
    """
    require(context > 0, 'context must be positive')
    a_set, b_set = raw_payloads(a, context), raw_payloads(b, context)
    ab = a_set | b_set
    end = train_cut(len(d))
    raw_d_set, eligible_set = set(), set()
    eligible = []
    excluded = 0
    offsets_hash = hashlib.sha256()
    payload_hash = hashlib.sha256()
    for i in range(max(0, end - context)):
        w = d[i:i + context + 1]
        raw_d_set.add(w)
        if w in ab:
            excluded += 1
            continue
        eligible.append(i)
        eligible_set.add(w)
        offsets_hash.update(struct.pack('<Q', i))
        payload_hash.update(w)
    overlap = len(eligible_set & ab)
    require(overlap == 0, 'eligible D payload overlaps A/B')
    require(len(eligible) + excluded == max(0, end - context), 'candidate accounting mismatch')
    receipt = {
        'context_bytes': context, 'payload_bytes': context + 1,
        'scope': 'All raw within-stream A/B windows; no window crosses the A/B seam. This is stronger than any legal old-v2 scheduled A/B train/eval subset.',
        'A_all_distinct_payloads': len(a_set), 'B_all_distinct_payloads': len(b_set),
        'A_B_shared_distinct_payloads': len(a_set & b_set),
        'A_B_union_distinct_payloads': len(ab),
        'D_raw_train_candidate_occurrences': max(0, end - context),
        'D_raw_train_distinct_payloads': len(raw_d_set),
        'D_raw_distinct_payloads_shared_with_A_or_B': len(raw_d_set & ab),
        'D_excluded_occurrences_exact_duplicate': excluded,
        'D_eligible_occurrences': len(eligible), 'D_eligible_distinct_payloads': len(eligible_set),
        'D_eligible_distinct_payloads_shared_with_A_or_B': overlap,
        'D_eligible_offset_tape': {'encoding': 'ascending start offsets in D, unsigned little-endian uint64, no delimiter',
                                  'count': len(eligible), 'sha256': offsets_hash.hexdigest()},
        'D_eligible_payload_tape': {'encoding': f'concatenated {context+1}-byte raw context-target payloads in ascending eligible-offset order',
                                    'sha256': payload_hash.hexdigest()},
        'raw_shard_modified': False, 'training_or_sampling_run': False,
        'rule': 'For old-v2 8-byte reset-local contexts and exact next-byte label, use only eligible D offsets if the amended specification retains the D nonduplicate rule. Uniform sampling over eligible occurrences would satisfy it for any seeds; no occurrence schedule is selected here.',
        'warning': 'Shared natural payloads at different byte occurrences are not source overlap. Raw A/B/D payload sets are NOT pairwise disjoint. Exact D exclusions may alter its sampling distribution; re-evaluate under the amended spec. If context/target serialization changes, recompute this audit.'
    }
    return eligible, receipt


def role_record(member, start, stop, full_data, combined_range):
    selected = full_data[start:stop]
    n = len(selected)
    require(n == stop - start and strictly_utf8(selected), 'invalid or non-UTF8 selected stream')
    cut = train_cut(n)
    return {'shard_id': member['shard_id'], 'upstream_document_sha256': member['sha256'],
            'document_bytes': member['bytes'], 'member_range': [start, stop],
            'stream_bytes': n, 'stream_sha256': sha256(selected),
            'combined_AB_range': combined_range, 'train_range_stream_local': [0, cut],
            'heldout_reserve_range_stream_local': [cut, n]}


def register(archive_data, xml_data):
    archive = source_receipt(ARCHIVE_PATH, archive_data, ARCHIVE_SHA256, ARCHIVE_GIT_BLOB)
    xml = source_receipt(XML_PATH, xml_data, XML_SHA256, XML_GIT_BLOB)
    package = ET.fromstring(xml_data)
    require(package.get('id') == 'gutenberg' and package.get('license') == 'public domain',
            'unexpected upstream package metadata')
    texts = {}
    members = []
    with zipfile.ZipFile(io.BytesIO(archive_data)) as z:
        names = [entry.filename for entry in z.infolist()]
        require(len(names) == len(set(names)), 'duplicate ZIP member identifiers')
        require(z.testzip() is None, 'ZIP CRC/integrity failure')
        readme = z.read('gutenberg/README')
        for zip_index, entry in enumerate(z.infolist()):
            if entry.is_dir() or not entry.filename.startswith('gutenberg/') or not entry.filename.endswith('.txt'):
                continue
            data = z.read(entry)
            utf8 = strictly_utf8(data)
            eligible = utf8 and len(data) >= MIN_DOCUMENT_BYTES
            member = {'shard_id': entry.filename, 'zip_member_index': zip_index,
                      'document_manifest_index': len(members), 'bytes': len(data),
                      'sha256': sha256(data), 'zip_crc32_hex': f'{entry.CRC:08x}',
                      'strict_utf8': utf8, 'structurally_eligible': eligible}
            members.append(member)
            texts[entry.filename] = data
    require(len(members) == 18, 'unexpected text member inventory')
    eligible = [m for m in members if m['structurally_eligible']]
    require(len(eligible) >= 3, 'not enough separate eligible documents')
    a_doc, b_doc, d_doc = eligible[:3]  # ZIP order, before any window overlap check.
    a_full, b_full, d_full = (texts[m['shard_id']] for m in (a_doc, b_doc, d_doc))
    L = min(len(a_full), len(b_full))
    a, b, d = a_full[:L], b_full[:L], d_full
    streams = {'A': a, 'B': b, 'D': d}
    roles = {'A': role_record(a_doc, 0, L, a_full, [0, L]),
             'B': role_record(b_doc, 0, L, b_full, [L, 2 * L]),
             'D': role_record(d_doc, 0, len(d), d_full, None)}
    manifest = {
        'schema': 1, 'status': 'REGISTERED_SOURCE_ONLY_NO_TRAINING',
        'corpus': {'name': 'NLTK Project Gutenberg Selections', 'upstream_repository': 'https://github.com/nltk/nltk_data',
                   'revision': REVISION, 'revision_ref_at_registration': 'refs/heads/gh-pages',
                   'package_id': package.get('id'), 'package_name': package.get('name'),
                   'upstream_origin': package.get('webpage'), 'license_as_declared': package.get('license'),
                   'selected_text_language': 'English', 'archive': archive, 'package_metadata': xml,
                   'upstream_readme': {'member': 'gutenberg/README', 'bytes': len(readme), 'sha256': sha256(readme)}},
        'shard_definition': 'One original .txt ZIP member = one whole source document/shard. Manifest order is ZIP central-directory order, excluding directories and non-text README. This package has no official training split; unused source documents form the candidate training pool.',
        'shards_in_upstream_manifest_order': members,
        'serialization': 'Exact decompressed member bytes; selected members independently strict UTF-8. No normalization, tokenization, transcoding, synthetic labels, or appended delimiters. A+B is raw prefix concatenation with a mandatory reset seam.',
        'eligibility_and_assignment': {
            'minimum_document_bytes': MIN_DOCUMENT_BYTES,
            'structural_rule': f'.txt, strict UTF-8, at least {MIN_DOCUMENT_BYTES} bytes (room for old-v2 32 x 1,024 panels with 8 preceding context bytes and a last-eighth reserve); choose by ZIP order, not by observed training outcomes or payload conflict rates.',
            'A_B': 'The first two eligible document shards. For each take exactly its start-to-L raw bytes, where L is the smaller of the two full member lengths; concatenate A then B. Its midpoint coincides with the document boundary.',
            'D': 'First structurally eligible unused document shard after excluding BOTH A/B source documents; take full raw member. No unused suffix of A or B can be D.',
            'train_eval_split': 'For each registered stream of n bytes: train [0,floor(7*n/8)); held-out reserve [floor(7*n/8),n). Train/eval ranges include input context, not only target positions. Reference panel layout is audited separately.',
        },
        'roles': roles,
        'AB_source': {'bytes': 2 * L, 'sha256': sha256(a + b), 'midpoint': L, 'document_reset_offsets': [0, L],
                      'no_inserted_separator': True},
        'excluded_unused_AB_suffix': {'shard_id': a_doc['shard_id'], 'range_in_shard': [L, len(a_full)],
                                     'eligible_for_D': False},
        'training_logic_unchanged': True,
        'experiment_status': 'Wait for the amended spec; no optimizer update, scored result, model profiling, or ordinary/replay draw schedule.'
    }
    comparisons = []
    for left, right in itertools.combinations(('A', 'B', 'D'), 2):
        x, y = roles[left], roles[right]
        same_doc = x['shard_id'] == y['shard_id']
        overlap_bytes = intersect_bytes(x['member_range'], y['member_range']) if same_doc else 0
        different_member_bytes = texts[x['shard_id']] != texts[y['shard_id']]
        different_document_hash = x['upstream_document_sha256'] != y['upstream_document_sha256']
        require(not same_doc and different_member_bytes and different_document_hash and overlap_bytes == 0,
                'source-document overlap or duplicate')
        require(streams[left] != streams[right], 'identical assigned stream bytes')
        comparisons.append({'roles': [left, right], 'distinct_shard_document_ids': not same_doc,
                            'distinct_full_document_bytes': different_member_bytes,
                            'distinct_full_document_sha256': different_document_hash,
                            'distinct_assigned_stream_sha256': x['stream_sha256'] != y['stream_sha256'],
                            'source_byte_occurrence_intersection': overlap_bytes})
    require(all(row['distinct_assigned_stream_sha256'] for row in comparisons), 'assigned stream hash match')
    require(roles['A']['combined_AB_range'][1] == roles['B']['combined_AB_range'][0] == manifest['AB_source']['midpoint'],
            'A/B seam mismatch')

    layout = {}
    for role, stream in streams.items():
        n = len(stream)
        cut = train_cut(n)
        spans = panel_spans(n)
        target_count = sum(s['target_range'][1] - s['target_range'][0] for s in spans)
        min_context_offset = min(s['footprint'][0] for s in spans)
        require(min_context_offset >= cut and target_count == PANEL_SPANS * PANEL_TARGETS,
                'illegal panel footprint')
        train_range, tail_range = [0, cut], [cut, n]
        train_tail_overlap = intersect_bytes(train_range, tail_range)
        train_panel_overlap = sum(intersect_bytes(train_range, s['footprint']) for s in spans)
        span_overlap = sum(intersect_bytes(x['footprint'], y['footprint']) for x, y in itertools.combinations(spans, 2))
        require(train_tail_overlap == train_panel_overlap == span_overlap == 0,
                'train/held-out or panel footprint overlap')
        # Each last-byte target uses one full K1 reset-local 8-byte window.
        eval_payloads = {stream[start:start + REFERENCE_CONTEXT + 1] for span in spans
                         for start in range(span['footprint'][0], span['footprint'][1] - REFERENCE_CONTEXT)}
        train_payloads = raw_payloads(stream[:cut], REFERENCE_CONTEXT)
        layout[role] = {'train_range': train_range, 'heldout_reserve_range': tail_range,
                        'train_heldout_byte_occurrence_overlap': train_tail_overlap,
                        'train_panel_context_and_target_byte_occurrence_overlap': train_panel_overlap,
                        'panel_footprints_pairwise_overlap': span_overlap, 'panel_target_count': target_count,
                        'panel_distinct_payloads': len(eval_payloads),
                        'raw_train_panel_shared_distinct_payloads': len(train_payloads & eval_payloads),
                        'panel_spans': spans}
    d_offsets, payload_receipt = background_eligibility(a, b, d)
    require(len(d_offsets) >= 25600, 'insufficient old-v2 D eligible occurrences')
    certificate = {
        'schema': 1, 'status': 'SOURCE_AND_RANGE_DISJOINTNESS_CERTIFIED',
        'manifest_sha256': sha256(json_bytes(manifest)),
        'revision': REVISION, 'archive_sha256': ARCHIVE_SHA256,
        'source_verification': {'archive_SHA256_and_git_blob_verified': True, 'metadata_pins_verified': True,
                                'ZIP_integrity_and_unique_member_names_verified': True,
                                'all_18_member_hashes_recomputed': True, 'all_selected_stream_hashes_recomputed': True},
        'source_level_pairwise_checks': comparisons,
        'assignment_validation': {'A_and_B_reset_at_exact_midpoint': True, 'all_A_B_D_from_distinct_whole_document_shards': True,
                                  'D_first_unused_eligible_shard': d_doc['shard_id'],
                                  'unused_AB_suffix_not_D': True, 'no_source_identity_overlap': True},
        'reference_old_v2_context_and_panel_audit': {'context_bytes': REFERENCE_CONTEXT,
                                                     'target_bytes_per_span': PANEL_TARGETS, 'spans_per_panel': PANEL_SPANS,
                                                     'offset_rule': 'floor(7*n/8) + floor(j*(tail-context-1024)/31) for footprint start j=0..31; all contexts and targets inside tail; no crossing a document/reset/split/cut.',
                                                     'roles': layout},
        'reference_old_v2_D_payload_nonduplication': payload_receipt,
        'scope_and_limits': ['Disjointness is of distinct source document IDs and byte occurrences/offsets, including train and held-out regions. It is not a claim that natural repeated n-grams never occur.',
                             'D eligible-window view is exact for the old 8-byte context / 9-byte payload; every eligible D payload is absent from all within-stream A/B windows. No raw bytes or labels changed. The amended spec controls any eventual sample selection and may require a new view.',
                             'No contradictory-context filtering, causal-determinism assertion, training, model selection, probe, or score. Raw/eligible D source is genuine, not statistical independence of language or authorship.'],
        'training_updates': 0, 'scored_seeds': 0, 'battery': 'NOT RUN; pending amended spec'
    }
    return manifest, certificate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', required=True, type=Path)
    ap.add_argument('--package-xml', required=True, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='write receipts to a fresh directory')
    mode.add_argument('--verify', action='store_true', help='compare regenerated bytes to tracked receipts')
    args = ap.parse_args()
    manifest, cert = register(args.archive.read_bytes(), args.package_xml.read_bytes())
    receipts = {MANIFEST_FILENAME: json_bytes(manifest), CERTIFICATE_FILENAME: json_bytes(cert)}
    if args.verify:
        for name, data in receipts.items():
            require((HERE / name).read_bytes() == data, f'tracked {name} differs from regenerated receipt')
        print('VERIFIED exact registered manifest and disjointness certificate')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in receipts.items():
            (args.out / name).write_bytes(data)
        print('WROTE pinned source manifest and disjointness certificate')
    for role, info in manifest['roles'].items():
        print(role, info['shard_id'], info['member_range'], info['stream_sha256'])
    p = cert['reference_old_v2_D_payload_nonduplication']
    print('D reference 9-byte eligibility:', p['D_eligible_occurrences'], '/', p['D_raw_train_candidate_occurrences'],
          '; overlap with A/B:', p['D_eligible_distinct_payloads_shared_with_A_or_B'])
    print('No training, scoring, draw schedule, or model profiling.')


if __name__ == '__main__':
    main()
