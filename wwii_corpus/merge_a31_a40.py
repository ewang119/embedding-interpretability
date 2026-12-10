"""Merge the A31-A40 relabel (user-supplied definitions) into data/updated_chunks in place.

A01-A30 labels, splits, text, and embeddings are untouched. Original A31-A40 reviews remain in provenance/.
"""
import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from wwii_corpus.prepare import write_jsonl
from wwii_pilot.build_shared_pool import coverage, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'data/updated_chunks'
NEW = ROOT / 'wwii_corpus/data'
PILOT = ROOT / 'wwii_pilot/data/anchors.json'
SEED = 673
VERSION = 'wwii-full-draft-2026-12-06'
LATE = {f'A{n}' for n in range(31, 41)}


def _norm(path):
    data = Path(path).read_bytes()
    return data if Path(path).suffix in ('.npy', '.gz') else data.replace(bytes([13, 10]), bytes([10]))


def sha256(path):
    return hashlib.sha256(_norm(path)).hexdigest()


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    doc = json.loads((POOL / 'anchors.json').read_text(encoding='utf-8'))
    pilot = json.loads(PILOT.read_text(encoding='utf-8'))
    assert doc['anchors'][:30] == pilot['anchors'][:30]
    doc['anchors'][30:] = pilot['anchors'][30:]
    assert all(a['definition_status'] == 'user_supplied' for a in doc['anchors'])
    doc['anchor_version'] = VERSION
    doc['note'] = ('40 anchors; Evacuation and refugees is excluded. All 40 definitions are user-supplied. '
                   'A31-A40 labels were regenerated on 2026-12-06 against the user-supplied definitions in notes_4.md.')
    anchors = doc['anchors']
    bycode = {a['code']: a['id'] for a in anchors}
    aids = [a['id'] for a in anchors]
    late_ids = {bycode[c] for c in LATE}
    new_anchor_hash = hashlib.sha256((NEW / '..' / 'work/a31_a40/anchors.json').resolve().read_bytes()).hexdigest()

    prim = {r['chunk_id']: r for r in read_jsonl(NEW / 'semantic_reviews.jsonl')}
    adj_dir = ROOT / 'wwii_corpus/work/adjudicate'
    adj_path = adj_dir / 'combined.jsonl'
    adjudication, adjudicated_ids = {}, set()
    for d in (read_jsonl(adj_path) if adj_path.exists() else []):
        adjudication.setdefault(d['chunk_id'], {})[d['code']] = d
    for b in adj_dir.glob('out_*.jsonl'):
        adjudicated_ids |= {r['id'] for r in read_jsonl(b)}
    human_path = POOL / 'provenance/a31_a40_relabel/human_review_decisions.json'
    human = json.loads(human_path.read_text(encoding='utf-8'))['decisions'] if human_path.exists() else {}
    sec = {r['chunk_id']: r for r in read_jsonl(NEW / 'crosscheck_reviews.jsonl')}
    rows = read_jsonl(POOL / 'passages.jsonl')
    assert len(rows) == 10698
    for row in rows:
        cid = row['chunk_id']
        p, s = prim[cid], sec[cid]
        assert p['text_sha256'] == s['text_sha256'] == hashlib.sha256(row['chunk_text'].encode()).hexdigest()
        assert set(p['positive_codes'] + p['uncertain_codes'] + s['positive_codes'] + s['uncertain_codes']) <= LATE
        pp, sp = set(p['positive_codes']), set(s['positive_codes'])
        disagree = sorted(pp ^ sp)
        for code in LATE:
            row['working_labels'][bycode[code]] = int(code in pp)
            row['draft_labels'][bycode[code]] = int(code in pp)
        row['anchor_version'] = VERSION
        row['positive_evidence'] = ([e for e in row['positive_evidence'] if e['code'] not in LATE]
                                    + [e for e in p['positive_evidence'] if e['code'] in LATE])
        old_dis = [c for c in row['model_disagreement_codes'] if c not in LATE]
        row['model_disagreement_codes'] = sorted(old_dis + disagree)
        sr = row['secondary_review']
        sr['positive_codes'] = sorted([c for c in sr['positive_codes'] if c not in LATE] + sorted(sp))
        sr['uncertain_codes'] = sorted([c for c in sr['uncertain_codes'] if c not in LATE] + list(s['uncertain_codes']))
        sr['positive_evidence'] = ([e for e in sr.get('positive_evidence', []) if e['code'] not in LATE]
                                   + [e for e in s['positive_evidence'] if e['code'] in LATE])
        row['a31_a40_relabel'] = {'anchor_sha256': new_anchor_hash, 'primary_model': p['model'],
                                  'secondary_model': s['model'], 'prompt_version': p['prompt_version'],
                                  'primary_response_id': p['response_id'], 'secondary_response_id': s['response_id']}
        unc = {a for a in row['uncertain_anchor_ids'] if a not in late_ids}
        unc |= {bycode[c] for c in set(p['uncertain_codes']) | set(s['uncertain_codes']) | set(disagree)}
        votes = adjudication.get(cid, {})
        for code, d in votes.items():
            if d['proposed_label'] is not None:
                row['working_labels'][bycode[code]] = d['proposed_label']
                row['draft_labels'][bycode[code]] = d['proposed_label']
            else:
                unc.add(bycode[code])
        row['positive_evidence'] = [e for e in row['positive_evidence']
                                    if e['code'] not in LATE or row['working_labels'][bycode[e['code']]]]
        row['a31_a40_relabel']['claude_adjudicated'] = cid in adjudicated_ids
        row['a31_a40_relabel']['adjudication'] = {
            code: {k: d[k] for k in ('gpt5mini', 'gpt41mini', 'claude', 'outcome')} for code, d in sorted(votes.items())}
        row['a31_a40_relabel'].pop('human_review', None)
        if cid in human:
            h = human[cid]
            assert set(h['labels']) == LATE and all(v in (0, 1) for v in h['labels'].values()), cid
            for code, value in h['labels'].items():
                row['working_labels'][bycode[code]] = value
                row['draft_labels'][bycode[code]] = value
                unc.discard(bycode[code])
            row['a31_a40_relabel']['human_review'] = {'labels': dict(sorted(h['labels'].items())), 'at': h['at'],
                                                      'scope': 'A31-A40 only; A01-A30 not human-reviewed'}
            row['positive_evidence'] = [e for e in row['positive_evidence']
                                        if e['code'] not in LATE or row['working_labels'][bycode[e['code']]]]
        row['uncertain_anchor_ids'] = [a for a in aids if a in unc]
    write_jsonl(POOL / 'passages.jsonl', rows)
    (POOL / 'anchors.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_csv(POOL / 'labeling.csv', ['passage_id', 'passage_text', 'review_state', 'source_id', 'source_url',
                                       'source_verified', *aids],
              ({'passage_id': r['chunk_id'], 'passage_text': r['chunk_text'], 'review_state': r['review_state'],
                'source_id': r['source_id'], 'source_url': r['source_url'],
                'source_verified': 'yes' if r.get('source_verified') else 'no', **r['working_labels']} for r in rows))
    training = POOL / 'training'
    write_csv(training / 'labels.csv', ['id', *aids], ({'id': r['chunk_id'], **r['working_labels']} for r in rows))

    # coverage
    counts = coverage(rows, anchors)
    for c in counts:
        for name in ('train', 'val', 'test'):
            c[name] = sum(r['split'] == name and r['working_labels'][c['anchor_id']] == 1 for r in rows)
        c['test_positive_sources'] = len({r['source_id'] for r in rows if r['split'] == 'test'
                                          and r['working_labels'][c['anchor_id']] == 1})
    write_csv(POOL / 'coverage.csv', list(counts[0]), counts)
    write_jsonl(POOL / 'coverage.jsonl', counts)

    # review queue (same logic as materialize.py; stale A31-A40 spot checks are not queued)
    queue = []
    for row in rows:
        if row['model_usability_disagreement']:
            queue.append({'chunk_id': row['chunk_id'], 'anchor_id': None, 'reason': 'model_usability_disagreement',
                          'draft_label': None, 'split': row['split']})
        for code in row.get('spot_check', {}).get('set_codes', {}):
            if code in LATE:
                continue
            queue.append({'chunk_id': row['chunk_id'], 'anchor_id': bycode[code], 'reason': 'assistant_spot_check',
                          'draft_label': row['working_labels'][bycode[code]], 'split': row['split']})
        for aid in row['uncertain_anchor_ids']:
            queue.append({'chunk_id': row['chunk_id'], 'anchor_id': aid, 'reason': 'model_uncertain',
                          'draft_label': row['working_labels'][aid], 'split': row['split']})
        for code in row['model_disagreement_codes']:
            queue.append({'chunk_id': row['chunk_id'], 'anchor_id': bycode[code], 'reason': 'model_disagreement',
                          'draft_label': row['working_labels'][bycode[code]], 'split': row['split']})
        if row['review_flags']:
            queue.extend({'chunk_id': row['chunk_id'], 'anchor_id': aid, 'reason': 'temporal_scope_check',
                          'draft_label': 1, 'split': row['split']} for aid, v in row['working_labels'].items() if v)
    for aid in aids:
        for value in (0, 1):
            eligible = sorted((r for r in rows if r['working_labels'][aid] == value),
                              key=lambda r: hashlib.sha256(f'{SEED}:{aid}:{r["chunk_id"]}'.encode()).hexdigest())
            queue.extend({'chunk_id': r['chunk_id'], 'anchor_id': aid, 'reason': 'calibration_sample',
                          'draft_label': value, 'split': r['split']} for r in eligible[:5])
        code = next(a['code'] for a in anchors if a['id'] == aid)
        hard = sorted((r for r in rows if r['working_labels'][aid] == 0 and code in
                       r.get('keyword_hints', {}).get('positive', []) + r.get('keyword_hints', {}).get('near_miss', [])),
                      key=lambda r: hashlib.sha256(f'hard:{SEED}:{aid}:{r["chunk_id"]}'.encode()).hexdigest())
        queue.extend({'chunk_id': r['chunk_id'], 'anchor_id': aid, 'reason': 'keyword_candidate_rejected_by_model',
                      'draft_label': 0, 'split': r['split']} for r in hard[:5])
    unique = {}
    for e in queue:
        key = e['chunk_id'], e['anchor_id']
        if e['chunk_id'] in human and e['anchor_id'] in late_ids:
            continue  # already decided by the human reviewer
        if key not in unique:
            unique[key] = {**e, 'reasons': [e['reason']]}
        elif e['reason'] not in unique[key]['reasons']:
            unique[key]['reasons'].append(e['reason'])
    write_jsonl(POOL / 'review_queue.jsonl', unique.values())
    rbyid = {r['chunk_id']: r for r in rows}
    abyid = {a['id']: a for a in anchors}
    readable = []
    for e in unique.values():
        row, anchor = rbyid[e['chunk_id']], abyid.get(e['anchor_id'])
        code = anchor['code'] if anchor else 'USABILITY'
        other = row['secondary_review']
        sl = (int(code in other['positive_codes']) if anchor else int(other['usable'])) if other else ''
        readable.append({'chunk_id': row['chunk_id'], 'anchor_code': code,
                         'anchor_name': anchor['name'] if anchor else 'Passage usability',
                         'chunk_text': row['chunk_text'], 'source_url': row['source_url'], 'split': row['split'],
                         'primary_label': e['draft_label'] if anchor else 1, 'secondary_label': sl,
                         'reasons': '; '.join(e['reasons']), 'reviewed_label': '', 'notes': ''})
    write_csv(POOL / 'review_queue.csv', list(readable[0]), readable)

    # provenance: keep the originals, add the relabel
    prov = POOL / 'provenance/a31_a40_relabel'
    prov.mkdir(exist_ok=True)
    shutil.copyfile(NEW / 'semantic_reviews.jsonl', prov / 'semantic_reviews.jsonl')
    shutil.copyfile(NEW / 'crosscheck_reviews.jsonl', prov / 'crosscheck_reviews.jsonl')
    shutil.copyfile(NEW / 'semantic_report.json', prov / 'semantic_report.json')
    shutil.copyfile(NEW / 'crosscheck_report.json', prov / 'crosscheck_report.json')
    shutil.copyfile(ROOT / 'wwii_corpus/work/a31_a40/anchors.json', prov / 'anchors_a31_a40.json')
    shutil.copyfile(ROOT / 'wwii_corpus/relabel_a31_a40.py', prov / 'relabel_a31_a40.py')
    if adjudication:
        with gzip.GzipFile(prov / 'claude_adjudication.jsonl.gz', 'wb', mtime=0) as z:
            for b in sorted(adj_dir.glob('out_*.jsonl')):
                z.write(b.read_bytes().replace(bytes([13, 10]), bytes([10])))
        shutil.copyfile(adj_path, prov / 'combined_votes.jsonl')
        for name in ('selection.json', 'definitions.md'):
            shutil.copyfile(adj_dir / name, prov / f'adjudication_{name}')
        shutil.copyfile(ROOT / 'wwii_corpus/combine_adjudication.py', prov / 'combine_adjudication.py')
    (prov / 'README.md').write_text(
        'A31-A40 were relabeled on all 10,698 passages with the user-supplied definitions (notes_4.md) using\n'
        'gpt-5-mini-2025-08-07 (primary) and gpt-4.1-mini-2025-04-14 (cross-check). The earlier A01-A40 reviews in\n'
        'provenance/semantic_reviews.jsonl and crosscheck_reviews.jsonl are kept unchanged; their A31-A40 decisions\n'
        'were made against the earlier provisional definitions and are superseded. Two assistant spot-check\n'
        'overrides (A33, A37) from that earlier pass are superseded too. A01-A30 labels are unchanged.\n\n'
        'Claude adjudication: 3,609 passages (every passage where either model said yes/unsure for A31-A40, plus\n'
        '400 random both-no passages listed in adjudication_selection.json) were labeled blind by Claude subagents.\n'
        'Per decision: unanimous or 2-1 majority -> accepted as the working label; Claude unsure, or Claude against\n'
        'both models -> flagged for human review, kept at the gpt-5-mini label, listed in uncertain_anchor_ids.\n'
        'Accepted labels are AI labels, not human-approved. See combined_votes.jsonl.\n', encoding='utf-8')

    # summary / export / manifest
    summary = json.loads((POOL / 'summary.json').read_text(encoding='utf-8'))
    summary.update(
        provisional_definitions=0, queued_review_items=len(unique),
        passages_with_model_disagreements=sum(bool(r['model_disagreement_codes']) for r in rows),
        model_disagreement_decisions=sum(len(r['model_disagreement_codes']) for r in rows),
        minimum_draft_positives=min(c['draft_positive'] for c in counts),
        anchors_below_75_positives=[c['code'] for c in counts if c['draft_positive'] < 75],
        anchors_below_5_test_positives=[c['code'] for c in counts if c['test'] < 5],
        anchors_with_fewer_than_2_positive_test_sources=[c['code'] for c in counts if c['test_positive_sources'] < 2],
        a31_a40_relabel='2026-12-06: regenerated with user-supplied definitions, then 3-way vote with Claude adjudication; A01-A30 unchanged',
        a31_a40_human_reviewed_passages=len(human),
        a31_a40_human_reviewed_by_split=dict(Counter(r['split'] for r in rows if r['chunk_id'] in human)))
    summary['input_sha256']['anchors.json'] = sha256(POOL / 'anchors.json')
    summary['training_file_sha256'] = {n: sha256(training / n) for n in summary['training_file_sha256']}
    # export.json records the same summary (including its own sibling hashes, excluding itself)
    (POOL / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (training / 'export.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    manifest = json.loads((POOL / 'bundle_manifest.json').read_text(encoding='utf-8'))
    names = sorted(set(manifest['files']) | {f'provenance/a31_a40_relabel/{p.name}' for p in prov.iterdir()})
    manifest['files'] = {n: {'bytes': len(_norm(POOL / n)), 'sha256': sha256(POOL / n)} for n in names}
    (POOL / 'bundle_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'queue': len(unique), 'positives': {c['code']: c['draft_positive'] for c in counts
                                                          if c['code'] in LATE}}))


if __name__ == '__main__':
    main()
