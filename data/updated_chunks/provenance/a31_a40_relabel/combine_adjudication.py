"""Combine gpt-5-mini, gpt-4.1-mini and Claude (blind adjudicator) votes for A31-A40.

Writes review_test_set/a31_a40_needs_review.csv (flagged + audit sample) and
wwii_corpus/work/adjudicate/combined.jsonl (per-decision outcome). Does not change the bundle.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADJ = ROOT / 'wwii_corpus/work/adjudicate'
REL = ROOT / 'data/updated_chunks/provenance/a31_a40_relabel'
CODES = [f'A{n}' for n in range(31, 41)]
AUDIT_YES, AUDIT_NO = 10, 5   # per anchor, from auto-accepted decisions


def jl(path):
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]


def main():
    batches = sorted(ADJ.glob('batch_*.jsonl'))
    claude = {}
    for b in batches:
        ins = jl(b)
        out = jl(ADJ / b.name.replace('batch_', 'out_'))
        assert [r['id'] for r in ins] == [r['id'] for r in out], b.name
        for r in out:
            pos, uns = set(r.get('positive', [])), set(r.get('unsure', []))
            assert pos | uns <= set(CODES) and not pos & uns, r['id']
            claude[r['id']] = {'positive': pos, 'unsure': uns, 'note': r.get('note', '')}
    audit_neg = set(json.load(open(ADJ / 'selection.json'))['audit_negative_ids'])
    prim = {r['chunk_id']: r for r in jl(REL / 'semantic_reviews.jsonl')}
    sec = {r['chunk_id']: r for r in jl(REL / 'crosscheck_reviews.jsonl')}
    rows = {r['chunk_id']: r for r in jl(ROOT / 'data/updated_chunks/passages.jsonl')}
    names = {a['code']: a['name'] for a in json.load(open(ROOT / 'data/updated_chunks/anchors.json', encoding='utf-8'))['anchors']}

    decisions, stats = [], Counter()
    for cid, c in claude.items():
        p, s = set(prim[cid]['positive_codes']), set(sec[cid]['positive_codes'])
        for code in CODES:
            vp, vs, vc, unsure = int(code in p), int(code in s), int(code in c['positive']), code in c['unsure']
            if not (vp or vs or vc or unsure):
                continue  # unanimous no
            if unsure:
                outcome, label = 'flag: Claude unsure', None
            elif vp == vs != vc:
                outcome, label = 'flag: Claude overrules both models', None
            elif vp == vs == vc:
                outcome, label = 'accepted: unanimous yes', 1
            else:
                label = int(vp + vs + vc >= 2)
                outcome = f'accepted: 2-1 majority {"yes" if label else "no"}'
            stats[outcome] += 1
            decisions.append({'chunk_id': cid, 'code': code, 'split': rows[cid]['split'],
                              'gpt5mini': vp, 'gpt41mini': vs, 'claude': 'unsure' if unsure else vc,
                              'current_label': vp,  # working label = gpt-5-mini
                              'proposed_label': label, 'outcome': outcome, 'claude_note': c['note'] if unsure else '',
                              'from_negative_audit': cid in audit_neg})
    # audit sample of accepted decisions, deterministic
    audit = []
    for code in CODES:
        for value, n in ((1, AUDIT_YES), (0, AUDIT_NO)):
            pool = [d for d in decisions if d['code'] == code and d['proposed_label'] == value]
            pool.sort(key=lambda d: hashlib.sha256(f'audit:{code}:{d["chunk_id"]}'.encode()).hexdigest())
            audit.extend(pool[:n])
    for d in audit:
        d['review_reason'] = 'random audit of accepted label'
    flagged = [d for d in decisions if d['proposed_label'] is None]
    for d in flagged:
        d['review_reason'] = d['outcome'].removeprefix('flag: ')
    review = flagged + audit
    review.sort(key=lambda d: (d['code'], d['review_reason'], d['chunk_id']))
    with open(ADJ / 'combined.jsonl', 'w', encoding='utf-8') as f:
        for d in decisions:
            f.write(json.dumps(d) + '\n')
    out = ROOT / 'review_test_set/a31_a40_needs_review.csv'
    fields = ['chunk_id', 'split', 'anchor_code', 'anchor_name', 'review_reason', 'passage_text',
              'gpt5mini', 'gpt41mini', 'claude', 'proposed_label', 'claude_note', 'your_label', 'notes']
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for d in review:
            w.writerow({'chunk_id': d['chunk_id'], 'split': d['split'], 'anchor_code': d['code'],
                        'anchor_name': names[d['code']], 'review_reason': d['review_reason'],
                        'passage_text': rows[d['chunk_id']]['chunk_text'], 'gpt5mini': d['gpt5mini'],
                        'gpt41mini': d['gpt41mini'], 'claude': d['claude'],
                        'proposed_label': '' if d['proposed_label'] is None else d['proposed_label'],
                        'claude_note': d['claude_note'], 'your_label': '', 'notes': ''})
    changes = sum(d['proposed_label'] is not None and d['proposed_label'] != d['current_label'] for d in decisions)
    print(json.dumps({'passages_adjudicated': len(claude), 'decisions': len(decisions), 'outcomes': dict(stats),
                      'flagged': len(flagged), 'audit': len(audit), 'review_rows': len(review),
                      'accepted_labels_that_change_current': changes,
                      'flagged_by_split': dict(Counter(d['split'] for d in flagged)),
                      'flagged_by_code': dict(sorted(Counter(d['code'] for d in flagged).items()))}, indent=1))


if __name__ == '__main__':
    main()
