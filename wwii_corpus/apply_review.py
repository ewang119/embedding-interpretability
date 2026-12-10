"""Apply decisions exported from review_test_set/review_app.html to data/updated_chunks.

Usage: python -m wwii_corpus.apply_review path/to/a31_a40_review_decisions.json
Copies the export into provenance, rebuilds the bundle (wwii_corpus.merge_a31_a40), verifies integrity
(line endings normalized, as on Windows checkouts), and reports agreement with the AI labels.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'data/updated_chunks'
REVIEW = ROOT / 'review_test_set/a31_a40_needs_review.csv'
DEST = POOL / 'provenance/a31_a40_relabel/human_review_decisions.json'
CODES = [f'A{n}' for n in range(31, 41)]


def norm_sha(path):
    data = Path(path).read_bytes()
    if Path(path).suffix not in ('.npy', '.gz'):
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    args = parser.parse_args()
    doc = json.loads(args.export.read_text(encoding='utf-8'))
    assert doc.get('format') == 'a31_a40_review_v1', 'not a review export'
    review = list(csv.DictReader(open(REVIEW, encoding='utf-8-sig', newline='')))
    if doc['source_sha256'] != hashlib.sha256(REVIEW.read_bytes()).hexdigest():
        raise SystemExit('export was made from a different review list; rebuild the page or check the file')
    expected = {r['chunk_id'] for r in review}
    decisions = doc['decisions']
    unknown = set(decisions) - expected
    assert not unknown, f'unknown passages: {sorted(unknown)[:5]}'
    for cid, d in decisions.items():
        assert set(d['labels']) == set(CODES) and all(v in (0, 1) for v in d['labels'].values()), cid
    DEST.write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')

    from wwii_corpus import merge_a31_a40
    merge_a31_a40.main()

    import wwii_corpus.verify_bundle as vb
    vb.sha256 = norm_sha
    result = vb.verify(POOL)

    # agreement report, per review segment
    stats = defaultdict(Counter)
    for r in review:
        d = decisions.get(r['chunk_id'])
        if not d:
            stats[r['review_reason']]['not reviewed'] += 1
            continue
        human = d['labels'][r['anchor_code']]
        if r['review_reason'].startswith('random'):
            stats['audit'][('agree' if human == int(r['proposed_label']) else 'AI label wrong')] += 1
        else:
            stats[r['review_reason']][f'human {"yes" if human else "no"}'] += 1
            stats[r['review_reason']]['kept current (gpt-5-mini)' if human == int(r['gpt5mini'])
                                      else 'changed from current'] += 1
            if r['claude'] in ('0', '1'):
                stats[r['review_reason']]['agreed with Claude' if human == int(r['claude'])
                                          else 'disagreed with Claude'] += 1
    audit = stats['audit']
    n = audit['agree'] + audit['AI label wrong']
    print(json.dumps({'reviewed_passages': len(decisions), 'of': len(expected),
                      'by_split': dict(Counter(d['split'] for d in decisions.values())),
                      'segments': {k: dict(v) for k, v in stats.items()},
                      'audit_error_rate': round(audit['AI label wrong'] / n, 3) if n else None,
                      'integrity_passed': result['integrity_passed'], 'integrity_errors': result['errors']}, indent=1))


if __name__ == '__main__':
    main()
