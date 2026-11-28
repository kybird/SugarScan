"""Summarize every paired arm; never pick a seed using real-photo results.

Usage from repository root:
  python assets_dev/train/summarize_reader_weight_lab.py
"""
import json
import math
from pathlib import Path
from statistics import mean
from statistics import median
import sys

RUN = Path(__file__).resolve().parent / '_diag/reader_weight_lab_20261119'
METRICS = ('correct', 'wrong', 'traps', 'blocked_correct')


def summarize(rows):
    assert len(rows) == 6, 'All six runs are required'
    pairs = []
    for seed in sorted({r['seed'] for r in rows}):
        arms = {r['weight']: r for r in rows if r['seed'] == seed}
        assert set(arms) == {1., .5}
        a, b = arms[1.], arms[.5]
        for key in ('initial_hash', 'batch_hash', 'positive_exposures', 'negative_exposures'):
            assert a[key] == b[key], (seed, key)
        assert a['real']['value_n'] == b['real']['value_n'] == 207
        assert a['real']['trap_n'] == b['real']['trap_n'] == 31
        pairs.append(dict(seed=seed,
                          baseline={k: a['real'][k] for k in METRICS},
                          candidate={k: b['real'][k] for k in METRICS},
                          delta={k: b['real'][k]-a['real'][k] for k in METRICS}))
    assert len(pairs) == 3
    aggregate = {}
    for weight in (1., .5):
        selected = [r for r in rows if r['weight'] == weight]
        aggregate[str(weight)] = {
            k: dict(mean=mean(r['real'][k] for r in selected),
                    min=min(r['real'][k] for r in selected),
                    max=max(r['real'][k] for r in selected))
            for k in METRICS}
    delta = {k: mean(r['delta'][k] for r in pairs) for k in METRICS}
    promising = (delta['correct'] > 0
                 and sum(p['delta']['correct'] > 0 for p in pairs) >= 2
                 and delta['wrong'] <= 0 and delta['traps'] <= 0)
    return dict(pairs=pairs, aggregate=aggregate, mean_delta=delta,
                promising_under_preregistered_rule=promising,
                decision='candidate for further validation' if promising else 'do not adopt weight change',
                limitations=['new local lineage; not GEN10B/D reproduction',
                             'GPU CTC backward is not bitwise deterministic',
                             'three seeds; real-photo set reused in development',
                             'no physical camera or deployment validation'])


def validation_pipeline(rows):
    """Include detector misses; crop-only exact match is not end-to-end accuracy."""
    manifest = [json.loads(s) for s in (RUN/'corpora/VAL/manifest.jsonl')
                .read_text(encoding='utf-8').splitlines() if s.strip()]
    pos_n = sum(bool(r['has_band']) for r in manifest)
    neg_n = len(manifest) - pos_n
    result = {}
    for row in rows:
        pred = json.loads((RUN/row['arm']/'val_predictions.json').read_text(encoding='utf-8'))
        positive = [p for p in pred if p['gt']]
        negative = [p for p in pred if not p['gt']]
        result[row['arm']] = dict(positive_n=pos_n, negative_n=neg_n,
            detected_positive=len(positive), detected_negative=len(negative),
            correct_confirm=sum(p['confirmed'] and p['text']==p['gt'] for p in positive),
            wrong_confirm=sum(p['confirmed'] and p['text']!=p['gt'] for p in positive),
            false_confirm=sum(p['confirmed'] for p in negative),
            detector_missed_positive=pos_n-len(positive))
    return result


def paired_transitions(rows):
    result = {}
    for seed in sorted({r['seed'] for r in rows}):
        arms = {r['weight']: r for r in rows if r['seed'] == seed}
        predictions = [{r['id']: r for r in json.loads(
            (RUN/arms[w]['arm']/'real_predictions.json').read_text(encoding='utf-8'))}
            for w in (1., .5)]
        a, b = predictions
        assert set(a) == set(b)
        changes = {k: [] for k in ('gained_correct', 'lost_correct', 'gained_wrong',
                                   'lost_wrong', 'gained_traps', 'lost_traps',
                                   'changed_value_text')}
        confidence_deltas = []
        def classification(r):
            if r.get('gt') is None:
                return 'traps' if r.get('confirmed') else None
            if not r.get('confirmed'):
                return None
            return 'correct' if int(r['text']) == r['gt'] else 'wrong'
        for key in sorted(a):
            old, new = a[key], b[key]
            old_c, new_c = classification(old), classification(new)
            for cat in ('correct', 'wrong', 'traps'):
                if old_c != cat and new_c == cat: changes['gained_'+cat].append(key)
                if old_c == cat and new_c != cat: changes['lost_'+cat].append(key)
            if old.get('gt') is not None and old.get('gate'):
                if old.get('text') != new.get('text'):
                    changes['changed_value_text'].append(key)
                elif old.get('text'):
                    confidence_deltas.append(new['confidence']-old['confidence'])
        result[str(seed)] = dict(changes=changes,
            counts={k:len(v) for k,v in changes.items()},
            same_text_confidence_delta_median=median(confidence_deltas) if confidence_deltas else None)
    return result


if __name__ == '__main__':
    if '--check-data' in sys.argv:
        checks = {}
        for split in ('TRAIN', 'READER', 'VAL'):
            rows = [json.loads(s) for s in (RUN/'corpora'/split/'manifest.jsonl')
                    .read_text(encoding='utf-8').splitlines() if s.strip()]
            positives = [r for r in rows if r['has_band']]
            bad = [r['id'] for r in positives if not math.isfinite(r['glyph_plane_check'])]
            checks[split] = dict(n=len(rows), positives=len(positives), nonfinite_gpc=bad)
            assert not bad, (split, bad)
        (RUN/'diagnostic_finiteness.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
        print(json.dumps(checks, indent=2))
        raise SystemExit(0)
    rows = json.loads((RUN / 'results.json').read_text(encoding='utf-8'))
    result = summarize(rows)
    result['validation_pipeline'] = validation_pipeline(rows)
    result['paired_transitions'] = paired_transitions(rows)
    out = RUN / 'paired_summary.json'
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
