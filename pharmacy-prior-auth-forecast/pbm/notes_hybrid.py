"""Combine the lexicon and the LLM: which source should supply each entity type?

The LLM beats the lexicon on routes and loses on drug names. This picks one combination rule per entity type
and scores it fairly: the held-out notes are split into folds, the rule is chosen on the other folds only, and
each note is scored with a rule that never saw it. No model is rerun; it reads reports/notes_test_predictions.jsonl.
"""
from pathlib import Path
import argparse
import json

import numpy as np

from pbm.notes_extraction import TYPES, bootstrap_diff, score

ROOT = Path(__file__).resolve().parents[1]
RULES = ('lexicon', 'llm', 'both agree', 'lexicon + non-overlapping llm')


def load(path):
    rows, lex, llm, blocks, b = [], [], [], [], 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        b += r['text'].startswith('HPI:')
        rows.append({'text': r['text'], 'spans': [tuple(x) for x in r['gold']]})
        lex.append([tuple(x) for x in r['baseline']])
        llm.append([tuple(x) for x in r['llm']])
        blocks.append(b)
    return rows, lex, llm, np.array(blocks)


def combine(a, b, t, rule):
    a, b = {x for x in a if x[2] == t}, {x for x in b if x[2] == t}
    if rule == 'lexicon':
        return a
    if rule == 'llm':
        return b
    if rule == 'both agree':
        return a & b
    return a | {x for x in b if not any(x[0] < y[1] and y[0] < x[1] for y in a)}


def cross_fit(rows, lex, llm, blocks, folds=5, seed=0):
    notes = np.random.default_rng(seed).permutation(np.unique(blocks))
    pred, chosen = [set() for _ in rows], []
    for f in range(folds):
        held = np.isin(blocks, notes[f::folds])
        fit, out = np.flatnonzero(~held), np.flatnonzero(held)
        pick = {}
        for t in TYPES:
            f1 = {r: score([rows[i] for i in fit], [combine(lex[i], llm[i], t, r) for i in fit], [t])[t]['f1'] for r in RULES}
            pick[t] = max(RULES, key=f1.get)
            for i in out:
                pred[i] |= combine(lex[i], llm[i], t, pick[t])
        chosen.append(pick)
    return [sorted(p) for p in pred], chosen


def run(path=ROOT / 'reports' / 'notes_test_predictions.jsonl', out=ROOT / 'reports'):
    rows, lex, llm, blocks = load(path)
    hyb, chosen = cross_fit(rows, lex, llm, blocks)
    seeds = [score(rows, cross_fit(rows, lex, llm, blocks, seed=s)[0]) for s in range(20)]
    res = {'sentences': len(rows), 'notes': int(len(np.unique(blocks))), 'rules_chosen_per_fold': chosen,
           'lexicon': score(rows, lex), 'llm': score(rows, llm), 'hybrid': score(rows, hyb),
           'hybrid_minus_llm_f1': bootstrap_diff(rows, llm, hyb, blocks),
           'hybrid_minus_lexicon_f1': bootstrap_diff(rows, lex, hyb, blocks),
           'hybrid_f1_over_20_fold_seeds': {t: [min(s[t]['f1'] for s in seeds), max(s[t]['f1'] for s in seeds)] for t in TYPES + ['ALL']}}
    (Path(out) / 'notes_hybrid.json').write_text(json.dumps(res, indent=2))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', type=Path, default=ROOT / 'reports' / 'notes_test_predictions.jsonl')
    r = run(ap.parse_args().predictions)
    for k in ('lexicon', 'llm', 'hybrid'):
        print(k, {t: round(v['f1'], 4) for t, v in r[k].items()})
    print(r['hybrid_minus_llm_f1'], r['hybrid_f1_over_20_fold_seeds'], r['rules_chosen_per_fold'], sep='\n')
