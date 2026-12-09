"""Summarize an accepted run; model graph device-event medians, in microseconds."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.optimize import nnls

from routes import SHAPES, counts, routes


KEY = 'shape k n g r a dist layout ws'.split()
TERMS = dict(launch=['us'], weight=['hot_MB', 'large_MB'], cube=['small_Gop', 'mid_Gop', 'large_Gop'],
             group=['active', 'empty', 'skipped'], quant=['x_Melem'], output=['y_Melem'])


def features(row):
    k, n, g, r, a = (row[s] for s in ('k', 'n', 'g', 'r', 'a'))
    ns = counts(r, a, row['dist'])
    large = (g if row['ws'] == 'rotate' else a)*k*n > 16*1024**2
    mb = a*k*n/1e6
    ops = [0., 0., 0.]
    for m in ns:
        # Piecewise *proxies*, not a claim that the runtime selected a tiling key.
        ops[0 if m <= 8 else 1 if m <= 96 else 2] += 2*k*n*16*ceil(m/16)/1e9
    skipped = (g-1)/2 if row['ws'] == 'rotate' else 0
    if row['layout'] == 'spread':
        skipped = g//2 if a == 1 else g-a
    return [1., mb*(not large), mb*large, *ops, a, g-a, skipped, r*k/1e6, r*n/1e6]


def held_out(row):
    # All layouts, compact descriptors and address controls of the same workload stay together.
    key = [row['k'], row['n'], counts(row['r'], row['a'], row['dist'])]
    return crc32(json.dumps(key).encode()) % 5 == 0


def stats(pred, truth):
    rel = abs(pred/truth - 1)*100
    return dict(n=len(rel), mape=rel.mean(), p50=np.median(rel), p95=np.percentile(rel, 95), worst=rel.max())


def expected_keys():
    for name, k, n, g in SHAPES:
        for r, dist, layout, ids, ns in routes(g):
            a = len(ids)
            yield (name,k,n,g,r,a,dist,layout,'resident')
            if (a,layout,dist) == (8,'prefix','uniform'):
                yield (name,k,n,8,r,a,dist,layout,'trim')
        if g > 1:
            for r in (1024,4096):
                for ws in ('hot','rotate'):
                    yield (name,k,n,g,r,1,'uniform','prefix',ws)


def summarize(folder, expected, split):
    with gzip.open(folder/'samples.jsonl.gz', 'rt') as f:
        records = [json.loads(line) for line in f]
    series = defaultdict(dict)
    for d in records:
        key = tuple(d[key] for key in KEY)
        times = d['us']
        assert len(times) == (max(51,d['g']) if d['ws'] in ('hot','rotate') else 51)
        assert min(times) > 0 and np.isfinite(times).all()
        assert 0 <= d['errors'][0] <= 5e-4 and 0 <= d['errors'][1] <= 1e-3
        label = f"{d['mode']}_{d['clock']}"
        assert label not in series[key]
        series[key][label] = (len(times), np.median(times), sorted(times)[ceil(.95*len(times))-1])
    labels = ['eager_event', 'eager_wall', 'graph_event', 'graph_wall']
    assert set(series) == set(expected), 'incomplete or unexpected experiment grid'
    rows = []
    with (folder/'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(KEY + ['split'] + [f'{l}_{q}' for l in labels for q in ('n','p50_us','p95_us')])
        for key, s in series.items():
            assert set(s) == set(labels), (key, list(s))
            row = dict(zip(KEY, key)); row['t'] = s['graph_event'][1]
            rows.append(row)
            writer.writerow([*key, split(row), *[v for l in labels for v in s[l]]])
    return rows


def main(folder):
    rows = summarize(folder, expected_keys(), lambda row: 'holdout' if held_out(row) else 'train')
    x = np.asarray([features(row) for row in rows]); y = np.array([row['t'] for row in rows])
    test = np.array([held_out(row) for row in rows]); train = ~test
    columns = sum(TERMS.values(), [])

    def fit(cols):
        design = x[train][:,cols]/y[train,None]
        return nnls(design, np.ones(train.sum()))[0]

    beta = fit(list(range(x.shape[1])))
    pred = x @ beta
    model = dict(coefficients=dict(zip(columns, beta)), train=stats(pred[train], y[train]),
                 holdout=stats(pred[test], y[test]), ablation={}, shape_holdout={},
                 train_rank=int(np.linalg.matrix_rank(x[train])), counts=dict(Counter(d['shape'] for d in rows)))
    for term, names in TERMS.items():
        keep = [i for i,n in enumerate(columns) if n not in names]
        model['ablation'][term] = stats(x[test][:,keep] @ fit(keep), y[test])
    for name, *_ in SHAPES:
        mask = test & np.array([row['shape'] == name for row in rows])
        if mask.any():
            model['shape_holdout'][name] = stats(pred[mask], y[mask])
    (folder/'model.json').write_text(json.dumps(model, indent=2, allow_nan=False)+'\n')
    print(json.dumps(model, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        folder, model_file = map(Path, sys.argv[1:])
        keys = [(s,k,n,g,1,1,'ones','prefix',ws) for s,k,n,g in SHAPES if g > 1 for ws in ('hot','rotate')]
        rows = summarize(folder, keys, lambda _: 'external')
        coeff = json.loads(model_file.read_text())['coefficients']
        beta = [coeff[c] for c in sum(TERMS.values(), [])]
        predicted = np.array([np.dot(features(row), beta) for row in rows])
        actual = np.array([row['t'] for row in rows])
        result = dict(relative_error_pct=stats(predicted, actual), predictions_us=predicted.tolist(),
                      actual_us=actual.tolist(), keys=[[row[k] for k in KEY] for row in rows])
        (folder/'external.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(result['relative_error_pct'])
