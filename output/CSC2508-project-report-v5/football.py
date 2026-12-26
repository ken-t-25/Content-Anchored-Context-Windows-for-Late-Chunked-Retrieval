"""Check the saved Football comparisons and reproduce the report table without a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1] / 'benchmarks/football'
OUT = ROOT / 'evidence/football'
TABLE = ROOT / 'tables/football.tex'
LLP = 'long_late_prefix/'
ENCODERS = ['jina', 'colbert']
METHODS = ['Independent', 'Independent + Prefix', 'Full Late', 'Long Late',
           'Local Contextual', 'Sticky ID Groups', 'Content-Anchored', 'Long Late + Prefix']
DISPLAY = ['Independent', 'Indep. + Prefix', 'Full Late', 'Long Late',
           'Local Contextual', 'Sticky ID Groups', 'CA + Prefix', 'Long Late + Prefix']
FILES = ['selection.csv', 'metrics.csv', 'bootstrap.csv',
         'updates/jina/metrics.csv', 'updates/colbert/metrics.csv']
FILES += [LLP + f + '.csv' for f in ['selection', 'metrics', 'bootstrap', 'cap_excess',
                                     'update_metrics', 'update_bootstrap']]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def checkout():
    """Compare run metadata at source without exporting player names or raw text."""
    hashes = {path: digest(SRC / path) for path in FILES}

    def read(path):
        hashes[path] = digest(SRC / path)
        return json.loads((SRC / path).read_bytes())

    split = read('split.json')
    assert len(split['dropped_empty_chunks']) == 224 and len(split['dropped_duplicate_documents']) == 15
    assert split['counts'] == {'development': dict(documents=115, chunks=2324, queries=999),
                               'test': dict(documents=171, chunks=3413, queries=1577)}
    assert split['source']['split'] == 'train'
    assert split['source']['revision'].startswith('2284b321')
    identities = {}
    common = {}
    for enc in ENCODERS:
        for prefix in ['', LLP]:
            for phase in ['development', 'heldout', 'updates']:
                path = 'updates/' + enc if phase == 'updates' else f'runs/{enc}/{phase}'
                run = read(prefix + path + '/run.json')
                assert run['source']['study_split'] == split['fingerprint']
                assert run['encoder_kind'] == enc and run['device'] == 'mps'
                assert run['seed'] == 0 and run['replicates'] == 10000
                side = 'development' if phase == 'development' else 'test'
                for key, n in split['counts'][side].items():
                    assert run['coverage']['eligible_' + key] == n
                fp = run['fingerprints']
                # Tokenized corpus fingerprints differ between encoders.
                ident = (fp, run['encoder']['model_revision'])
                assert identities.setdefault(enc + '/' + side, ident) == ident
                raw = [fp[k] for k in ('source', 'queries', 'qrels')]
                assert common.setdefault(side, raw) == raw
                if phase == 'updates':
                    assert len(run['documents']) == 170 and len(run['verification_sample']) == 10
                    summary = read(prefix + path + '/summary.json')
                    checks = summary['checks']
                    assert summary['status'] == 'complete'
                    assert checks['rebuild_verified_updates'] == (1260 if prefix else 3150)
                    assert checks['noop_updates_with_zero_work'] == (9180 if prefix else 22950)
                    assert checks['max_abs_rebuild_error'] < 1e-6
                if phase == 'heldout':
                    assert '-0.02' in run['noninferiority_rule']
    return {'commit': '9000432e0e6b2e35284f350859e0cbea5e0759b0', 'source': split['source'],
            'split': split['fingerprint'], 'counts': split['counts'], 'fingerprints': identities,
            'sha256_lf': hashes}


def rows(name, enc, **filters):
    with (OUT / name).open(encoding='utf-8', newline='') as f:
        return [r for r in csv.DictReader(f) if r.get('encoder', enc) == enc and
                all(r[k] == v for k, v in filters.items())]


def one(items):
    assert len(items) == 1, items
    return items[0]


def quality(enc, prefix, phase):
    result = rows(prefix + 'metrics.csv', enc, phase=phase, query_variant='primary')
    assert all((r['queries'], r['chunks']) == (('999', '2324') if phase == 'development'
               else ('1577', '3413')) for r in result)
    return {r['variant_id']: float(r['ndcg@10']) for r in result}


def measurements(enc):
    scores, costs = {}, {}
    for prefix in ['', LLP]:
        dev = quality(enc, prefix, 'development')
        assert len(dev) == (6 if prefix else 27)
        held = quality(enc, prefix, 'heldout')
        edits = rows(LLP + 'update_metrics.csv' if prefix else f'updates/{enc}/metrics.csv',
                     enc, profile='overall')
        for r in rows(prefix + 'selection.csv', enc, profile='overall'):
            key = r['variant_id']
            assert dev[key] == float(r['development_ndcg10'])
            name = 'Long Late + Prefix' if prefix else r['method']
            cost = one([t for t in edits if t['variant_id'] == key])
            assert cost['edits'] == '1530'
            scores[name] = held[key]
            costs[name] = float(cost['mean_refreshed_input_tokens'])
            assert abs(costs[name] * 1530 - int(cost['total_refreshed_input_tokens'])) < 1e-6
        if not prefix:
            assert any(k.endswith('prefix1') for k in held)
            unprefixed = max(v for k, v in dev.items() if k.endswith('prefix0'))
            print(enc, 'best development anchors without lead', round(unprefixed, 5))
        else:
            assert float(one([r for r in edits if r['method'] == 'Content-Anchored'])
                         ['mean_refreshed_input_tokens']) == costs['Content-Anchored']
        full = {**quality(enc, '', 'heldout'), **held}
        for r in rows(prefix + 'bootstrap.csv', enc, query_variant='primary', **{'metric': 'ndcg@10'}):
            assert (r.get('clusters') or r.get('sources')) == '171'
            assert r['replicates'] == '10000' and r['seed'] == '0'
            assert sum(int(r[k]) for k in ('wins', 'ties', 'losses')) == 1577
            delta = full[r['method_a']] - full[r['method_b']]
            assert abs(delta - float(r['delta_a_minus_b'])) < 1e-9
            if r['method_a'].startswith('content_anchored') and r['method_b'].startswith('long_late'):
                print(enc, r['profile'], r['method_b'], *(round(float(r[k]), 5)
                      for k in ('delta_a_minus_b', 'lower_95', 'upper_95')))
    for r in rows(LLP + 'update_bootstrap.csv', enc, metric_per_edit='refreshed_input_tokens'):
        series = rows(LLP + 'update_metrics.csv', enc, profile=r['profile'])
        a, b = [float(one([x for x in series if x['variant_id'] == r[k]])['mean_refreshed_input_tokens'])
                for k in ('method_a', 'method_b')]
        assert r['sources'] == '170' and abs(100 * (1 - a/b) - float(r['saving_percent'])) < 1e-8
        if r['profile'] == 'overall' or enc == 'colbert':
            print(enc, r['profile'], 'token saving', round(100 * (1 - a/b), 1))
    return scores, costs


def table():
    data = [measurements(e) for e in ENCODERS]
    result = []
    for m, label in zip(METHODS, DISPLAY):
        cells = [label]
        if m == 'Long Late + Prefix':
            result.append(r'\midrule')
        for score, tokens in data:
            v = f'{score[m]:.5f}'
            if score[m] == max(score.values()):
                v = r'\textbf{' + v + '}'
            cells.extend([v, f'{tokens[m]:,.1f}'])
        result.append(' & '.join(cells) + r'\\')
    return '\n'.join(result) + '\n'


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable checks')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', action='store_true', help='Check the original experiment checkout')
    parser.add_argument('--export', action='store_true', help='Copy the aggregate files to a new directory')
    parser.add_argument('--build', action='store_true', help='Regenerate the table from the bundled inputs')
    args = parser.parse_args()
    inventory = OUT / 'protocol.json'
    if args.export:
        info = checkout()
        OUT.mkdir(exist_ok=False)
        for path in FILES:
            (OUT / path).parent.mkdir(exist_ok=True, parents=True)
            (OUT / path).write_bytes((SRC / path).read_bytes())
        inventory.write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    info = json.loads(inventory.read_bytes())
    if args.checkout:
        assert json.loads(json.dumps(checkout())) == info
    for name in FILES:
        assert digest(OUT / name) == info['sha256_lf'][name], name
    caps = rows(LLP + 'cap_excess.csv', 'colbert')
    for method, count, maximum in [('content_anchored', 197, 19), ('long_late_prefix', 2, 7)]:
        records = [r for r in caps if r['setting'].startswith(method)]
        assert sum(int(r['states_over_cap']) for r in records) == count
        assert max(int(r['max_tokens_over_cap']) for r in records) == maximum
    body = table()
    if args.build:
        TABLE.write_text(body, encoding='utf-8', newline='\n')
    assert body == TABLE.read_text(encoding='utf-8')
    print('Verified Football results for two encoders and eight policies.')
