"""Collect aggregate evidence for Draft 3 from a full checkout. No model or ranking work."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'evidence'
BON = 'benchmarks/mldr/bon/rounds'
METHODS = {
    'repair': f'{BON}/r012/agents/A1/submission/method.py',
    'first_only': f'{BON}/r013/agents/A1/submission/method.py',
    'idf': f'{BON}/r017/agents/A1/submission/method.py',
    'pairwise': f'{BON}/r017/agents/A4/submission/method.py',
}
SOURCES = {
    'transfer-jina': 'benchmarks/conteb-transfer/covid-qa/metrics.csv',
    'transfer-jina-edits': 'benchmarks/conteb-transfer/covid-qa-updates/metrics.csv',
    'insent-original': 'benchmarks/insent/metrics.csv',
    'insent-original-edits': 'benchmarks/insent/updates/metrics.csv',
}
for num, names in {
    12: 'new-metrics prior-metrics',
    13: 'new-metrics prior-metrics',
    14: 'new-metrics prior-metrics',
    15: 'metrics build',
    16: 'metrics paired edits build historical coverage',
    17: 'metrics changes paired',
    18: 'metrics paired online-metrics agreement timing timing-pairs updates update-pairs spot slots'
}.items():
    for name in names.split():
        SOURCES[f'r{num:03}-{name}'] = f'{BON}/r{num:03}/review/{name}.csv'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', action='store_true', help='Create missing aggregate and method copies. Never overwrite.')
    args = p.parse_args()
    index = io.StringIO()
    writer = csv.writer(index, lineterminator='\n')
    writer.writerow(['copy', 'source', 'sha256'])
    for tag, path in SOURCES.items():
        data = (ROOT/path).read_bytes()
        name = tag + '.csv'
        writer.writerow([name, path, digest(data)])
        check(OUT/name, data, args.export)
    check(OUT/'inputs.csv', index.getvalue().encode(), args.export)
    code = io.StringIO()
    writer = csv.writer(code, lineterminator='\n')
    writer.writerow(['copy', 'source', 'sha256'])
    for tag, path in METHODS.items():
        data = (ROOT/path).read_bytes()
        name = tag + '.py'
        writer.writerow([name, path, digest(data)])
        check(HERE/'methods'/name, data, args.export)
    check(OUT/'code.csv', code.getvalue().encode(), args.export)
    print('Verified', len(SOURCES), 'aggregate inputs and', len(METHODS), 'method files against the checkout.')

def check(path, data, allow_new):
    if allow_new and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError('Source mismatch for ' + path.name)

if __name__ == '__main__':
    main()
