import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from read_runs import (ABLATIONS, BASELINES, LATENCY, SETTINGS, benchmarks,
                       read_calibration, read_timings, score_runs)

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def encode(rows):
    rows = list(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def load_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def inputs(runs, source):
    products, gold = benchmarks()
    files = {}
    scores = {}
    for setting in SETTINGS:
        labels = gold[setting[0]]
        filename = f'inputs/{setting}.csv'
        if runs:
            data = score_runs(runs, setting, products, labels)
            files[filename] = encode(dict(qid=q, **dict(sorted(data[q].items()))) for q in sorted(data))
        else:
            rows = load_csv(source / filename)
            data = {r['qid']: {k: int(v) for k, v in r.items() if k != 'qid'} for r in rows}
            if len(data) != len(rows) or data.keys() != labels.keys():
                raise ValueError(f'{filename}: duplicate, missing or unexpected query')
        for q, row in data.items():
            if not set(row.values()) <= {0, 1}:
                raise ValueError(f'{filename}: invalid score for {q}')
            for key, value in row.items():
                if key.startswith('recall_') and row[key[7:]] > value:
                    raise ValueError(f'{filename}: correct prediction outside the list for {q}, {key}')
        scores[setting] = {key: {q for q, row in data.items() if row[key]}
                           for key in next(iter(data.values()))}

    if runs:
        timings = sorted(read_timings(runs), key=lambda x: (x['qid'], x['method']))
        calibration = list(read_calibration(runs))
        files['inputs/timings.csv'] = encode(timings)
        files['inputs/calibration.csv'] = encode(calibration)
    else:
        timings = load_csv(source / 'inputs/timings.csv')
        calibration = load_csv(source / 'inputs/calibration.csv')
    sizes = {s: len(gold[s[0]]) for s in SETTINGS}
    if any(r['qid'] not in gold['A'] for r in timings):
        raise ValueError('Timing query outside Amazon test split')
    return files, sizes, scores, timings, calibration


def comparisons():
    for setting in ('AC', 'AD', 'RD', 'RC'):
        for family, methods in [('M', ['a1_all', 'a1_brand', 'sps15']),
                                ('B', ['sps50', 'sps15_32b', 'group_top1', 'group_sum'])]:
            for i, m in enumerate(methods, 1):
                if setting == 'AD' and m == 'sps15_32b':
                    continue
                yield f'{family}-{setting}', i, setting, 'irr', setting, m
    pairs = [('irr', m) for m in ('keep5', 'keep10', 'qe_single', 'qe_multi', 'keep2', 'keep3', 'noretr')]
    pairs += [('a1_all', 'noretr'), ('keep2', 'a1_all'), ('keep3', 'a1_all')]
    for i, (a, b) in enumerate(pairs, 1):
        yield 'A-AC', i, 'AC', a, 'AC', b
    yield 'F-AC', 1, 'AC', 'a1_type', 'AC', 'a1_all'
    yield 'F-AC', 2, 'AC', 'irr', 'AC', 'a1_type'
    yield 'R-A', 1, 'AC', 'irr', 'AD', 'irr'


def statistical_tests(scores, sizes):
    families = defaultdict(list)
    for family, i, s, left, t, right in comparisons():
        a, b = scores[s][left], scores[t][right]
        x, y = len(a - b), len(b - a)
        n = x + y
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2**n)
        families[family].append(dict(id=family + str(i), family=family, first=f'{s}/{left}',
                                     second=f'{t}/{right}', n=sizes[s], first_correct=len(a),
                                     second_correct=len(b), b=x, c=y, p=p))
    for tests in families.values():
        adjusted = 0
        for rank, row in enumerate(sorted(tests, key=lambda r: r['p'])):
            adjusted = min(1.0, max(adjusted, (len(tests) - rank) * row['p']))
            row['p_holm'] = adjusted
            row['significant'] = int(adjusted <= 0.05)
        yield from tests


def percent(k, n):
    return f'{100 * k / n:.1f}'


def main_results(scores, sizes):
    for method in ('recall_sps15', *BASELINES, 'sps15_32b'):
        row = {'method': method}
        for s in SETTINGS:
            row[s] = '' if (s, method) == ('AD', 'sps15_32b') else percent(len(scores[s][method]), sizes[s])
        yield row


def ablations(ac, n):
    for method in ABLATIONS:
        correct = len(ac[method])
        yield dict(method=method, n=n, covered=len(ac['recall_' + method]), correct=correct,
                   recall=percent(len(ac['recall_' + method]), n), accuracy=percent(correct, n),
                   delta_pp=percent(correct - len(ac['irr']), n))


def break_even(scores, sizes):
    for setting, d in scores.items():
        n = sizes[setting]
        covered = d['recall_sps15']
        irr, sps = d['irr'], d['sps15']
        nc = len(covered)
        if not 0 < nc < n:
            raise ValueError(f'{setting}: break-even analysis requires both coverage strata')
        loss = (len(sps & covered) - len(irr & covered)) / nc
        recovery = len(irr - covered) / (n - nc)
        yield dict(setting=setting, n=n, covered=nc, loss_pp=percent(loss, 1),
                   recovery=percent(recovery, 1), uncovered=percent(n - nc, n),
                   break_even=percent(recovery, recovery + loss) if recovery + loss else '',
                   delta_pp=percent(len(irr) - len(sps), n))


def latency(timings):
    by_method = {m: {} for m in LATENCY}
    for r in timings:
        group = by_method[r['method']]
        if r['qid'] in group or not 0 < float(r['sec']) < math.inf:
            raise ValueError(f"Invalid or duplicate timing for {r['qid']}")
        group[r['qid']] = r
    ids = by_method['sps15'].keys()
    if len(ids) != 200 or any(d.keys() != ids for d in by_method.values()):
        raise ValueError('Expected four methods on the same 200 latency queries')
    base = median(float(r['sec']) for r in by_method['sps15'].values())
    for method, group in by_method.items():
        seconds = sorted(float(r['sec']) for r in group.values())

        def quantile(p):
            index = (len(seconds) - 1) * p
            lo, hi = math.floor(index), math.ceil(index)
            return round(seconds[lo] + (seconds[hi] - seconds[lo]) * (index - lo), 5)

        yield dict(method=method, n=len(ids), calls=mean(int(r['n_calls']) for r in group.values()),
                   input_tokens=mean(int(r['n_input_tokens']) for r in group.values()),
                   median_s=quantile(.5), p25_s=quantile(.25), p75_s=quantile(.75), p90_s=quantile(.9),
                   median_ratio=round(median(seconds) / base, 5))


def margin_curve(rows):
    for s in SETTINGS:
        curve = sorted((r for r in rows if r['setting'] == s), key=lambda r: int(r['brand_margin']))
        if ([int(r['brand_margin']) for r in curve] != list(range(0, 21, 4))
                or len({r['type_margin'] for r in curve}) != 1
                or sum(int(r['selected']) for r in curve) != 1):
            raise ValueError(f'{s}: invalid calibration grid')
        for r in curve:
            if int(r['n']) != 500 or not 0 <= int(r['covered']) <= 500:
                raise ValueError(f'{s}: invalid calibration counts')
            yield dict(**r, coverage=percent(int(r['covered']), int(r['n'])))


def reproduce(runs, source):
    files, sizes, scores, timings, calibration = inputs(runs, source)
    ac = scores['AC']
    files['main_results.csv'] = encode(main_results(scores, sizes))
    files['ablations.csv'] = encode(ablations(ac, sizes['AC']))
    files['break_even.csv'] = encode(break_even(scores, sizes))
    files['latency.csv'] = encode(latency(timings))
    files['statistical_tests.csv'] = encode(statistical_tests(scores, sizes))
    files['margin_curve.csv'] = encode(margin_curve(calibration))
    files['k_curve.csv'] = encode(
        dict(k=k, recall=percent(len(ac['top1' if k == 1 else f'recall_sps{k}']), sizes['AC']),
             accuracy=percent(len(ac['top1' if k == 1 else f'sps{k}']), sizes['AC']))
        for k in (1, 5, 10, 15, 20, 50))
    return files


def main():
    parser = argparse.ArgumentParser(description='Reproduce the IRR tables and curve data.')
    parser.add_argument('--runs', type=Path, help='Notebook runs directory, overriding the bundled inputs')
    parser.add_argument('--source', type=Path, default=RESULTS, help='Results directory to read or verify')
    parser.add_argument('--out', type=Path, help='Write CSVs here instead of checking published files')
    args = parser.parse_args()
    files = reproduce(args.runs, args.source)
    if args.out:
        for name, content in files.items():
            path = args.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode('utf-8'))
        print(f'Wrote {len(files)} files to {args.out}')
    else:
        changed = [name for name, text in files.items()
                   if (args.source / name).read_text(encoding='utf-8') != text]
        if changed:
            raise SystemExit('Differences found in ' + ', '.join(changed))
        print(f'All {len(files)} files match {args.source}')
    print(files['main_results.csv'], end='')


if __name__ == '__main__':
    main()
