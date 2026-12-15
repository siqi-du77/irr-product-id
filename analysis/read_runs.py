import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'
AMAZON = 'amazon_data_full_v1__'
RP2K = 'rp2k_labels_v4__'
SETTINGS = ('RD', 'RC', 'AD', 'AC')
BASELINES = ('top1', 'sps15', 'sps50', 'group_top1', 'group_sum', 'irr')
ABLATIONS = ('irr', 'a1_all', 'a1_brand', 'a1_type', 'keep2', 'keep3', 'keep5',
             'keep10', 'noretr', 'qe_single', 'qe_multi', 'oracle')
LATENCY = ('sps15', 'sps50', 'irr', 'sps15_32b')


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def benchmarks():
    products = {}
    amazon = {}
    for p in jsonl(DATA / 'amazon/products.jsonl'):
        pid = p['product_id']
        brand = re.sub('[^0-9a-z]', '', p['brand'].casefold())
        products[pid] = p['type'], brand, p['eval_keys']['base_model']
        if p['split'] == 'test':
            amazon[pid + '|R'] = pid
    rp = list(jsonl(DATA / 'rp2k/splits/test_main_v1.jsonl'))[:1000]
    rp2k = {r['path']: r['class_name'] for r in rp}
    if len(amazon) != 961 or len(rp2k) != 1000:
        raise ValueError('Unexpected test split size')
    return products, {'A': amazon, 'R': rp2k}


def sources(setting):
    clip = setting[1] == 'C'
    tag = 'clip' if clip else 'dino'
    amazon = setting[0] == 'A'
    prefix = AMAZON if amazon else RP2K
    yield prefix + ('nb13' if amazon else 'nb12') + '_test_v5_' + tag, {
        'v5': 'irr', 'a1_all': 'a1_all', 'a1_brand': 'a1_brand'}
    suffix = '_clip' if clip else ''
    if not amazon:
        flat = 'flat_rag' + suffix
        yield RP2K + 'nb01_test_main_v1_base17', {
            flat: 'sps15', flat + '_k50': 'sps50',
            'retr_group_top1' + suffix: 'group_top1', 'retr_group_vote' + suffix: 'group_sum'}
        yield RP2K + 'nb01_test_main_v1_vlm32b', {flat + '_big': 'sps15_32b'}
        return

    yield AMAZON + 'nb08_test_v1' + suffix, {'flat_rag': 'sps15'}
    groups = {'retr_group_top1': 'group_top1', 'retr_group_vote': 'group_sum'}
    if not clip:
        yield AMAZON + 'nb09_test_v12_dino', {**groups, 'global_k50': 'sps50'}
        return
    yield AMAZON + 'nb09_test_v12_clip', {**groups, 'gt_group': 'oracle'}
    yield AMAZON + 'nb09_test_v12_clip_32b', {'onestep_k15': 'sps15_32b'}
    yield AMAZON + 'nb09_test_v1_clip_ablation', {f'global_k{k}': f'sps{k}' for k in (5, 10, 20, 50)}
    yield AMAZON + 'nb13_test_v5_a1type_clip', {'a1_type': 'a1_type'}
    yield AMAZON + 'nb13_test_v5_clip_abl', {m: m for m in ('keep5', 'keep10', 'qe_single', 'qe_multi')}
    yield AMAZON + 'nb17_test_extra_clip', {m: m for m in ('noretr', 'keep2', 'keep3')}


def score_runs(runs, setting, products, gold):
    amazon = setting[0] == 'A'
    scores = {q: {} for q in gold}
    for name, methods in sources(setting):
        seen = {}
        for row in jsonl(runs / name / 'predictions.jsonl'):
            nested = 'methods' in row
            answers = row['methods'] if nested else {row['method']: row}
            for key in answers.keys() & methods.keys():
                q = row['qid']
                if q not in gold or row['pid' if amazon else 'gold'] != gold[q]:
                    raise ValueError(f'{name}: unexpected query or label for {q}')
                answer = answers[key]
                pred = answer['pred' if amazon or nested else 'pred_class']
                candidates = answer['candidates'] or []
                signature = pred, candidates
                if seen.setdefault((q, key), signature) != signature:
                    raise ValueError(f'{name}: conflicting predictions for {q}, {key}')
                target = gold[q]

                def hit(item):
                    if not amazon:
                        return target == item
                    return products[target][2] is not None and products.get(item) == products[target]

                method = methods[key]
                scores[q][method] = int(hit(pred))
                if method == 'sps15':
                    scores[q]['top1'] = int(bool(candidates) and hit(candidates[0]))
                if method == 'sps15' or setting == 'AC':
                    scores[q]['recall_' + method] = int(any(map(hit, candidates)))
        for key in methods:
            missing = [q for q in gold if (q, key) not in seen]
            if missing:
                raise ValueError(f'{name}: missing {key} for {len(missing)} queries, including {missing[0]}')
    return scores


def read_calibration(runs):
    for setting in SETTINGS:
        tag = 'clip' if setting[1] == 'C' else 'dino'
        prefix = AMAZON + 'nb13' if setting[0] == 'A' else RP2K + 'nb12'
        path = runs / (prefix + '_calib_v5_' + tag) / 'thresholds_v5.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['n_run'] != 500 or data['n_queries'] != 500:
            raise ValueError(f'{path}: incomplete calibration')
        selected = data['v5']
        for row in data['table']:
            if row['d_type'] == selected['d_type']:
                yield dict(setting=setting, type_margin=row['d_type'], brand_margin=row['d_brand'],
                           selected=int(row['d_brand'] == selected['d_brand']), covered=500 - row['miss'], n=500)


def read_timings(runs):
    path = runs / (AMAZON + 'nb16_latency_clip') / 'timings.jsonl'
    for row in jsonl(path):
        yield {key: row[key] for key in ('qid', 'method', 'sec', 'n_calls', 'n_input_tokens')}
