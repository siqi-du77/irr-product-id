"""Download the images of the Amazon benchmark and check them against the released perceptual hashes.

The benchmark (data/amazon/products.jsonl) lists, for every product, its catalog images
(`reference_images`) and the customer review photos used as queries (`query_images`), each with
the original Amazon image URL, the relative path used by the notebooks, and a 64-bit perceptual hash.
This script downloads each image, normalizes it exactly as the benchmark build did (EXIF rotation,
RGB, longest side at most 1024 px, JPEG quality 90), saves it under <out>/<path>, and compares its
hash with the released one.

Usage:
    python3 scripts/download_amazon_images.py --out data/amazon            # all images
    python3 scripts/download_amazon_images.py --out data/amazon --limit 20 # quick check

Requirements: numpy, pillow, requests.
Images are hosted by Amazon; some URLs may no longer be available. Use them for research only.
"""
import argparse
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

MAX_SIDE, MIN_SIDE, JPEG_QUALITY = 1024, 200, 90
NEAR = 8  # Hamming distance at or below which two hashes count as the same image
_N = 32
_K = np.arange(_N)
_DCT = np.cos(np.pi * (2 * _K[None, :] + 1) * _K[:, None] / (2 * _N))


def phash(im):
    """64-bit DCT perceptual hash, identical to the one used to build the benchmark."""
    g = np.asarray(im.convert('L').resize((_N, _N), Image.LANCZOS), dtype=np.float64)
    with np.errstate(all='ignore'):  # some BLAS builds emit spurious warnings here; the hash is unaffected
        low = (_DCT @ g @ _DCT.T)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int(''.join('1' if b else '0' for b in bits), 2)


def download(url, retries=4):
    reason = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=30, headers={'User-Agent': 'Mozilla/5.0 (research)'})
            if r.status_code == 200:
                return r.content, None
            reason = f'http_{r.status_code}'
            if r.status_code != 429 and r.status_code < 500:
                return None, reason
        except requests.RequestException as e:
            reason = type(e).__name__
        time.sleep(2 ** attempt + random.random())
    return None, reason


def fetch(job, out):
    dest = out / job['path']
    try:
        if not dest.exists():
            content, reason = download(job['url'])
            if content is None:
                return job, None, reason
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert('RGB')
            if min(im.size) < MIN_SIDE:
                return job, None, 'too_small'
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix('.tmp')
            im.save(tmp, 'JPEG', quality=JPEG_QUALITY)
            tmp.replace(dest)
        with Image.open(dest) as im:
            return job, phash(im), None
    except Exception as e:  # corrupt or unreadable image
        return job, None, type(e).__name__


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--products', default=str(Path(__file__).resolve().parents[1] / 'data' / 'amazon' / 'products.jsonl'))
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'data' / 'amazon'))
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='download only the first N images (for a quick check)')
    args = ap.parse_args()

    out = Path(args.out)
    jobs = []
    for line in Path(args.products).read_text(encoding='utf-8').splitlines():
        if line.strip():
            p = json.loads(line)
            jobs += [dict(img, pid=p['product_id'], role='reference') for img in p['reference_images']]
            jobs += [dict(img, pid=p['product_id'], role='query') for img in p['query_images']]
    if args.limit:
        jobs = jobs[:args.limit]

    ok = changed = 0
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(fetch, j, out) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            job, h, err = f.result()
            if err:
                failed.append({'path': job['path'], 'url': job['url'], 'error': err})
            elif bin(h ^ int(job['phash'], 16)).count('1') <= NEAR:
                ok += 1
            else:
                changed += 1
                failed.append({'path': job['path'], 'url': job['url'], 'error': 'hash_mismatch'})
            if i % 1000 == 0:
                print(f'{i}/{len(jobs)} done')

    print(f'{len(jobs)} images: {ok} match the released hashes, {changed} differ, {len(failed) - changed} failed to download.')
    if failed:
        log = out / 'download_failures.jsonl'
        log.write_text(''.join(json.dumps(x) + '\n' for x in failed), encoding='utf-8')
        print(f'Details: {log}')


if __name__ == '__main__':
    main()
