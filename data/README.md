# Benchmark data

This release contains labels, splits and image references. The images stay with their original providers. To check the published results without downloading images, follow the [verification instructions](../README.md#verify-the-published-results).

## Amazon benchmark

The benchmark covers 4,807 Electronics products from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). Each query consists of one product's review photos. Retrieval uses the complete catalog across all splits.

| File | Contents |
|---|---|
| [products.jsonl](amazon/products.jsonl) | One record per parent ASIN, including split, listing metadata, labels and image references |
| [amazon_calib_v1.json](amazon/amazon_calib_v1.json) | 500 training products used for calibration |
| [qe_params.json](amazon/qe_params.json) | Query expansion templates, weights and calibration results used by Notebook 13 |
| [manifest.json](amazon/manifest.json) | Original source revision, construction settings, audit statistics, release changes and hashes |

The hierarchy has 34 types, 663 normalized brands, 934 type–brand groups and 4,353 base products. Each group has at most 15 items. A correct prediction must match the type, normalized brand and `eval_keys.base_model`. This groups color and capacity variants of a model. Brand normalization case-folds the listing brand and removes characters outside `a-z` and `0-9`.

### Image references

| Field | Records | Distinct URLs | Use |
|---|---:|---:|---|
| `reference_images` | 12,279 | 12,279 | Catalog retrieval and candidate display |
| `query_images` | 16,494 | 16,458 | Customer review photos, 1–4 per product |
| Total | 28,773 | 28,737 | One local file per record |

Each record has a relative `path`, an original Amazon `url` and a 64-bit perceptual hash (`phash`). All review queries have `source == "review"`. The two image hosts are `m.media-amazon.com` and `images-na.ssl-images-amazon.com`. Some URLs occur under more than one local path.

The public version omits 9,543 extra product-page images, 4,671 filtered images and 461 document images. These 14,675 records were outside the evaluation inputs. The release preserves the retained records, their order within each list, product IDs, labels and split assignments. The [construction notebook](../notebooks/data/01_build_amazon_benchmark.ipynb) describes the original, broader schema. Use a separate workspace for construction.

The SHA-256 of the released `products.jsonl` is `44109b438e7b3bdc21fb40bd612d50af4924c591e0c532b3135a0260189989bc`. Copy the file without reformatting it. Use the matching manifest, calibration and query expansion files from this release. Older runs can refer to the original file hash. The manifest's build statistics and hashes for unreleased audit files refer to the original build.

### Amazon split overlap

Products are assigned to train (3,365), dev (481) and test (961) by parent ASIN. The calibration set is a subset of train. The table counts distinct keys appearing on both sides of each pair. Image comparisons use review photos only. Each row is a separate intersection, so the counts are not additive.

| Pair | Shared parent ASINs | Shared base products | Shared review URLs | Shared exact pHash values |
|---|---:|---:|---:|---:|
| Train / dev | 0 | 63 | 3 | 3 |
| Train / test | 0 | 107 | 8 | 13 |
| Dev / test | 0 | 28 | 2 | 2 |
| Calibration / dev | 0 | 14 | 0 | 0 |
| Calibration / test | 0 | 24 | 0 | 1 |

The two shared dev/test URLs are the complete review-photo sets for one pair of different products, `B007X6UWZC` (dev) and `B004SMX0ZS` (test). Calibration and test share a perceptual hash across two different URLs. An exact pHash match alone cannot establish byte identity. The two URL sets for catalog references and review photos are disjoint. These counts describe the original paper splits, which are preserved here.

## RP2K hierarchy

[labels.json](rp2k/labels.json) assigns the 2,388 RP2K classes to 8 types, 438 brand groups and 451 type–brand groups. The catch-all class `others` has no brand. Groups have up to 87 classes. The [label notebook](../notebooks/data/00_rp2k_labels.ipynb) derives labels from class names using Gemini 3.5 Flash. Manual review covers brand merges, missing brands and label corrections. See the [manifest](rp2k/manifest.json), [brand reviews](rp2k/brand_review.jsonl) and [brand fills](rp2k/brand_fill.jsonl).

| Image list | Rows | Use |
|---|---:|---|
| [catalog_v1.jsonl](rp2k/splits/catalog_v1.jsonl) | 7,132 | Up to three training images per class. Four classes have no training images. |
| [dev_v1.jsonl](rp2k/splits/dev_v1.jsonl) | 2,000 | Training images disjoint from the catalog by path. The first 500 calibrate IRR. |
| [test_main_v1.jsonl](rp2k/splits/test_main_v1.jsonl) | 5,000 | Sample from the official test set. The first 1,000 are the paper's queries. |

Preserve row order. The catalog and query sets can contain the same product classes. The split unit is an image. Each row maps the original archive member (`zip_name`) to the notebook location (`path`).

## Manual audits

**RP2K.** The [audit](rp2k/audit.jsonl) records judgments on 100 randomly sampled classes before correction. Each field excludes its own `unsure` judgments from the denominator. The paper's 91% brand figure is 88/97 rounded to a whole percent. The released hierarchy incorporates the corrections.

| Field | Correct | Incorrect | Unsure | Accuracy among determinate judgments |
|---|---:|---:|---:|---:|
| Type | 99 | 1 | 0 | 99/100 (99.0%) |
| Brand | 88 | 9 | 3 | 88/97 (90.7%) |
| Product name / specification parsing | 89 | 10 | 1 | 89/99 (89.9%) |

**Amazon.** The [build manifest](amazon/manifest.json) reports 50 products audited in the final build. The label check pools these with 30 earlier judgments made under the same rules. It counts only `yes` as correct, giving 79/80 (98.75%). For 46/50 products, reviewers judged that all or most query images showed the product. The image-level checks found 2/50 removed images that should have been kept and 8/268 retained query images that should have been removed. These checks used the original build, including product-page queries. The earlier manual photo-filter labels and individual Amazon audit files are outside this release.

## Prepare the notebook inputs

Run the following Python cells from the repository root after [configuring the notebook environment](../README.md#environment). For a single dataset, run the shared setup and its corresponding block. Use fresh input and output roots.

```python
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

data = Path(os.environ["NB1030_ROOT"]) / "data"
output = Path(os.environ["NB1109_ROOT"])
```

### Amazon

```python
source = Path("data/amazon")
amazon = data / "data_full_v1"
qe = output / "runs/amazon_data_full_v1__nb09_calib_v2_qe"
for folder in (amazon, output / "splits", qe):
    folder.mkdir(parents=True, exist_ok=True)
for name in ("products.jsonl", "manifest.json"):
    shutil.copyfile(source / name, amazon / name)
shutil.copyfile(source / "amazon_calib_v1.json", output / "splits/amazon_calib_v1.json")
shutil.copyfile(source / "qe_params.json", qe / "qe_params.json")
subprocess.run([sys.executable, "scripts/download_amazon_images.py", "--out", str(amazon)], check=True)
```

The [downloader](../scripts/download_amazon_images.py) checks existing files and downloads missing ones under `images/`. It reports inaccessible images and pHash differences above eight bits in `download_failures.jsonl`. Inspect the final counts even when the process exits successfully. A previous failure log can remain after a successful retry. Missing or changed images may affect reproduction.

### RP2K

Obtain the original ZIP from the [RP2K dataset](https://www.pinlandata.com/rp2k_dataset) and set `archive` to its location. This copies the listed images directly to the paths expected by the notebooks.

```python
from zipfile import ZipFile

archive = Path("rp2k_dataset.zip")
source = Path("data/rp2k")
rp2k = data / "rp2k_v1"
labels = rp2k / "labels_v4"
labels.mkdir(parents=True, exist_ok=True)
for name in ("labels.json", "manifest.json"):
    shutil.copyfile(source / name, labels / name)
shutil.copytree(source / "splits", rp2k / "splits", dirs_exist_ok=True)
with ZipFile(archive) as z:
    members = {}
    for entry in z.infolist():
        name = entry.filename
        if not entry.flag_bits & 0x800:
            raw = name.encode("cp437")
            try:
                name = raw.decode("utf-8")
            except UnicodeDecodeError:
                name = raw.decode("gbk", errors="replace")
        members[name] = entry
    for listing in (source / "splits").glob("*.jsonl"):
        for line in listing.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            dest = rp2k / row["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(members[row["zip_name"]]) as image, dest.open("wb") as target:
                shutil.copyfileobj(image, target)
```

## License

Our annotations (types, brands, groups, base-product keys, splits and audit records) are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Amazon listing metadata, links and images remain subject to their original terms. RP2K class names and images remain subject to the original dataset terms. Please cite the source datasets along with the paper.
