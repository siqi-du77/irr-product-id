# Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products

Siqi Du, Zhiyuan Peng, Yuwen Zhang, Wen Shi, Guanchu Wu, Bing Xue  
**Accepted at the Second Workshop on New Frontiers in Information Retrieval (FrontierIR), AAAI 2027**

[Results](results/README.md) · [Datasets and audits](data/README.md) · [Run the experiments](#run-the-experiments) · [Citation](#citation)

A single-pass selector can only identify a product if the retriever puts it in the first *K* candidates. **Iterative Retrieval Refinement (IRR)** lets a vision-language model choose promising types and brands, then searches the full catalog of the retained groups. A calibrated log-probability margin lets the model keep more than one option at each step. No model training is required for IRR.

## Main results

Both methods use Qwen3-VL-8B-Instruct and a retrieval budget of 15 candidates per step. Amazon measures base-product accuracy on 961 products. RP2K measures top-1 class accuracy on 1,000 shelf images.

| Dataset | Retriever | Single-pass selection (SPS) | IRR | Gain (points) |
|---|---|---:|---:|---:|
| Amazon | CLIP ViT-B/16 | 28.8% | **55.7%** | +26.8 |
| Amazon | DINOv2-L | 35.5% | **54.2%** | +18.7 |
| RP2K | CLIP ViT-B/16 | 40.1% | **50.7%** | +10.6 |
| RP2K | DINOv2-L | 57.6% | **60.3%** | +2.7 |

Gains use unrounded counts. Amazon groups contain at most 15 products. RP2K groups can contain up to 87. See [split overlap](data/README.md#amazon-split-overlap) and [manual audits](data/README.md#manual-audits) for the evaluation protocol.

## Verify the published results

From the repository root, run this command with Python 3.9 or later. It uses only the standard library and bundled files. No images, GPU, API keys or package installation are needed.

```
python3 analysis/reproduce_tables.py
```

The script checks [seven CSVs](results/README.md) against the per-query scores, calibration counts and latency measurements in [results/inputs](results/inputs/). It recomputes all 40 paired comparisons, including their Holm corrections. To score predictions from a new run, see [Analyze a new run](#analyze-a-new-run).

## Benchmark data

The [Amazon benchmark](data/README.md#amazon-benchmark) covers 4,807 products. The release provides links and perceptual hashes for 12,279 catalog images and 16,494 customer review photos. Splits separate parent ASINs. Some variants share a base product across splits, and one dev/test pair shares both review URLs. The 500 calibration products come from training and share no review URLs with test.

The [RP2K release](data/README.md#rp2k-hierarchy) provides labels and image lists for 2,388 classes. In the audit of 100 classes, 88 of 97 determinate brand judgments were correct (90.7%, rounded to 91% in the paper). Three were indeterminate. See the [audit counts](data/README.md#manual-audits) for both datasets.

## Run the experiments

### Environment

The notebooks target Google Colab with a single NVIDIA A100 80 GB, bf16 and greedy decoding. The latency run used Python 3.13.16, PyTorch 2.14.1 with CUDA 13.0 and Transformers 5.26.0. The 32B selector and full latency run require a high-memory GPU. The reports, progress messages and RP2K prompts are in Chinese.

For image download alone, install [requirements-download.txt](requirements-download.txt). The full [requirements.txt](requirements.txt) includes those packages, the GPU notebook dependencies and the optional dataset construction tools. It pins PyTorch and Transformers to the latency run versions. The other dependencies are not locked.

```bash
python3 -m pip install -r requirements-download.txt  # Amazon download only
python3 -m pip install -r requirements.txt           # Full notebooks, Python 3.11+
```

In a fresh Colab runtime, clone the repository and install the notebook dependencies.

```python
!git clone https://github.com/siqi-du77/irr-product-id.git /content/irr-product-id
%cd /content/irr-product-id
%pip install -r requirements.txt
```

Restart the runtime if requested. If the repository is already present, skip cloning and run `%cd /content/irr-product-id` again. Run the following setup cell before Cell 1 in each runtime to configure storage and keep the version constraints during notebook upgrades.

```python
import os
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
os.environ["PIP_CONSTRAINT"] = str(Path("requirements.txt").resolve(strict=True))
os.environ["NB1030_ROOT"] = "/content/drive/MyDrive/IRR/inputs"
os.environ["NB1109_ROOT"] = "/content/drive/MyDrive/IRR/outputs"
os.environ["NB14_DRIVE_1109"] = os.environ["NB1109_ROOT"]
```

### Data setup

Follow the [data setup instructions](data/README.md#prepare-the-notebook-inputs) to copy the annotations and prepare images under the configured roots. Use the released annotations for evaluation. The optional [construction notebooks](notebooks/data/) document the original build, including Gemini-assisted labeling and manual review. Rebuilding the Amazon photo filter requires earlier manual labels unavailable in this release.

### Baselines

Use a fresh output directory for a new reproduction. Archived runs from the original Amazon build record a different file hash. Keep each run with its matching data version. Set the variable in the second column before Cell 1, then run all cells. For example, set `os.environ["NB08_RUN"] = "calib_v1"`. The first row for each notebook is its default. Keep the output directory and feature cache between runs. Start a fresh GPU runtime when switching model sizes.

| Notebook | Environment variable | Run name | Experiment |
|---|---|---|---|
| 01 | `NB01_RUN` | `test_main_v1_base17` | RP2K 8B, both retrievers |
| 01 | `NB01_RUN` | `test_main_v1_vlm32b` | RP2K 32B, both retrievers |
| 08 | `NB08_RUN` | `calib_v1` | Calibrate the earlier Amazon hierarchy baselines on 500 training products |
| 08 | `NB08_RUN` | `test_v1` | Amazon DINOv2 |
| 08 | `NB08_RUN` | `test_v1_clip` | Amazon CLIP, with the DINOv2 comparison |
| 09 | `NB09_RUN` | `test_v1_clip_ablation` | CLIP list sizes |
| 09 | `NB09_RUN` | `test_v12_clip` | CLIP groups and oracle |
| 09 | `NB09_RUN` | `test_v12_dino` | DINOv2 groups and K = 50 |
| 09 | `NB09_RUN` | `test_v12_clip_32b` | CLIP 32B |

The two [Notebook 01](notebooks/baselines/01_b1_b2_rp2k_v1.17.ipynb) runs are independent. Leave `REUSE_SOURCE = None` for fresh inference. Run [Notebook 08](notebooks/baselines/08_hier_amazon_v1.3.ipynb) in the order shown, then run all four [Notebook 09](notebooks/baselines/09_ablation_amazon_v1.4.ipynb) configurations in any order.

### IRR, ablations and latency

| Order | Notebook | What to run |
|---|---|---|
| 1 | [13 · Amazon](notebooks/13_v5_amazon.ipynb) | Run all cells with `AUTO_RUN = True` for CLIP calibration, test, fixed-brand and query expansion ablations. |
| 2 | [14 · Batch evaluation](notebooks/14_v5_run_all.ipynb) | Run all cells for the Amazon type ablation, Amazon DINOv2 and both RP2K settings. It includes [Notebook 12](notebooks/12_v5_rp2k.ipynb), which can also run RP2K independently. |
| 3 | [17 · Extra ablations](notebooks/17_ablation_extra_amazon.ipynb) | After Notebook 13, run the two-brand, three-brand and no-retrieved-options variants. |
| 4 | [16 · Latency](notebooks/16_latency_amazon.ipynb) | Run after Notebook 13 and the Amazon baselines to include agreement checks. Time all four methods on the same 200 products. |

Notebook 14 uses `NB14_LOCAL_1109` as local scratch space. Its persistent output directory `NB14_DRIVE_1109` must match the output root used by Notebook 13. Use a separate scratch directory for each new reproduction.

The published Amazon + CLIP run selected type and brand margins of **(20, 8)**. Notebook 13 warns if calibration differs and continues with the margins selected on the 500 calibration products. You can leave `expect_thresholds` enabled. Notebooks 16 and 17 use the same calibrated IRR margins.

Report the actual `v5` values (`d_type`, `d_brand`) from `runs/amazon_data_full_v1__nb13_calib_v5_clip/thresholds_v5.json` under `NB1109_ROOT`. For a new calibration, use a fresh output root for calibration and all dependent runs.

### Analyze a new run

From the repository root, set the shell variable `NB1109_ROOT` to the output directory used above. In a Colab cell, prefix shell commands with `!`.

```bash
python3 analysis/reproduce_tables.py --runs "$NB1109_ROOT/runs" --out reproduced
python3 analysis/reproduce_tables.py --source reproduced
```

The first command reads all required runs and writes new scores and summaries under `reproduced/`. The second checks that those summaries can be regenerated from the new scores. Fresh bf16 inference may vary across hardware and software versions.

### Experiment history

The original runs reused answers to identical VLM queries with the same prompt, options and images. Some baselines came from earlier notebook versions. The original RP2K runs reused earlier 8B predictions. The Amazon + CLIP runs in Notebook 13 reused answers from an earlier pipeline variant. The public defaults compute these answers again.

The [query expansion parameters](data/amazon/qe_params.json) were selected on the calibration set with an intermediate pipeline version. This release provides the selected values and search results. The earlier pipeline versions used for reuse and query expansion selection are not included.

## License

The [MIT license](LICENSE) covers the code. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) covers our annotations. The repository contains no image files. See the [data terms](data/README.md#license) for third-party metadata and images.

## Citation

```bibtex
@inproceedings{du2027irr,
  title     = {Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products},
  author    = {Du, Siqi and Peng, Zhiyuan and Zhang, Yuwen and Shi, Wen and Wu, Guanchu and Xue, Bing},
  booktitle = {Second Workshop on New Frontiers in Information Retrieval (FrontierIR) at AAAI},
  year      = {2027}
}
```
