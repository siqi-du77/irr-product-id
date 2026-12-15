# Paper results

The tables come from the original experiment records. Accuracy and recall are percentages. Differences are percentage points computed before rounding.

| Paper item | File |
|---|---|
| Table 1, retrieval coverage and accuracy | [main_results.csv](main_results.csv) |
| Table 2, Amazon + CLIP ablations | [ablations.csv](ablations.csv) |
| Table 3, recovery and loss by initial coverage | [break_even.csv](break_even.csv) |
| Table 4, Amazon + CLIP latency | [latency.csv](latency.csv) |
| Appendix, all 40 paired comparisons | [statistical_tests.csv](statistical_tests.csv) |
| Amazon + CLIP single-pass list sizes | [k_curve.csv](k_curve.csv) |
| Calibration coverage at the selected type margin | [margin_curve.csv](margin_curve.csv) |

The setting codes are RD (RP2K + DINOv2), RC (RP2K + CLIP), AD (Amazon + DINOv2) and AC (Amazon + CLIP). The empty 32B cell for AD marks an experiment that was never run.

## Reproduction

Run these commands from the repository root. The first checks the released tables. The second writes a separate copy computed from the bundled inputs.

```bash
python3 analysis/reproduce_tables.py
python3 analysis/reproduce_tables.py --out reproduced
```

To score a complete set of notebook outputs, supply the runs directory. This also generates fresh inputs in the output directory. The final command checks that the new tables can be regenerated from those inputs.

```bash
python3 analysis/reproduce_tables.py --runs "$NB1109_ROOT/runs" --out reproduced
python3 analysis/reproduce_tables.py --source reproduced
```

The bundled inputs let readers check aggregation and statistical tests. Recomputing the scores from predicted product IDs requires the notebook outputs. Fresh inference can differ from the original greedy bf16 runs across environments. Latency is hardware dependent.

## Inputs and metrics

The four [score files](inputs/) pair methods by query ID. Amazon uses the parent ASIN followed by `|R` for each of 961 test products. RP2K uses the image path for the first 1,000 rows of `test_main_v1.jsonl`. A method column is 1 for a correct prediction and 0 otherwise. A `recall_` column is 1 when the candidate list contains a correct product. Amazon scoring matches type, normalized brand and base-model key. RP2K scoring matches the class name.

- `top1` takes the first retrieved item. `spsK` selects from K candidates. `sps15_32b` uses the larger selector.
- `group_top1` and `group_sum` use the top item's group and the largest sum of similarities, respectively.
- `irr` is the full method. `a1_all`, `a1_brand` and `a1_type` keep only the answered option at both steps, the brand step and the type step, respectively.
- `keepN` keeps N brands. `noretr` omits retrieved options. `qe_single` and `qe_multi` use query expansion. `oracle` supplies the correct group.

The break-even calculation partitions queries by SPS coverage at K = 15. Loss L is SPS accuracy minus IRR accuracy on covered queries. Recovery R is IRR accuracy on uncovered queries. Break-even coverage is R / (R + L).

In the statistical tests, b and c count queries correct only for the first and only for the second method, respectively. The exact two-sided McNemar test doubles the smaller binomial tail under equal probabilities and caps the value at 1. Holm adjustment is applied separately within each family in the paper. The significance level is 0.05. R-A1 pairs the two Amazon retrievers on the same products.

[calibration.csv](inputs/calibration.csv) gives covered counts out of 500 at each brand margin for the selected type margin. [timings.csv](inputs/timings.csv) contains the four methods on the same 200 queries. Latency statistics use seconds, linearly interpolated percentiles and the ratio of medians relative to 8B SPS at K = 15. Calls and input tokens are per-query means.
