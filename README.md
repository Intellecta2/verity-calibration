# Verity Calibration

When should a classifier defer a decision? A confidence threshold set on white wines accepted **82.2%** of held-out white wines but **69.0%** of red wines. Among accepted cases, the raw forest’s error rose from 17.9% to 37.5%.

![Selective error by wine type and calibration method](comparison.svg)

## Dataset and target

[Cortez et al., UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) provides 11 chemical measurements and sensory quality ratings for 4,898 white and 1,599 red wines. The experiment defines a positive label as quality at least six. Exact duplicate rows are collapsed. Remaining repeated feature vectors are excluded across both files to prevent identical inputs crossing partitions. This leaves 3,959 white and 1,357 red samples. Cleaning uses both files for overlap detection.

## Protocol

Seeds 0–9 produce stratified white-wine splits. Each run trains a 200-tree random forest on 2,375 rows. A separate 396 rows fit a logistic mapping of forest probabilities and a non-decreasing isotonic mapping. A further 396 rows set each method’s confidence threshold at the 20th percentile. Confidence is the larger of the two class probabilities. Ties are accepted, so actual coverage may exceed 80%.

Evaluate the frozen models and thresholds on 792 white wines and the same 1,357 red wines each run. Red labels are reserved for evaluation after cleaning. This is a domain shift stress test. Changes in prevalence and the relationship between measurements and ratings can both matter.

## Results

| Method | Test | Brier | ECE | AUC | Log loss | Error | Coverage | Risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | white | 0.156±0.004 | 0.034±0.006 | 0.830±0.009 | 0.476±0.011 | 0.228±0.015 | 0.822±0.023 | 0.179±0.011 |
| raw | red | 0.244±0.006 | 0.177±0.019 | 0.746±0.018 | 0.683±0.014 | 0.438±0.021 | 0.690±0.068 | 0.375±0.027 |
| sigmoid | white | 0.157±0.005 | 0.040±0.011 | 0.830±0.009 | 0.480±0.011 | 0.228±0.013 | 0.823±0.022 | 0.180±0.011 |
| sigmoid | red | 0.253±0.011 | 0.202±0.031 | 0.746±0.018 | 0.704±0.026 | 0.438±0.026 | 0.687±0.052 | 0.375±0.026 |
| isotonic | white | 0.159±0.004 | 0.039±0.010 | 0.826±0.009 | 0.529±0.057 | 0.230±0.013 | 0.882±0.056 | 0.197±0.020 |
| isotonic | red | 0.257±0.012 | 0.204±0.036 | 0.730±0.020 | 0.790±0.183 | 0.442±0.055 | 0.830±0.108 | 0.423±0.035 |

Each value is the mean ± sample standard deviation across ten splits. Brier is mean squared probability error. ECE weights the gap between mean probability and observed frequency in ten equal-width probability bins. Log loss clips probabilities to [0.000001, 0.999999]. AUC measures ranking. Error covers every prediction at cutoff 0.5. Coverage is the accepted fraction and risk is error within that subset. Results include the threshold and occupied bins as [bin index, count, mean prediction, positive fraction].

Neither recalibration method reduced mean Brier score in either domain. Isotonic regression assigned many tied confidences, increasing coverage and complicating risk comparisons. A matched-coverage comparison would isolate ranking quality. The repeated red test set means the standard deviations describe model variability, not uncertainty across independent red populations. This standalone study does not validate a software release gate.

## Reproduce the experiment

From the repository root with Python 3.13 and curl installed, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data.py
python -m unittest -v
python benchmark.py
python report.py
```

The first download requires internet access. [data.py](data.py) verifies SHA-256 checksums and caches the source locally. Raw data stays out of Git. [benchmark.py](benchmark.py) regenerates [results.json](results.json) on CPU. [report.py](report.py) prints the Markdown table and rebuilds the figure. Values may vary slightly across numerical libraries.

## Provenance

Independent, AI-assisted implementation. The evaluation above uses a custom protocol. All reported measurements come from running the code in this repository.
