# large-scale-final

Large-Scale Data Analytics – Group Project

## Project requirements

This repository is for a group project in the UPNA Master's Degree in Machine
Learning. Choose a focused topic related to the course and state the group
members and topic (Option A1, A2, B, or C) before beginning implementation.
For Options A and C, use Python 3 and Apache Spark 3.3 or later. Option B
projects should use the technologies being compared.

The topic may be an MLlib algorithm with a custom distributed implementation
(A1), a technique not efficiently supported by MLlib (A2), a comparison of Big
Data technologies (B), or an end-to-end real-world Spark pipeline (C). For any
option, justify the technology choice and keep the scope feasible. Do not claim
that distributed processing is necessary without explaining the data or
workload that motivates it.

## Scalability analysis

For Options A and C, analyze **size-up, speed-up, and scale-up**. For Option B,
include performance or scalability as a comparison criterion where applicable.
Define the workload and resources for each experiment, and report runtime and
task-relevant quality metrics (such as accuracy) so that faster but worse
results are not presented as an unqualified improvement.

Use the following experimental comparisons and state the exact input sizes and
resource configurations:

| Metric | Hold constant | Vary | Report |
| --- | --- | --- | --- |
| Speed-up | Dataset and work | Number of workers/cores, \(P\) | \(T(N,1) / T(N,P)\) |
| Size-up | Workers/cores, \(P\) | Dataset size, \(N\) | Runtime and throughput as \(N\) grows; optionally the largest \(N\) completed within a fixed time or memory budget |
| Scale-up | Work per worker | Dataset and workers/cores proportionally | Compare \(T(N,P)\) with \(T(kN,kP)\); ideal scale-up keeps runtime roughly constant |

Here, \(T(N,P)\) is elapsed time for a workload of size \(N\) using \(P\)
workers/cores, and \(k\) is a stated scaling factor. Report the observed
measurements, not just idealized ratios. Include setup and Spark startup costs
consistently, explain whether data loading and preprocessing are timed, and
identify whether data is cached. Trigger Spark actions so that lazy
transformations are included in the measurement.

For a defensible comparison:

1. Use the same input, preprocessing, and quality metric for every method.
2. Begin with a small representative dataset; increase input size and
   resources in controlled steps. Preserve class distribution when sampling
   classification data.
3. Repeat each configuration at least three times and report the median
   runtime. Record failures and memory limits rather than silently excluding
   them.
4. Record machine and software details: CPU and core count, RAM, operating
   system, Python, Spark, executor/worker settings, and partition counts.
   On a single machine, `local[k]` can vary the available cores; match and
   report the partition count.
5. Plot measurements against input size and resources, include the ideal
   reference where useful, and discuss overhead, bottlenecks, and deviations
   from ideal scaling.

Do not compare runtimes from different machines or configurations as if only
the algorithm changed. Explain any unavoidable differences, and make the
commands, input data, and experiment parameters available so the results can be
reproduced.

## Deliverables

- **Executable Jupyter Notebook:** explain the work in a clear sequence of
  Markdown and code cells, run the experiments, and include visualizations.
  Make required data accessible or document how to obtain it.
- **Code and README:** provide Python code, explain the submission structure
  and usage, document each code file, and cite external code, papers, and
  datasets. State how generative AI was used, if applicable.
- **Paper:** up to four pages, including references, using the IEEE conference
  template. Summarize the problem, related work, method, experimental setup,
  results, and conclusions.
- **Poster:** A2 landscape, summarizing the project for presentation.

The notebook, code, paper, and poster should agree on the methods, settings,
and results. Do not report results that cannot be reproduced from the submitted
notebook or code.


## Proposal: Option A2

We choose **Option A2** to implement and evaluate distributed oversampling techniques for imbalanced datasets in Apache Spark. We will use a **synthetic dataset** for controlled experiments across three algorithms of increasing complexity:

* **Classic SMOTE (low difficulty)** $\rightarrow$ ~ $O(n^2)$ pairwise (or ~ $O(n \log n)$ with spatial indexing) + $O(m)$ sample generation ($n$ = samples, $k$ = nearest neighbors, $m$ = synthetic samples).
* **ADASYN (medium difficulty)** $\rightarrow$ Same asymptotic order as SMOTE (neighbor search + majority-ratio density weighting + generation), with higher constant overhead.
* **DAB-SMOTE (high difficulty)** $\rightarrow$ Multi-stage pipeline: noise removal + DBSCAN (up to $O(n^2)$ worst-case, or ~ $O(n \log n)$ indexed) + boundary detection + iterative generation (here $k$ is a boundary threshold multiplier, not neighbor count).

---

### Concrete Project Decisions & Execution Plan

#### 1. Dataset & Generation Strategy

* **Generator & reproducibility:** Use `sklearn.datasets.make_classification` (configured with multi-cluster classes, controlled class overlap, and label/feature noise) with fixed `random_state=42`, saved once to **Parquet** so every algorithm, partition count, and repeated run reads identical data.
* **Baseline dataset profile:** 20 numeric features, 5% minority class ratio (19:1 imbalance), and 2% injected noise, using a fixed stratified **80/20 train/test split** (oversampling applied strictly to the training split).
* **Dataset tiers:**
* **Debug tier:** 10,000 rows (~2 MB) for unit tests and fast sanity checks.
* **Baseline & speed-up tier:** 200,000 rows (~35 MB; 10,000 minority samples) — large enough to show clear Spark parallelization gains while remaining tractable for single-node baselines.
* **Size-up & scale-up tiers:** 50,000, 100,000, 200,000, and 400,000 rows (scaling linearly up to 8 cores).


* **Downstream evaluation:** Train a fixed Spark MLlib classifier (Random Forest / Logistic Regression) on the resampled training set and evaluate on the untouched test set using **PR-AUC**, **F1-score**, and **minority recall/precision** to quantify how partitioning affects model quality.

#### 2. Spark & Algorithmic Design

* **Parallelization strategy:** Implement **partition-local (divide-and-conquer) oversampling** via `mapPartitions` on Spark DataFrames/RDDs as our primary distributed strategy—avoiding expensive all-to-all shuffles while directly studying how partition count alters local neighborhood density and downstream accuracy. (Include a broadcast-assisted neighbor variant for Classic SMOTE if time permits to contrast local vs. global trade-offs.)
* **Tech stack & execution:** Python 3 + **Apache Spark 3.3+**, using Parquet I/O, explicit `.cache()` on training partitions before timing, and `.count()` / `.write` actions to force evaluation outside lazy transformations.
* **Hyperparameters & edge-case rules:**
* Euclidean distance on standardized (`StandardScaler`) features; target resampling ratio = 1:1 (`sampling_strategy=1.0`).
* `k = 5` nearest neighbors for SMOTE and ADASYN; `eps = 0.5`, `min_samples = 5`, and boundary multiplier `k = 1.5` for DAB-SMOTE.
* **Partition edge cases:** If a partition has `0` minority samples, pass it through unchanged; if `1 <= n_min <= k`, cap neighbor count at `n_min - 1` (or duplicate with jitter when `n_min == 1`) so runs never crash on skewed partitions.


* **Single-node baselines:** Compare runtime and classification metrics against `imbalanced-learn` (`SMOTE`, `ADASYN`) and a single-process Python reference implementation for `DAB-SMOTE` on the 200,000-row dataset.

#### 3. Scalability & Benchmarking Protocol

* **Reference configuration:** Single-machine execution using `local[1]` with 1 partition on 50,000 rows as the base unit, scaling up to `local[8]` with matching partition counts (`partitions = cores`).
* **Experiment matrix:**
* **Speed-up:** Fixed 200,000 rows across `1, 2, 4, 8` cores (`1, 2, 4, 8` partitions).
* **Size-up:** Fixed `4` cores (`4` partitions) across `50k, 100k, 200k, 400k` rows.
* **Scale-up:** Proportional scaling — `(50k rows, 1 core)`, `(100k rows, 2 cores)`, `(200k rows, 4 cores)`, `(400k rows, 8 cores)`.


* **Measurement rules:** Run **3 repetitions** per configuration, report the **median runtime**, log data loading/caching separately from oversampling execution time, and document host hardware specs (CPU model, physical/logical cores, RAM).

#### 4. Repository Structure & Deliverables

```text
spark-imbalanced-oversampling/
├── README.md                  # Setup, run commands, architecture, AI/source attributions
├── requirements.txt           # pyspark>=3.3, scikit-learn, imbalanced-learn, numpy, pandas, matplotlib
├── data/                      # Generated Parquet datasets (gitignored; recreated via script)
├── src/
│   ├── data_gen.py            # Reproducible synthetic dataset generator & train/test splitter
│   ├── spark_smote.py         # Distributed Classic SMOTE
│   ├── spark_adasyn.py        # Distributed ADASYN
│   ├── spark_dab_smote.py     # Distributed DAB-SMOTE (noise removal, DBSCAN, boundary, synthesis)
│   ├── baselines.py           # Single-node imbalanced-learn & reference DAB-SMOTE
│   ├── evaluate.py            # MLlib downstream classifier & PR-AUC / F1 evaluation
│   └── benchmark.py           # Speed-up, size-up, scale-up runner (3x median logger)
├── tests/
│   └── test_oversamplers.py   # Sanity checks on output shapes, class balance, and edge partitions
├── notebooks/
│   └── main_experiments.ipynb # End-to-end reproducible notebook with visualizations
├── results/
│   ├── timings.csv            # Raw and median benchmark runs
│   └── figures/               # Scalability curves & metric comparison plots for paper/poster
└── docs/
    ├── paper/                 # 4-page IEEE conference paper (LaTeX/PDF)
    └── poster/                # A2 landscape poster (PDF)

```