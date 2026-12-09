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

> We choose **option A2** and we are going to implement oversampling techniques for imbalanced datasets.
> We will use a **synthetic dataset** for our experiments.
> We will implement:
> * **Classic SMOTE (low difficulty)** $\rightarrow$ ~ $O(n^2)$ pairwise (or ~ $O(n \log n)$ with spatial indexing) + $O(m)$ sample generation ($n$ = samples, $k$ = nearest neighbors, $m$ = synthetic samples).
> * **ADASYN (medium difficulty)** $\rightarrow$ Same asymptotic order as SMOTE (neighbor search + majority-ratio density weighting + generation), with higher constant overhead.
> * **DAB-SMOTE (high difficulty)** $\rightarrow$ Multi-stage pipeline: noise removal + DBSCAN (up to $O(n^2)$ worst-case, or ~ $O(n \log n)$ indexed) + boundary detection + iterative generation (here $k$ is a boundary threshold multiplier, not neighbor count).
