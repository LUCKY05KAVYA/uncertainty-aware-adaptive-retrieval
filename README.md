# Learning When to Rerank 

### An Empirical Study of Uncertainty-Aware Adaptive Retrieval and Multimodal Fusion

**Author:** Lakshmi Mayuri Kavya N  
**Affiliation:** Shiv Nadar University Chennai, India

[Research Manuscript](Learning_When_to_Rerank_Lakshmi_Mayuri_Kavya.pdf) | [License](LICENSE) | [Citation](CITATION.cff)

## Overview

Neural reranking can improve retrieval effectiveness but introduces additional computational overhead. This research investigates whether query-dependent routing and uncertainty estimation can selectively allocate expensive neural reranking computations while maintaining competitive ranking effectiveness.

The framework integrates learned multimodal fusion, semantic retrieval, cross-encoder reranking and uncertainty-aware decision policies. Experiments are conducted using SciFact and an overlapping subset of the Amazon ESCI benchmark.

## Key Contributions

- Query-adaptive fusion of textual and visual representations.
- Uncertainty-aware selective neural reranking using ensemble-based gain estimation.
- Multimodal product indexing across 8,819 unique products.
- Five-fold cross-fitting to generate out-of-fold predictions for router training.
- Validation-based selection of fusion weights and routing policies.
- Comparative evaluation against fixed, adaptive and randomized reranking strategies.
- Statistical analysis using paired bootstrap confidence intervals, Wilcoxon signed-rank tests and Bonferroni correction.
- Empirical analysis of ranking effectiveness, computational cost and measured candidate-ranking latency.

## Experimental Results

### Amazon ESCI

Evaluation on 161 test queries using supplied judged candidate pools.

| Policy | NDCG@10 | Cross-Encoder Pairs | Mean CPU Latency |
|---|---:|---:|---:|
| Never Rerank | 0.90560 | 0 | 109.23 ms |
| Always Rerank | 0.91416 | 506 | 267.90 ms |
| Uncertainty-Aware (λ = 0.05) | 0.90731 | 79 | 205.99 ms |

Compared with always reranking, the uncertainty-aware policy achieved:

- **84.39% reduction in cross-encoder pair evaluations.**
- **23.11% reduction in measured mean CPU candidate-ranking latency.**
- **99.25% of the observed always-rerank NDCG@10.**

These results describe the observed effectiveness–efficiency trade-off. None of the 18 ESCI comparisons remained statistically significant after Bonferroni correction. Matched-query random routing achieved similar effectiveness.

### SciFact

Evaluation on 300 test queries.

| Policy | NDCG@10 | Queries Reranked |
|---|---:|---:|
| Always RRF | 0.68411 | 0% |
| Always Rerank | 0.68589 | 100% |
| Adaptive (λ = 0.1) | 0.69200 | 11.67% |

The adaptive policy reduced the number of reranked queries by 88.33% relative to always reranking. No differences remained statistically significant after multiple-comparison correction.

## Methodology

The research framework combines:

1. Sparse lexical retrieval using BM25.
2. Dense semantic retrieval using Sentence Transformers.
3. Reciprocal Rank Fusion for SciFact.
4. CLIP-based visual representations for multimodal product ranking.
5. Learned query-adaptive text–image fusion.
6. Cross-encoder neural reranking.
7. Random forest-based reranking gain prediction.
8. Ensemble disagreement as an uncertainty proxy.
9. Validation-selected computational routing policies.

For ESCI, the development, validation and test partitions contain 364, 92 and 161 queries, respectively. Five-fold cross-fitting generates out-of-fold fusion predictions for training the reranking router.

## Repository Structure

- `notebooks/` — Research notebooks and experimental workflows.
- `src/scifact/` — Standalone SciFact implementation.
- `results/` — Experimental results and statistical analysis.
- `figures/` — Research visualizations.
- `requirements.txt` — Python dependencies.
- `CITATION.cff` — Citation metadata.
- `LICENSE` — Source code license.

## Technologies

Python, PyTorch, Sentence Transformers, CLIP, Scikit-learn, NumPy, Pandas, SciPy, BEIR and neural cross-encoders.

## Reproduction

### Installation

```bash
pip install -r requirements.txt
```

Dependencies are not fully pinned. The recorded latency benchmark environment is available in `results/latency/benchmark_environment.json`.

### SciFact Experiments

```bash
cd src/scifact
python uncertainty.py --train-limit 0 --test-limit 0
```

The implementation downloads BEIR SciFact and pretrained models, trains the router and generates evaluation metrics and statistical comparisons.

The notebook `02_scifact_verification.ipynb` documents the corresponding Google Colab workflow.

### Amazon ESCI Experiments

The exploratory notebook `01_original_experiments.ipynb` documents pilot experiments and multimodal index construction.

Obtain the original product catalogue from its authorized source and use the index-construction cells to generate `multimodal_index.zip`. The exact original catalogue URL and version are not established in this repository.

The final notebook `03_esci_crossfit_latency.ipynb` requires the multimodal index archive and `final_research_results.zip` from the earlier experimental workflow.

The notebook downloads the official [Amazon ESCI dataset](https://github.com/amazon-science/esci-data) and reconstructs the overlapping judged candidate pools.

Run the notebook sequentially in Google Colab, skipping the empty final cell.

## Evaluation Scope and Limitations

- ESCI experiments evaluate supplied judged candidate pools rather than full-catalogue retrieval.
- The selected ESCI subset contains relatively small candidate pools and is restricted by catalogue overlap.
- The ESCI test set was previously inspected and is not an independent confirmatory benchmark.
- Ensemble disagreement is an uncertainty proxy rather than a calibrated probability estimate.
- Random routing controls match query counts rather than candidate-pair counts.
- ESCI latency excludes catalogue search, network overhead and offline product encoding.
- SciFact component timings exclude router inference.
- The exploratory fusion results contain a mislabeled top-1 metric representing mean relevance grade rather than accuracy.
- Observed effectiveness differences do not establish statistical superiority or equivalence.

## Reproducibility Status

The repository contains experimental implementations, notebooks, aggregate results and research figures.

Notebook outputs have been removed for privacy and repository size. The packaged repository has not yet been independently rerun from a clean environment.

Full reproduction depends on access to the original product catalogue, intermediate artifacts, pretrained model revisions and the appropriate execution environment.

## Data and Licensing

The original research source code is licensed under the MIT License. See [LICENSE](LICENSE).

The accompanying research manuscript is excluded from the MIT License and remains copyrighted by Lakshmi Mayuri Kavya N, subject to any applicable institutional or publication agreements.

Third-party datasets, pretrained models and external libraries remain subject to their respective licenses and terms of use.

Raw product catalogues, product images, embeddings, query-level logs and serialized models are not distributed in this repository.

## Citation

If you reference this work, please cite:

Lakshmi Mayuri Kavya N. (2026). *Learning When to Rerank: An Empirical Study of Uncertainty-Aware Adaptive Retrieval and Multimodal Fusion.* Research manuscript.

Machine-readable citation information is available in `CITATION.cff`.

## Research Status

Independent research manuscript and experimental implementation. No claim of peer-reviewed publication is made.
