# Learning When to Rerank

An empirical study of uncertainty-aware adaptive retrieval and multimodal fusion. Author: Lakshmi Mayuri Kavya N.

## Results

ESCI cross-fitted experiment (161 test queries, supplied judged candidate pools):

| Policy | NDCG@10 | CE pairs | Mean CPU latency (ms) |
|---|---:|---:|---:|
| Never rerank | 0.90560 | 0 | 109.23 |
| Always rerank | 0.91416 | 506 | 267.90 |
| Uncertainty (penalty 0.05) | 0.90731 | 79 | 205.99 |

Selective reranking reduced pair count by 84.39% and mean candidate-ranking latency by 23.11%. None of 18 ESCI comparisons was significant after Bonferroni correction. Matched-query random routing achieved similar effectiveness. These are descriptive findings, not equivalence or superiority claims.

SciFact (300 test queries): always RRF 0.68411, always rerank 0.68589, adaptive penalty 0.1 0.69200 with 11.67% of queries reranked. No corrected significant differences. SciFact component timings exclude router inference.

## Reproduction

Install dependencies with `pip install -r requirements.txt`. Dependencies are not fully pinned; recorded latency environment is in `results/latency/benchmark_environment.json`.

### SciFact

From `src/scifact`, run `python uncertainty.py --train-limit 0 --test-limit 0`. The script downloads BEIR SciFact and pretrained models, trains the router and writes metrics and significance results. The notebook `02_scifact_verification.ipynb` records the Colab workflow; the standalone script avoids the upload step.

### ESCI

The original exploratory notebook `01_original_experiments.ipynb` includes pilot runs, recovery cells and index construction. It is a historical record, not a clean run-all workflow. Obtain the original product catalogue from its authorized source (not included); use its index-construction cells to generate `multimodal_index.zip`. The exact original catalogue download URL/version is not established in this package. The final notebook `03_esci_crossfit_latency.ipynb` expects that index archive and `final_research_results.zip` from the earlier run (or the author's private copies). Upload these in its first cell. It downloads the official ESCI examples from https://github.com/amazon-science/esci-data and reconstructs the overlapping judged candidate pools. Run sequentially, skipping the empty final cell. Original notebooks are Colab-specific and include upload/download operations. Outputs were stripped for privacy and size; summary results are provided separately.

The development/validation/test split contains 364/92/161 queries. Five-fold out-of-fold fusion predictions train the router. The validation set selects the cross-encoder blend and routing thresholds. Tree disagreement is an uncertainty proxy, not calibrated uncertainty. The ESCI test set was previously inspected and is not a fresh confirmatory benchmark. Candidate pools are small and selected by overlap; results do not measure full-catalogue retrieval. The random controls match query counts, not candidate-pair counts. Latency excludes catalogue search, network and offline product encoding. Original fusion results include a mislabeled top-1 metric (mean relevance grade); do not interpret it as accuracy.

## Data and licensing

Raw catalogues, images, embeddings, query-level logs and serialized models are deliberately excluded from this public-upload candidate. Obtain data under the respective source terms. No software license has been selected by the author; no redistribution license is implied. Review data provenance, third-party terms and affiliation before publishing. Aggregate results and figures are included for author review.

## Verification status

Packaged from supplied notebooks, scripts and result archives. The repository has not been rerun from a clean environment. Exact reproducibility depends on access to the original catalogue, model revisions and environment. No claim of peer review or publication is made.
