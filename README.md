# celegans-neuro-rna

Quantitative single-cell-backed neuronal circuit prioritization, bulk detectability benchmarking, and regulatory/connectome context analysis for *C. elegans* whole-worm bulk RNA-seq.

## What It Does

Whole-worm bulk RNA-seq mixes 302 neurons with ~2,700 non-neuronal cells, creating severe dilution for single-neuron transcripts. Rather than making uncalibrated binary cell-death claims, `celegans-neuro-rna` provides three modular stages:

1. **Quantitative Prioritization & Marker Auditing (`scoring.py`):**
   * Collapses CeNGEN / WormBase clusters into canonical *C. elegans* neuron classes (~115 classes).
   * Builds specificity-enriched neuronal signatures (removing flat pan-neuronal housekeeping genes) and filters cuticle, ER-stress/molting, systemic detoxification, and documented CeNGEN transgene-overexpression artifacts.
   * Evaluates each neuron class via a disjunctive union of:
     * **Stage 1:** Depleted neuron-dominant exclusive markers ($\ge 20\%$ nervous-system TPM).
     * **Stage 2:** Exact Hypergeometric over-representation (`Hyp_FDR_q`) plus a 2,000-draw empirical permutation test (`Score_FDR_q`) on the specificity-weighted Two-Ratio score:
       $$\text{Score}_n = \sum_{g \in D_n} \left( \frac{\text{TPM}_{g,n}}{\sum_{k} \text{TPM}_{k,n}} \times \frac{\text{TPM}_{g,n}}{\sum_{c} \text{TPM}_{g,c}} \times 10^4 \right) \cdot |\text{Log}_2\text{FC}_g|$$
2. **In Silico Pseudo-Bulk Ablation Benchmark (`benchmark.py`):**
   * Simulates 100% single-neuron ablation under negative-binomial replicate dispersion and empirical null false-positive rates to quantify each neuron's mathematical bulk detectability (`High`, `Moderate`, or `Low / Blind Spot`).
3. **Regulatory & Connectome Context (`networks.py`):**
   * Tests Benjamini-Hochberg FDR enrichment across 20 canonical *C. elegans* terminal selector transcription factors alongside each TF's own L1/L4 expression.
   * Overlays flagged neurons onto the somatic chemical connectome with a 1,000-draw random-subgraph permutation test (`Perm p`) and renders a terminal selector bipartite regulatory graph.

## Installation

```bash
git clone https://github.com/danterek05/celegans-neuro-rna.git
cd celegans-neuro-rna
pip install -e ".[dev]"
pytest
```

## Reference Atlas Setup (Recommended)

For quantitative `CeNGEN_Quantitative_TPM` mode:
1. Download the **Threshold 2** L4 single-cell TPM CSV from [CeNGEN Downloads](https://www.cengen.org/downloads/) (Taylor et al., 2021).
2. Place it in a local `Data/` directory (auto-detected) or pass its path via `cengen_tpm_path=...`. If omitted, the pipeline automatically falls back to WormBase `tissue_enrichment_analysis` binary annotations + wild-type CPM.

## Quickstart

```python
import pandas as pd
from celegans_neuro_rna import (
    run_neuron_diagnostic_pipeline,
    inspect_neuron,
    run_pseudobulk_detectability_benchmark,
    run_network_context_analysis,
)

l4_df = pd.read_csv("Data/your_L4_deg_table.csv")
l1_df = pd.read_csv("Data/your_L1_deg_table.csv")  # Optional

results = run_neuron_diagnostic_pipeline(
    l4_df=l4_df,
    wt_l4_cols=["WT_1", "WT_2", "WT_3"],
    mut_l4_cols=["MUT_1", "MUT_2", "MUT_3"],
    l1_df=l1_df,
    wt_l1_cols=["WT_L1_1", "WT_L1_2", "WT_L1_3"],
    mut_l1_cols=["MUT_L1_1", "MUT_L1_2", "MUT_L1_3"],
    cengen_tpm_path="Data/021821_medium_threshold2.csv",
)

inspect_neuron("ALA", results)
bench_df = run_pseudobulk_detectability_benchmark(results, n_sims=50)
net_results = run_network_context_analysis(results, l4_df=l4_df, l1_df=l1_df)
```

## Methodological Scope & Limitations

* **Hypothesis Prioritization, Not Proof of Cell Death:** Because a single neuron contributes roughly $0.03\%$ of whole-worm mRNA, bulk RNA-seq cannot independently distinguish cell loss from terminal-fate repression. Always validate top candidates with fluorescent transcriptional reporters or behavioral assays.
* **Single-Cell Detectability Blind Spots:** Neurons lacking high-TPM, somatic-free marker transcripts will sit below bulk sequencing detection limits—use `run_pseudobulk_detectability_benchmark()` to check whether a specific neuron of interest is mathematically detectable before interpreting a negative result.
