# celegans-neuro-rna

Python tools for prioritizing candidate affected neurons from *C. elegans* whole-worm bulk RNA-seq data using the CeNGEN single-cell expression atlas.

## Background

A single neuron class in *C. elegans* makes up roughly 0.03% of total whole-worm mRNA. Because of that dilution, standard binary tissue-enrichment tools often miss genuine neuronal changes or get swamped by somatic stress, cuticle, and housekeeping genes.

This package was built to screen L4 (and optional L1) bulk RNA-seq DEG tables across three steps:

1. **Neuron prioritization and marker audit (`scoring.py`)**
   * Collapses WormBase and CeNGEN sub-clusters (such as `AWC_ON`/`AWC_OFF`, `ASEL`/`ASER`, and numbered ventral cord motor neurons `VA1`–`VA12`) into ~115 canonical neuron classes.
   * Builds specificity-enriched gene signatures per neuron class to drop flat pan-neuronal housekeeping genes, and filters common whole-worm decoys (cuticle collagens/cuticlins, ER-stress/molting genes, systemic detox genes, and documented CeNGEN transgene-overexpression artifacts).
   * Flags candidate neurons using either depleted neuron-dominant exclusive markers (>=20% of nervous-system TPM), Hypergeometric enrichment (`Hyp_FDR_q`), or a 2,000-draw permutation test (`Score_FDR_q`) on a specificity-weighted score:

$$\text{Score}_n = \sum_{g \in D_n} \left( \frac{\text{TPM}_{g,n}}{\sum_{k} \text{TPM}_{k,n}} \times \frac{\text{TPM}_{g,n}}{\sum_{c} \text{TPM}_{g,c}} \times 10^4 \right) \cdot |\log_2\text{FC}_g|$$

2. **Pseudo-bulk detectability benchmark (`benchmark.py`)**
   * Simulates complete single-neuron loss across replicates with realistic biological dispersion and empirical null false-positive rates. This estimates whether a given neuron class is mathematically detectable in bulk sequencing (`High`, `Moderate`, or `Low / Blind Spot`).

3. **Regulatory and connectome context (`networks.py`)**
   * Tests enrichment across 20 canonical *C. elegans* terminal selector transcription factors (with Benjamini-Hochberg FDR) and reports each TF's own L1/L4 expression in the input data.
   * Maps top candidates onto the somatic chemical connectome and runs a 1,000-draw random-subgraph permutation test to check whether flagged neurons are wired together more densely than random somatic classes.

## Setup

```bash
git clone https://github.com/danterek05/celegans-neuro-rna.git
cd celegans-neuro-rna
pip install -e ".[dev]"
pytest
```

### CeNGEN reference matrix

Quantitative mode uses the L4 single-cell **Threshold 2** TPM matrix from [CeNGEN](https://www.cengen.org/downloads/) (Taylor et al., 2021). Download the CSV and either place it in a local `Data/` folder (auto-detected) or pass the file path via `cengen_tpm_path`. If no CeNGEN file is provided, the pipeline falls back to WormBase `tissue_enrichment_analysis` annotations weighted by wild-type CPM.

## Usage

```python
import pandas as pd
from celegans_neuro_rna import (
    run_neuron_diagnostic_pipeline,
    inspect_neuron,
    run_pseudobulk_detectability_benchmark,
    run_network_context_analysis,
)

l4_df = pd.read_csv("Data/your_L4_deg_table.csv")
l1_df = pd.read_csv("Data/your_L1_deg_table.csv")  # optional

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

## Limitations

* **Cannot prove cell death on its own:** Bulk RNA-seq cannot separate physical loss of a neuron from strong downregulation of its terminal effector genes. Treat flagged neurons as prioritized targets for fluorescent reporter imaging or behavioral assays.
* **Detectability blind spots:** Neurons that lack high-TPM, somatic-free marker genes will not clear bulk sequencing noise even if completely absent. Run `run_pseudobulk_detectability_benchmark()` before interpreting a negative result for a specific neuron class.
