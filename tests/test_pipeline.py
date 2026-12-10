import numpy as np
import pandas as pd
from celegans_neuro_rna.atlas import (
    canonicalize_neuron_name,
    bh_fdr,
    normalize_col_list,
    merge_deg_and_counts,
)
from celegans_neuro_rna.pathways import classify_pathway_text


def test_canonicalize_neuron_name():
    assert canonicalize_neuron_name("AWC_ON") == "AWC"
    assert canonicalize_neuron_name("ASEL WBbt:0006751") == "ASE"
    assert canonicalize_neuron_name("IL2_DV") == "IL2"
    assert canonicalize_neuron_name("VA11") == "VA"
    assert canonicalize_neuron_name("AS4") == "AS"
    assert canonicalize_neuron_name("VD_DD") == "VD_DD"
    assert canonicalize_neuron_name("ALA neuron") == "ALA"


def test_bh_fdr_monotonic_and_bounded():
    pvals = [0.001, 0.01, 0.04, 0.50]
    qvals = bh_fdr(pvals)
    assert len(qvals) == 4
    assert np.all((qvals >= 0.0) & (qvals <= 1.0))
    assert qvals[0] <= qvals[1] <= qvals[2] <= qvals[3]
    assert np.isclose(qvals[0], 0.004)


def test_pathway_classifier_priority_prevents_collisions():
    assert classify_pathway_text("nhr-116", desc="nuclear hormone receptor") == "5. Transcription & Chromatin"
    assert classify_pathway_text("hizr-1", desc="nuclear hormone receptor") == "5. Transcription & Chromatin"
    assert classify_pathway_text("ckr-2", mg_go="neuropeptide receptor activity") == "3. Receptors, GPCRs & Channels"
    assert classify_pathway_text("flp-24", desc="FMRF-like peptide") == "1. Neuropeptide & Secretory"
    assert classify_pathway_text("mod-5", desc="serotonin transporter") == "2. Synaptic & Neurotransmitter"
    assert classify_pathway_text("F44E5.4", desc="Hsp70 chaperone") == "6. Proteostasis & Stress"


def test_normalize_col_list():
    assert normalize_col_list("WT_mean") == ["WT_mean"]
    assert normalize_col_list(["WT_1", "WT_2"]) == ["WT_1", "WT_2"]
    assert normalize_col_list(None) is None


def test_merge_deg_and_counts_handles_deseq2_unnamed_and_index():
    # Typical R write.csv() export with Unnamed: 0 gene column
    deg_df = pd.DataFrame({
        "Unnamed: 0": ["WBGene00001467", "WBGene00003386"],
        "log2FoldChange": [-2.1, -1.2],
        "padj": [0.001, 0.02],
    })
    counts_df = pd.DataFrame(
        {"WT_1": [400, 40], "MUT_1": [100, 20]},
        index=pd.Index(["WBGene00001467", "WBGene00003386"], name="gene"),
    )
    merged = merge_deg_and_counts(deg_df, counts_df)
    assert list(merged["gene_id"]) == ["WBGene00001467", "WBGene00003386"]
    assert list(merged["WT_1"]) == [400, 40]
    assert list(merged["log2FoldChange"]) == [-2.1, -1.2]
