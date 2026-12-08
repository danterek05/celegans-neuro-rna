import numpy as np
from celegans_neuro_rna.atlas import canonicalize_neuron_name, bh_fdr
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
    # Nuclear hormone receptors must not collide with neuropeptides
    assert classify_pathway_text("nhr-116", desc="nuclear hormone receptor") == "5. Transcription & Chromatin"
    assert classify_pathway_text("hizr-1", desc="nuclear hormone receptor") == "5. Transcription & Chromatin"
    # Neuropeptide GPCRs must classify as Receptors, not Neuropeptides
    assert classify_pathway_text("ckr-2", mg_go="neuropeptide receptor activity") == "3. Receptors, GPCRs & Channels"
    # True neuropeptides and synaptic genes
    assert classify_pathway_text("flp-24", desc="FMRF-like peptide") == "1. Neuropeptide & Secretory"
    assert classify_pathway_text("mod-5", desc="serotonin transporter") == "2. Synaptic & Neurotransmitter"
    assert classify_pathway_text("F44E5.4", desc="Hsp70 chaperone") == "6. Proteostasis & Stress"
