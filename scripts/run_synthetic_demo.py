"""
Generates a synthetic 3v3 whole-worm bulk RNA-seq DEG dataset from the public
CeNGEN Threshold 2 TPM matrix by simulating complete loss of target neuron
classes (default: ALA and BAG), then runs the full prioritization and
detectability pipeline to verify recovery.

Usage:
    python scripts/run_synthetic_demo.py --cengen Data/021821_medium_threshold2.csv
"""
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

from celegans_neuro_rna.atlas import (
    auto_find_cengen_csv,
    canonicalize_neuron_name,
    is_neuron_column,
    bh_fdr,
)
from celegans_neuro_rna import (
    run_neuron_diagnostic_pipeline,
    run_pseudobulk_detectability_benchmark,
)


def simulate_ablation_deg(cengen_df, target_neurons, n_reps=3, bio_disp=0.04, seed=42):
    """Simulates a 3v3 bulk RNA-seq DEG + count table with target neurons ablated."""
    rng = np.random.default_rng(seed)

    neuro_cols = [c for c in cengen_df.columns if is_neuron_column(c)]
    grouped = {}
    for col in neuro_cols:
        grouped.setdefault(canonicalize_neuron_name(col), []).append(col)

    canon_tpm = pd.DataFrame(
        {cls: cengen_df[cols].mean(axis=1) for cls, cols in grouped.items()},
        index=cengen_df.index,
    )
    canon_tpm = canon_tpm.groupby(level=0).mean()

    valid_targets = [t for t in target_neurons if t in canon_tpm.columns]
    if not valid_targets:
        raise ValueError(f"None of {target_neurons} found in CeNGEN columns.")

    total_tpm = canon_tpm.sum(axis=1)
    keep = total_tpm > 0
    canon_tpm = canon_tpm.loc[keep]
    total_tpm = total_tpm.loc[keep]

    target_tpm = canon_tpm[valid_targets].sum(axis=1)
    ablated_share = (target_tpm / total_tpm).clip(0.0, 0.95).values

    # Scale wild-type bulk mean counts proportionally to total CeNGEN TPM
    wt_mean = np.clip(0.12 * total_tpm.values, 2.0, 2000.0)
    mut_mean = wt_mean * (1.0 - 0.90 * ablated_share)

    shape = 1.0 / bio_disp
    wt_counts = rng.poisson(
        np.clip(rng.gamma(shape, wt_mean[:, None] / shape, size=(len(wt_mean), n_reps)), 0.01, 1e7)
    )
    mut_counts = rng.poisson(
        np.clip(rng.gamma(shape, np.maximum(mut_mean[:, None], 0.05) / shape, size=(len(mut_mean), n_reps)), 0.01, 1e7)
    )

    wt_m = wt_counts.mean(axis=1) + 0.5
    mut_m = mut_counts.mean(axis=1) + 0.5
    log2fc = np.log2(mut_m / wt_m)
    se = np.sqrt((bio_disp + 1.0 / wt_m + bio_disp + 1.0 / mut_m) / n_reps) / np.log(2.0)
    pvals = 2.0 * norm.sf(np.abs(log2fc / np.maximum(se, 1e-4)))
    padj = bh_fdr(pvals)

    data = {
        "gene_id": canon_tpm.index.astype(str),
        "log2FoldChange": log2fc,
        "pvalue": pvals,
        "padj": padj,
    }
    for i in range(n_reps):
        data[f"WT_{i + 1}"] = wt_counts[:, i]
    for i in range(n_reps):
        data[f"MUT_{i + 1}"] = mut_counts[:, i]

    return pd.DataFrame(data), valid_targets


def main():
    parser = argparse.ArgumentParser(description="Run synthetic CeNGEN ablation demo.")
    parser.add_argument("--cengen", default=None, help="Path to CeNGEN Threshold 2 TPM CSV.")
    parser.add_argument("--targets", nargs="+", default=["ALA", "BAG"], help="Neuron classes to ablate in silico.")
    parser.add_argument("--plot", action="store_true", help="Display matplotlib figures.")
    args = parser.parse_args()

    cengen_df = auto_find_cengen_csv(explicit_path=args.cengen, search_dir="Data")
    if cengen_df is None:
        print(
            "No CeNGEN Threshold 2 CSV found. Download it from https://www.cengen.org/downloads/ "
            "and pass --cengen path/to/021821_medium_threshold2.csv"
        )
        sys.exit(1)

    print(f"\nSimulating 3v3 bulk RNA-seq ablation of: {args.targets}")
    synth_df, valid_targets = simulate_ablation_deg(cengen_df, args.targets)

    results = run_neuron_diagnostic_pipeline(
        l4_df=synth_df,
        wt_l4_cols=["WT_1", "WT_2", "WT_3"],
        mut_l4_cols=["MUT_1", "MUT_2", "MUT_3"],
        cengen_tpm_path=args.cengen,
        plot_heatmap=args.plot,
    )
    run_pseudobulk_detectability_benchmark(results, n_sims=30, n_reps=3, plot=args.plot)

    flagged = set(results["master_df"]["Neuron"])
    recovered = [t for t in valid_targets if t in flagged]
    print(f"\nDemo check: recovered {recovered} out of simulated targets {valid_targets}.")


if __name__ == "__main__":
    main()
