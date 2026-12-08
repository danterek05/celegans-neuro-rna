import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import hypergeom

try:
    from IPython.display import display
except ImportError:
    display = print


def run_pseudobulk_detectability_benchmark(
    results,
    n_sims=50,
    n_reps=3,
    seed=42,
    extra_neurons=None,
    plot=True,
):
    """
    Aligned In Silico Pseudo-Bulk Ablation Benchmark:
    Tests single-neuron ablation recovery using the exact Stage 1 exclusive marker rule,
    Stage 2 Hypergeometric count rule, and Stage 2 quantitative Two_Ratio_Score (p < 0.01) rule.
    """
    rng = np.random.default_rng(seed)
    enriched_mat = results["enriched_mat"]
    enriched_univ = results["enriched_univ_set"]
    canon_row_sum = results["canon_row_sum"]
    bulk_somatic = results["bulk_somatic_hits"]
    cengen_tpm = results["cengen_canon_tpm"]
    cengen_som = results["cengen_somatic_sum"]
    cg_within = results["cg_within"]
    cg_across = results["cg_across"]
    null_score_p99 = results["null_score_p99"]
    wb_wt_reads = results["wb_wt_reads"]
    wb_log2_cpm = results["wb_log2_cpm"]
    strict_excl_set = results["strict_excl_set"]
    M_univ = results["M_univ"]
    down_fc_cut = results["params"]["down_fc_cut"]
    severe_fc = results["params"]["severe_lowcnt_fc"]
    min_lowcnt_r = results["params"]["min_lowcnt_wt_reads"]
    excl_share_cut = results["params"].get("cengen_excl_share", 0.20)
    bio_disp = 0.06  # ~25% biological CV across whole-worm replicates

    sample_reads = np.array([wb_wt_reads[w] for w in enriched_univ if wb_wt_reads.get(w, 0.0) >= 5.0], dtype=float)
    n_null = min(len(sample_reads), 10000)
    null_r = rng.choice(sample_reads, size=n_null, replace=True)
    wt_shape = 1.0 / bio_disp
    n_wt = rng.poisson(np.clip(rng.gamma(wt_shape, null_r[:, None] / wt_shape, size=(n_null, n_reps)), 0.01, 1e7))
    n_mt = rng.poisson(np.clip(rng.gamma(wt_shape, null_r[:, None] / wt_shape, size=(n_null, n_reps)), 0.01, 1e7))
    n_wt_m, n_mt_m = n_wt.mean(axis=1) + 0.5, n_mt.mean(axis=1) + 0.5
    n_fc = np.log2(n_mt_m / n_wt_m)
    n_se = np.sqrt((bio_disp + 1.0 / n_wt_m + bio_disp + 1.0 / n_mt_m) / n_reps) / np.log(2.0)
    p_fp_null = max(float(np.mean((n_fc <= down_fc_cut) & ((n_fc / np.maximum(n_se, 1e-4)) <= -2.5))), 0.001)

    neurons_to_bench = list(results["master_df"]["Neuron"].tolist())
    if extra_neurons:
        for n in extra_neurons:
            if n in enriched_mat.columns and n not in neurons_to_bench:
                neurons_to_bench.append(n)

    bench_rows = []
    for n_cls in neurons_to_bench:
        cls_wbs = [w for w in enriched_mat.index[enriched_mat[n_cls] > 0] if w in enriched_univ and wb_wt_reads.get(w, 0.0) >= 5.0]
        N_cls = len(cls_wbs)
        if N_cls < 5:
            bench_rows.append({
                "Neuron": n_cls, "Detectable_Genes_Expected": 0.0,
                "Sim_Recovery_Pct": 0.0, "Bulk_Detectability": "Low / Blind Spot (<35%)",
            })
            continue

        wt_vec = np.array([wb_wt_reads[w] for w in cls_wbs], dtype=float)
        if cg_across is not None:
            is_strict = np.array([(w in strict_excl_set and float(cg_across.loc[w, n_cls]) >= excl_share_cut) for w in cls_wbs], dtype=bool)
        else:
            is_strict = np.array([w in strict_excl_set for w in cls_wbs], dtype=bool)

        budget = max(sum(wb_log2_cpm.get(w, 1.0) for w in cls_wbs), 1.0)
        f_vec = np.zeros(N_cls, dtype=float)
        w_score_base = np.zeros(N_cls, dtype=float)

        for i, w in enumerate(cls_wbs):
            som_n = float(bulk_somatic.loc[w])
            if cg_across is not None and w in cg_across.index:
                neur_share = float(cg_across.loc[w, n_cls])
                som_pen = 0.0 if cengen_som is not None else 6.0 * som_n
                f_vec[i] = neur_share / (1.0 + som_pen)
                w_score_base[i] = float(cg_within.loc[w, n_cls]) * neur_share * 10000.0
            else:
                unannot_pen = 3.0 if (wb_wt_reads[w] > 200.0 and som_n == 0) else 0.0
                f_vec[i] = 1.0 / (float(canon_row_sum.loc[w]) + 8.0 * som_n + unannot_pen)
                w_score_base[i] = (wb_log2_cpm.get(w, 2.0) / budget) * (1.0 / max(float(canon_row_sum.loc[w]), 1.0)) * 1000.0

        f_vec = np.clip(f_vec, 0.0, 0.90)
        mut_mean_vec = wt_vec * (1.0 - f_vec)
        score_p99_cut = null_score_p99.get(n_cls, np.inf)

        recovered = 0
        expected_hits_list = []
        for _ in range(n_sims):
            wt_counts = rng.poisson(np.clip(rng.gamma(wt_shape, wt_vec[:, None] / wt_shape, size=(N_cls, n_reps)), 0.01, 1e7))
            mut_counts = rng.poisson(np.clip(rng.gamma(wt_shape, np.maximum(mut_mean_vec[:, None], 0.05) / wt_shape, size=(N_cls, n_reps)), 0.01, 1e7))

            wt_m = wt_counts.mean(axis=1) + 0.5
            mut_m = mut_counts.mean(axis=1) + 0.5
            sim_fc = np.log2(mut_m / wt_m)
            se = np.sqrt((bio_disp + 1.0 / wt_m + bio_disp + 1.0 / mut_m) / n_reps) / np.log(2.0)
            z_stat = sim_fc / np.maximum(se, 1e-4)
            sig_down = (sim_fc <= down_fc_cut) & (z_stat <= -2.5)

            s1_strict_hits = int(np.sum(is_strict & (sig_down | ((sim_fc <= severe_fc) & (wt_vec >= min_lowcnt_r)))))
            s1_severe_single = bool(np.any(is_strict & sig_down & (sim_fc <= -1.0)))
            s1_hit = (s1_strict_hits >= 2) or (s1_strict_hits == 1 and s1_severe_single)

            s2_hits = int(np.sum(sig_down))
            expected_hits_list.append(s2_hits)
            bg_fp_hits = int(rng.binomial(max(M_univ - N_cls, 1), p_fp_null))
            K_sim_total = s2_hits + bg_fp_hits
            sim_hyp_p = float(hypergeom.sf(s2_hits - 1, M_univ, K_sim_total, N_cls)) if s2_hits > 0 else 1.0
            s2_count_hit = (s2_hits >= 4) and (sim_hyp_p < 0.05)

            sim_score = float(np.sum(w_score_base[sig_down] * np.abs(sim_fc[sig_down])))
            s2_score_hit = (s2_hits >= 2) and (sim_score >= score_p99_cut)

            if s1_hit or s2_count_hit or s2_score_hit:
                recovered += 1

        rec_pct = round(100.0 * recovered / n_sims, 1)
        det_label = "High (>=75%)" if rec_pct >= 75.0 else ("Moderate (35-74%)" if rec_pct >= 35.0 else "Low / Blind Spot (<35%)")
        bench_rows.append({
            "Neuron": n_cls,
            "Detectable_Genes_Expected": round(float(np.mean(expected_hits_list)), 1),
            "Sim_Recovery_Pct": rec_pct,
            "Bulk_Detectability": det_label,
        })

    bench_df = pd.DataFrame(bench_rows)
    merged = results["master_df"].drop(
        columns=["Detectable_Genes_Expected", "Sim_Recovery_Pct", "Bulk_Detectability"], errors="ignore"
    ).merge(bench_df, on="Neuron", how="left")
    results["master_df"] = merged
    results["benchmark_df"] = bench_df

    mode_note = "Quantitative CeNGEN" if cengen_tpm is not None else "WormBase Estimate"
    print("=" * 115)
    print(f"UNIFIED SINGLE-ABLATION BENCHMARK ({n_sims} SIMS, {n_reps}v{n_reps} REPS | Null FP={100*p_fp_null:.2f}% | {mode_note})")
    print("=" * 115)
    cols_view = [
        "Neuron", "Evidence_Tier", "Bulk_Detectability", "Sim_Recovery_Pct",
        "Detectable_Genes_Expected", "Two_Ratio_Score", "Score_FDR_q", "Enriched_Down", "Hyp_FDR_q",
    ]
    display(merged[cols_view].head(30))

    if plot and len(merged) > 0:
        plot_df = merged.head(20).sort_values(by="Sim_Recovery_Pct", ascending=True)
        color_map = {"High (>=75%)": "#2a9d8f", "Moderate (35-74%)": "#e9c46a", "Low / Blind Spot (<35%)": "#e76f51"}
        plt.figure(figsize=(9, 5.5))
        plt.barh(plot_df["Neuron"], plot_df["Sim_Recovery_Pct"], color=[color_map[c] for c in plot_df["Bulk_Detectability"]])
        plt.axvline(75, color="black", linestyle="--", linewidth=0.9, label="High Detectability (75%)")
        plt.axvline(35, color="gray", linestyle=":", linewidth=0.9, label="Blind Spot Cutoff (35%)")
        plt.xlabel("Simulated Single-Neuron Ablation Recovery Rate (%)")
        plt.ylabel("Flagged Neuron Class")
        plt.title(f"Bulk RNA-Seq Mathematical Detectability ({mode_note})")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    return bench_df
