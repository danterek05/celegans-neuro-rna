import os
import re
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
import tissue_enrichment_analysis as ea
import mygene

from .atlas import (
    NEURON_PREFIXES,
    CENGEN_TRANSGENE_ARTIFACTS,
    canonicalize_neuron_name,
    bh_fdr,
    is_neuron_column,
    auto_find_cengen_csv,
    normalize_col_list,
    merge_deg_and_counts,
)
from .pathways import build_pathway_map

try:
    from IPython.display import display
except ImportError:
    display = print


def run_neuron_diagnostic_pipeline(
    l4_df,
    wt_l4_cols,
    mut_l4_cols,
    l1_df=None,
    wt_l1_cols=None,
    mut_l1_cols=None,
    counts_l4_df=None,
    counts_l1_df=None,
    cengen_tpm_path=None,
    gene_col="gene_id",
    fc_col="log2FoldChange",
    padj_col="padj",
    padj_cut=0.05,
    down_fc_cut=-0.58,
    severe_lowcnt_fc=-1.50,
    min_wt_reads=5.0,
    min_lowcnt_wt_reads=10.0,
    max_excl_wt_reads_wb=1000.0,
    cengen_enrich_fold=3.5,
    cengen_min_tpm=15.0,
    cengen_excl_share=0.20,
    n_score_perms=2000,
    fdr_q_cut=0.10,
    exclude_stress_decoys=True,
    exclude_systemic_detox=True,
    cache_file="wormbase_id_cache.json",
    plot_heatmap=True,
    seed=42,
):
    """
    Mutant-agnostic C. elegans Bulk RNA-seq Neuronal Prioritization & Pathway Diagnostics.
    Combines quantitative CeNGEN specificity ratios (or WormBase fallback), empirical
    Two-Ratio score permutation FDR, Hypergeometric count FDR, and exclusive marker auditing.
    """
    print("=" * 115)
    print("STAGE 1 & 2: QUANTITATIVE CeNGEN NEURON PRIORITIZATION (SCORE + COUNT BH-FDR) & PATHWAY MAPPING")
    print("=" * 115)

    # 1. Normalize column specs, optionally merge separate count matrices, and clean DEG tables
    wt_l4_cols = normalize_col_list(wt_l4_cols)
    mut_l4_cols = normalize_col_list(mut_l4_cols)
    wt_l1_cols = normalize_col_list(wt_l1_cols)
    mut_l1_cols = normalize_col_list(mut_l1_cols)
    if counts_l4_df is not None:
        l4_df = merge_deg_and_counts(
            l4_df, counts_l4_df,
            deg_gene_col=(gene_col if gene_col in l4_df.columns else None),
            out_gene_col=gene_col,
        )
    if l1_df is not None and counts_l1_df is not None:
        l1_df = merge_deg_and_counts(
            l1_df, counts_l1_df,
            deg_gene_col=(gene_col if gene_col in l1_df.columns else None),
            out_gene_col=gene_col,
        )
    l4_clean = (
        l4_df[l4_df[gene_col] != "not found"]
        .dropna(subset=[gene_col])
        .drop_duplicates(subset=gene_col)
        .set_index(gene_col)
    )
    wt_l4_raw = l4_clean[wt_l4_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    mut_l4_raw = l4_clean[mut_l4_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    wt_l4_reads = wt_l4_raw.mean(axis=1)
    mut_l4_reads = mut_l4_raw.mean(axis=1)
    wt_l4_cpm = ((wt_l4_raw / wt_l4_raw.sum(axis=0).replace(0, 1.0)) * 1_000_000.0).mean(axis=1)

    has_l1 = (l1_df is not None) and (wt_l1_cols is not None) and (mut_l1_cols is not None)
    if has_l1:
        l1_clean = (
            l1_df[l1_df[gene_col] != "not found"]
            .dropna(subset=[gene_col])
            .drop_duplicates(subset=gene_col)
            .set_index(gene_col)
        )
        wt_l1_raw = l1_clean[wt_l1_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        wt_l1_reads = wt_l1_raw.mean(axis=1)
        wt_l1_cpm = ((wt_l1_raw / wt_l1_raw.sum(axis=0).replace(0, 1.0)) * 1_000_000.0).mean(axis=1)
        wt_max_cpm = pd.concat([wt_l4_cpm, wt_l1_cpm], axis=1).max(axis=1).fillna(0.0)
    else:
        l1_clean = None
        wt_l1_reads = None
        wt_max_cpm = wt_l4_cpm

    # 2. Load WormBase Dictionaries + Optional Full CeNGEN TPM Matrix
    tissue_dict = ea.fetch_dictionary("tissue")
    go_dict = ea.fetch_dictionary("go")
    mg = mygene.MyGeneInfo()

    all_t_cols = [c for c in tissue_dict.columns if c != "wbid"]
    glial_exclude = ("socket", "sheath", "soDL", "soDR", "soVL", "soVR", "shL", "shR", "shDL", "shDR")

    complete_neuro_cols = []
    for c in all_t_cols:
        name_part = c.split(" WBbt:")[0].strip()
        if any(g.lower() in name_part.lower() for g in glial_exclude):
            continue
        if any(re.match(rf"^{p}(\b|[0-9]|DL|DR|VL|VR|D|V|L|R|[-_])", name_part) for p in NEURON_PREFIXES):
            if not any(u in name_part.lower() for u in ("anterior", "dorsal", "ventral", "amphid sensillum", "phasmid sensillum")):
                complete_neuro_cols.append(c)

    raw_neuro_mat = tissue_dict.set_index("wbid")[complete_neuro_cols]
    wb_grouped = {}
    for c in complete_neuro_cols:
        wb_grouped.setdefault(canonicalize_neuron_name(c), []).append(c)
    wb_canon_mat = pd.DataFrame(
        {cls: raw_neuro_mat[cols].max(axis=1) for cls, cols in wb_grouped.items()},
        index=tissue_dict["wbid"],
    )

    major_somatic_cols = [
        c for c in all_t_cols
        if c not in complete_neuro_cols
        and not any(ok in c.lower() for ok in ("neuron", "nervous system", "ganglion"))
        and any(s in c.lower() for s in (
            "intestin", "hypoderm", "hyp7", "body wall", "musculature", "germ line", "gonad", "oocyte", "sperm"
        ))
    ]
    bulk_somatic_hits = tissue_dict.set_index("wbid")[major_somatic_cols].sum(axis=1)

    wb_meta_cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            wb_meta_cache = json.load(f)

    cengen_raw_tpm = auto_find_cengen_csv(explicit_path=cengen_tpm_path, search_dir="Data")
    cengen_canon_tpm = None
    cengen_somatic_sum = None

    if cengen_raw_tpm is not None:
        idx_strs = cengen_raw_tpm.index.astype(str)
        if not idx_strs.str.startswith("WBGene").mean() > 0.5:
            rev_map = {}
            for wb, info in wb_meta_cache.items():
                rev_map[info.get("symbol", "")] = wb
                for cand in info.get("cands", []):
                    rev_map.setdefault(cand, wb)
            unmapped_syms = [s for s in idx_strs if s not in rev_map]
            if unmapped_syms:
                print(f"[Atlas] Mapping {len(unmapped_syms)} CeNGEN gene symbols to WBGene IDs...")
                for start in range(0, len(unmapped_syms), 1000):
                    q_hits = mg.querymany(
                        unmapped_syms[start:start + 1000],
                        scopes="symbol,locus_tag,alias",
                        fields="WormBase,ensembl.gene",
                        species=6239,
                        verbose=False,
                    )
                    for h in q_hits:
                        q = h.get("query")
                        wb = h.get("WormBase")
                        if not wb:
                            ens = h.get("ensembl")
                            wb = ens[0].get("gene") if isinstance(ens, list) else (ens.get("gene") if isinstance(ens, dict) else None)
                        if isinstance(wb, list):
                            wb = wb[0]
                        if wb and str(wb).startswith("WBGene"):
                            rev_map[q] = wb
            mapped_idx = [rev_map.get(s, None) for s in idx_strs]
            cengen_raw_tpm = cengen_raw_tpm.assign(_wb=mapped_idx).dropna(subset=["_wb"]).groupby("_wb").mean()

        cg_neuro_cols = [c for c in cengen_raw_tpm.columns if is_neuron_column(c)]
        cg_som_cols = [c for c in cengen_raw_tpm.columns if c not in cg_neuro_cols]

        cg_grouped = {}
        for col in cg_neuro_cols:
            cg_grouped.setdefault(canonicalize_neuron_name(col), []).append(col)
        cengen_canon_tpm = pd.DataFrame(
            {cls: cengen_raw_tpm[cols].mean(axis=1) for cls, cols in cg_grouped.items()},
            index=cengen_raw_tpm.index,
        )
        if cg_som_cols:
            cengen_somatic_sum = cengen_raw_tpm[cg_som_cols].sum(axis=1)

        canon_mat = (cengen_canon_tpm > 0).astype(int)
        bulk_somatic_hits = bulk_somatic_hits.reindex(canon_mat.index).fillna(0)
        atlas_mode = "CeNGEN_Quantitative_TPM"

        cg_within = cengen_canon_tpm.div(cengen_canon_tpm.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0)
        denom_across = cengen_canon_tpm.sum(axis=1) + (cengen_somatic_sum if cengen_somatic_sum is not None else 0.0)
        cg_across = cengen_canon_tpm.div(denom_across.replace(0, np.nan), axis=0).fillna(0.0)

        n_classes = cengen_canon_tpm.shape[1]
        min_enrich_share = cengen_enrich_fold / max(n_classes, 1)
        enriched_mat = (
            ((cg_across >= min_enrich_share) & (cengen_canon_tpm >= cengen_min_tpm))
            | ((cg_across >= 0.25) & (cengen_canon_tpm > 0))
        ).astype(int)

        peak_tpm = cengen_canon_tpm.max(axis=1).replace(0, np.nan)
        dom_class_count = cengen_canon_tpm.ge(0.15 * peak_tpm, axis=0).sum(axis=1)
    else:
        canon_mat = wb_canon_mat
        enriched_mat = wb_canon_mat
        atlas_mode = "WormBase_Binary_Plus_WT_CPM"
        cg_within, cg_across = None, None
        dom_class_count = canon_mat.sum(axis=1)

    canon_row_sum = canon_mat.sum(axis=1)
    enriched_row_sum = enriched_mat.sum(axis=1)
    neuron_purity = (canon_row_sum / (canon_row_sum + bulk_somatic_hits).replace(0, np.nan)).fillna(0.0)

    # 3. Cached WormBase ID Mapping
    all_neuro_wbids = canon_mat.index[canon_row_sum > 0].tolist()
    uncached_wbids = [w for w in all_neuro_wbids if w not in wb_meta_cache]
    if uncached_wbids:
        print(f"[Mapping] Caching {len(uncached_wbids)} neuronal gene IDs...")
        for start in range(0, len(uncached_wbids), 1000):
            batch = uncached_wbids[start:start + 1000]
            hits = mg.getgenes(batch, fields="symbol,locus_tag,other_names", species=6239, verbose=False)
            for h in hits:
                wb = h.get("query")
                if not wb:
                    continue
                sym = h.get("symbol", "")
                loc = str(h.get("locus_tag", ""))
                loc_clean = loc[5:] if loc.startswith("CELE_") else loc
                others = h.get("other_names", [])
                if isinstance(others, str):
                    others = [others]
                cands = [x for x in ([loc_clean, sym] + list(others)) if x]
                wb_meta_cache[wb] = {"symbol": sym if sym else (loc_clean or wb), "cands": list(dict.fromkeys(cands))}
        with open(cache_file, "w") as f:
            json.dump(wb_meta_cache, f)

    l4_idx_set = set(l4_clean.index)
    wb_to_seq, wb_to_pub = {}, {}
    for wb in all_neuro_wbids:
        info = wb_meta_cache.get(wb, {})
        wb_to_pub[wb] = info.get("symbol", str(wb))
        for cand in info.get("cands", []) + [wb]:
            if cand in l4_idx_set:
                wb_to_seq[wb] = cand
                break

    # 4. Build Non-Decoy Gene Lookups
    base_decoys = ("col-", "cut-", "cutl-", "hsp-", "msp-", "ssq-", "spe-", "fer-")
    stress_decoys = ("abu-", "pqn-", "idpc-", "idpb-", "idpa-", "idpp-") if exclude_stress_decoys else ()
    detox_decoys = ("ugt-", "cyp-", "gst-", "pgp-", "pugs-", "daf-9") if exclude_systemic_detox else ()
    detox_exact = {"f44e5.4", "f44e5.5"} if exclude_systemic_detox else set()
    cengen_oe_exact = CENGEN_TRANSGENE_ARTIFACTS if cengen_canon_tpm is not None else set()
    decoy_prefixes = base_decoys + stress_decoys + detox_decoys

    wb_l4_fc, wb_l4_padj, wb_wt_reads, wb_mut_reads, wb_wt_cpm = {}, {}, {}, {}, {}
    wb_l1_fc, wb_l1_padj, wb_l1_wt_reads = {}, {}, {}

    for wb, seq in wb_to_seq.items():
        pub_low = str(wb_to_pub.get(wb, seq)).lower()
        if pub_low.startswith(decoy_prefixes) or pub_low in detox_exact or pub_low in cengen_oe_exact:
            continue
        fc4 = l4_clean.loc[seq, fc_col]
        if pd.isna(fc4):
            continue
        p4 = l4_clean.loc[seq, padj_col]
        wb_l4_fc[wb] = float(fc4)
        wb_l4_padj[wb] = float(p4) if pd.notna(p4) else np.nan
        wb_wt_reads[wb] = float(wt_l4_reads.loc[seq])
        wb_mut_reads[wb] = float(mut_l4_reads.loc[seq])
        wb_wt_cpm[wb] = float(wt_max_cpm.loc[seq]) if seq in wt_max_cpm.index else 0.0
        if has_l1 and seq in l1_clean.index and pd.notna(l1_clean.loc[seq, fc_col]):
            wb_l1_fc[wb] = float(l1_clean.loc[seq, fc_col])
            p1 = l1_clean.loc[seq, padj_col]
            wb_l1_padj[wb] = float(p1) if pd.notna(p1) else np.nan
            wb_l1_wt_reads[wb] = float(wt_l1_reads.loc[seq]) if seq in wt_l1_reads.index else 0.0
        else:
            wb_l1_fc[wb] = 0.0
            wb_l1_padj[wb] = np.nan
            wb_l1_wt_reads[wb] = np.nan

    wb_log2_cpm = {w: np.log2(max(c, 0.0) + 2.0) for w, c in wb_wt_cpm.items()}

    # 5. Variable-Gene Universe, Stage 1 Exclusive Markers (with CeNGEN high-TPM override), & Stage 2 Down Pool
    enriched_univ_set = {w for w in wb_l4_fc if enriched_row_sum.loc[w] >= 1}
    read_ceiling = np.inf if cengen_canon_tpm is not None else max_excl_wt_reads_wb

    strict_excl_set = set()
    for w in wb_l4_fc:
        if not (min_wt_reads <= wb_wt_reads[w] <= read_ceiling):
            continue
        if cengen_canon_tpm is not None and w in cg_across.index:
            max_share = float(cg_across.loc[w].max())
            max_tpm = float(cengen_canon_tpm.loc[w].max())
            is_high_conf_cengen = (max_tpm >= 500.0 and max_share >= 0.50)
            if (bulk_somatic_hits.loc[w] == 0 or is_high_conf_cengen) and max_share >= cengen_excl_share:
                strict_excl_set.add(w)
        else:
            if bulk_somatic_hits.loc[w] == 0 and 1 <= canon_row_sum.loc[w] <= 3:
                strict_excl_set.add(w)

    putative_germline_up = {
        w for w in strict_excl_set
        if pd.notna(wb_l4_padj[w]) and wb_l4_padj[w] < padj_cut and wb_l4_fc[w] >= 1.0
        and has_l1 and pd.notna(wb_l1_wt_reads[w]) and wb_l1_wt_reads[w] < 5.0
    }

    stage2_down_set = set()
    for w in enriched_univ_set:
        is_sig_l4 = pd.notna(wb_l4_padj[w]) and (wb_l4_padj[w] < padj_cut) and (wb_l4_fc[w] <= down_fc_cut)
        is_sig_l1_l4 = (
            has_l1 and pd.notna(wb_l1_padj[w]) and (wb_l1_padj[w] < padj_cut)
            and (wb_l1_fc[w] <= down_fc_cut) and (wb_l4_fc[w] <= -0.25)
        )
        if is_sig_l4 or is_sig_l1_l4:
            if (w in strict_excl_set) or (bulk_somatic_hits.loc[w] == 0) or (neuron_purity.loc[w] >= 0.50):
                stage2_down_set.add(w)

    stage1_depleted_set = set()
    for w in strict_excl_set:
        is_sig_drop = pd.notna(wb_l4_padj[w]) and (wb_l4_padj[w] < padj_cut) and (wb_l4_fc[w] <= down_fc_cut)
        is_severe_lowcnt = (wb_l4_fc[w] <= severe_lowcnt_fc) and (wb_wt_reads[w] >= min_lowcnt_wt_reads)
        if is_sig_drop or is_severe_lowcnt:
            stage1_depleted_set.add(w)

    all_hit_wbids = sorted(stage2_down_set.union(stage1_depleted_set))
    med_sig_size = int(enriched_mat.loc[list(enriched_univ_set)].sum(axis=0).median()) if enriched_univ_set else 0
    print(f"[Atlas Mode] {atlas_mode} | Canonical classes: {enriched_mat.shape[1]} | Median enriched signature: {med_sig_size} genes/neuron")
    print(f"[Gene Pools] Variable universe M={len(enriched_univ_set)} | Stage 1 depleted markers={len(stage1_depleted_set)} (of {len(strict_excl_set)}) | Stage 2 down pool K={len(stage2_down_set)}")

    # 6. Pathway Annotations
    wb_to_pathway = build_pathway_map(all_hit_wbids, wb_to_pub, go_dict, mg)

    # 7. Evaluate All Canonical Neuron Classes + 2,000-Draw Quantitative Score Permutation Test
    univ_wbs = sorted(enriched_univ_set)
    wb_to_u_idx = {w: i for i, w in enumerate(univ_wbs)}
    M_univ = len(univ_wbs)
    stage2_down_list = sorted(stage2_down_set)
    K_down = len(stage2_down_list)

    tested_records = []
    pathway_counts_by_neuron = {}
    neuron_gene_details = {}

    for n_cls in enriched_mat.columns:
        cls_wbs = [w for w in enriched_mat.index[enriched_mat[n_cls] > 0] if w in enriched_univ_set]
        N_cls = len(cls_wbs)
        if N_cls < 5:
            continue

        if cengen_canon_tpm is not None:
            cls_strict_excl = [w for w in cls_wbs if w in strict_excl_set and float(cg_across.loc[w, n_cls]) >= cengen_excl_share]
        else:
            cls_strict_excl = [w for w in cls_wbs if w in strict_excl_set]

        excl_down = sorted([w for w in cls_strict_excl if w in stage1_depleted_set], key=lambda w: wb_l4_fc[w])
        excl_intact = sorted(
            [w for w in cls_strict_excl if w not in putative_germline_up and wb_l4_fc[w] > -0.25 and wb_wt_reads[w] >= 10.0],
            key=lambda w: wb_wt_reads[w],
            reverse=True,
        )
        excl_up_non_germ = sorted(
            [w for w in cls_strict_excl if w not in putative_germline_up and pd.notna(wb_l4_padj[w]) and wb_l4_padj[w] < padj_cut and wb_l4_fc[w] >= 1.0],
            key=lambda w: wb_l4_fc[w],
            reverse=True,
        )
        excl_for_med = [w for w in cls_strict_excl if w not in putative_germline_up]
        median_excl_fc = float(np.median([wb_l4_fc[w] for w in excl_for_med])) if len(excl_for_med) >= 2 else np.nan
        stage1_hit = (len(excl_down) >= 2) or (len(excl_down) == 1 and any(wb_l4_fc[w] <= -1.0 for w in excl_down))

        down_overlap = [w for w in cls_wbs if w in stage2_down_set]
        k_down = len(down_overlap)
        exp_down = N_cls * (K_down / max(M_univ, 1))
        enrich_fold = k_down / max(exp_down, 0.001)
        hyp_p = float(hypergeom.sf(k_down - 1, M_univ, K_down, N_cls)) if k_down > 0 else 1.0

        budget = max(sum(wb_log2_cpm.get(w, 1.0) for w in cls_wbs), 1.0)
        gene_ratio_scores = []
        for w in down_overlap:
            if cg_within is not None and w in cg_within.index:
                sc = (float(cg_within.loc[w, n_cls]) * float(cg_across.loc[w, n_cls]) * 10000.0) * abs(wb_l4_fc[w])
            else:
                sc = ((wb_log2_cpm.get(w, 2.0) / budget) * (1.0 / max(float(canon_row_sum.loc[w]), 1.0)) * 1000.0) * abs(wb_l4_fc[w])
            gene_ratio_scores.append((sc, w, int(dom_class_count.loc[w])))
        gene_ratio_scores.sort(reverse=True, key=lambda x: x[0])
        two_ratio_score = sum(x[0] for x in gene_ratio_scores)

        tested_records.append({
            "n_cls": n_cls, "N_cls": N_cls, "cls_wbs": cls_wbs, "budget": budget,
            "cls_strict_excl": cls_strict_excl, "excl_down": excl_down,
            "excl_intact": excl_intact, "excl_up_non_germ": excl_up_non_germ,
            "median_excl_fc": median_excl_fc, "stage1_hit": stage1_hit,
            "k_down": k_down, "enrich_fold": enrich_fold, "hyp_p": hyp_p,
            "two_ratio_score": two_ratio_score, "gene_ratio_scores": gene_ratio_scores,
        })

    n_tested = len(tested_records)
    W_base = np.zeros((M_univ, n_tested), dtype=float)
    for j, rec in enumerate(tested_records):
        n_cls = rec["n_cls"]
        for w in rec["cls_wbs"]:
            i = wb_to_u_idx[w]
            if cg_within is not None and w in cg_within.index:
                W_base[i, j] = float(cg_within.loc[w, n_cls]) * float(cg_across.loc[w, n_cls]) * 10000.0
            else:
                W_base[i, j] = (wb_log2_cpm.get(w, 2.0) / rec["budget"]) * (1.0 / max(float(canon_row_sum.loc[w]), 1.0)) * 1000.0

    obs_scores_vec = np.array([r["two_ratio_score"] for r in tested_records], dtype=float)
    obs_fc_vec = np.array([abs(wb_l4_fc[w]) for w in stage2_down_list], dtype=float)

    rng_perm = np.random.default_rng(seed)
    null_score_samples = np.zeros((n_score_perms, n_tested), dtype=float)
    perm_exceed = np.zeros(n_tested, dtype=int)

    if K_down > 0 and M_univ >= K_down:
        for b in range(n_score_perms):
            r_idx = rng_perm.choice(M_univ, size=K_down, replace=False)
            r_sc = obs_fc_vec @ W_base[r_idx, :]
            null_score_samples[b, :] = r_sc
            perm_exceed += (r_sc >= obs_scores_vec)
        all_score_pvals = (perm_exceed + 1.0) / (n_score_perms + 1.0)
        for j, rec in enumerate(tested_records):
            if rec["k_down"] < 2:
                all_score_pvals[j] = 1.0
        null_score_p99 = {tested_records[j]["n_cls"]: float(np.percentile(null_score_samples[:, j], 99)) for j in range(n_tested)}
    else:
        all_score_pvals = np.ones(n_tested, dtype=float)
        null_score_p99 = {rec["n_cls"]: np.inf for rec in tested_records}

    all_hyp_qvals = bh_fdr([r["hyp_p"] for r in tested_records])
    all_score_qvals = bh_fdr(all_score_pvals)

    master_rows = []
    for rec, hyp_q, sc_p, sc_q in zip(tested_records, all_hyp_qvals, all_score_pvals, all_score_qvals):
        n_cls = rec["n_cls"]
        k_down = rec["k_down"]
        hyp_p = rec["hyp_p"]
        stage1_hit = rec["stage1_hit"]

        fdr_hit = (k_down >= 4 and hyp_q < fdr_q_cut) or (k_down >= 2 and sc_q < fdr_q_cut)
        nom_hit = (k_down >= 4 and hyp_p < 0.05) or (k_down >= 2 and sc_p < 0.01)

        if not (stage1_hit or nom_hit or fdr_hit):
            continue

        if stage1_hit and fdr_hit:
            tier, p_rank = f"Tier 1A: Dual (Excl + FDR q<{fdr_q_cut})", 4
        elif fdr_hit:
            tier, p_rank = f"Tier 1B: FDR-Significant (q<{fdr_q_cut})", 3
        elif stage1_hit and nom_hit:
            tier, p_rank = "Tier 2A: Dual Exploratory (Excl + p<0.05)", 2
        elif nom_hit:
            tier, p_rank = "Tier 2B: Exploratory (p<0.05, q>=0.10)", 1
        else:
            tier, p_rank = "Tier 3: Exclusive Marker Rescue Only", 0

        combined_hits = list(dict.fromkeys([w for _, w, _ in rec["gene_ratio_scores"]] + rec["excl_down"]))
        pw_counts, pw_genes = {}, {}
        for w in combined_hits:
            pw = wb_to_pathway.get(w, "8. Uncharacterized Neuronal")
            pw_counts[pw] = pw_counts.get(pw, 0) + 1
            pw_genes.setdefault(pw, []).append(f"{wb_to_pub.get(w, w)}({wb_l4_fc[w]:.1f})")
        pathway_counts_by_neuron[n_cls] = pw_counts

        known_pws = sorted([(p, gl) for p, gl in pw_genes.items() if not p.startswith("8.")], key=lambda x: len(x[1]), reverse=True)
        top_pw = known_pws[0][0] if known_pws else "8. Uncharacterized Neuronal"
        pw_str = " | ".join([f"{p.split('. ')[1]}: {', '.join(gl[:3])}" for p, gl in known_pws[:2]])
        if not pw_str and pw_genes:
            pw_str = "Uncharacterized: " + ", ".join(list(pw_genes.values())[0][:3])

        mean_l1 = float(np.mean([wb_l1_fc[w] for w in combined_hits]))
        onset = "Early (L1+L4)" if (has_l1 and mean_l1 <= -0.35) else "Late (L4-Specific)"

        n_d, n_i, n_t = len(rec["excl_down"]), len(rec["excl_intact"]), len(rec["cls_strict_excl"])
        if n_d >= 1 and n_i == 0:
            marker_note = f"Excl Marker Loss ({n_d}/{n_t} Down, 0 Retained)"
        elif n_d >= 1:
            marker_note = f"Partial Excl Drop ({n_d} Down, {n_i} Retained / {n_t})"
        else:
            marker_note = f"Enriched Battery ({k_down}/{rec['N_cls']} Down; {n_t} Excl)"

        if cengen_canon_tpm is not None:
            excl_down_str = "; ".join([
                f"{wb_to_pub.get(w, w)}({100*float(cg_across.loc[w, n_cls]):.0f}% TPM, FC:{wb_l4_fc[w]:.1f}, {wb_wt_reads[w]:.0f}->{wb_mut_reads[w]:.0f})"
                for w in rec["excl_down"][:3]
            ])
        else:
            excl_down_str = "; ".join([
                f"{wb_to_pub.get(w, w)}({int(dom_class_count.loc[w])}n, FC:{wb_l4_fc[w]:.1f}, {wb_wt_reads[w]:.0f}->{wb_mut_reads[w]:.0f})"
                for w in rec["excl_down"][:3]
            ])

        neuron_gene_details[n_cls] = {
            "strict_excl_all": rec["cls_strict_excl"],
            "excl_down": rec["excl_down"],
            "excl_intact": rec["excl_intact"],
            "excl_up": rec["excl_up_non_germ"],
            "stage2_down": [w for _, w, _ in rec["gene_ratio_scores"]],
        }

        master_rows.append({
            "Neuron": n_cls,
            "Evidence_Tier": tier,
            "Onset": onset,
            "Marker_Audit_Summary": marker_note,
            "Two_Ratio_Score": round(rec["two_ratio_score"], 2),
            "Score_P_val": round(float(sc_p), 4),
            "Score_FDR_q": round(float(sc_q), 4),
            "Enriched_Down": k_down,
            "Enriched_Total": rec["N_cls"],
            "Enrich_Fold": round(rec["enrich_fold"], 2),
            "Hyp_P_val": round(hyp_p, 4),
            "Hyp_FDR_q": round(float(hyp_q), 4),
            "Median_Excl_L4_FC": round(rec["median_excl_fc"], 2) if pd.notna(rec["median_excl_fc"]) else np.nan,
            "Depleted_Excl_Markers": excl_down_str if excl_down_str else "-",
            "Primary_Pathway": top_pw,
            "Affected_Pathways_&_Genes": pw_str,
            "_p_rank": p_rank,
        })

    if master_rows:
        master_df = (
            pd.DataFrame(master_rows)
            .sort_values(by=["_p_rank", "Two_Ratio_Score", "Score_FDR_q"], ascending=[False, False, True])
            .drop(columns=["_p_rank"])
            .reset_index(drop=True)
        )
    else:
        master_df = pd.DataFrame(columns=[
            "Neuron", "Evidence_Tier", "Onset", "Marker_Audit_Summary",
            "Two_Ratio_Score", "Score_P_val", "Score_FDR_q", "Enriched_Down",
            "Enriched_Total", "Enrich_Fold", "Hyp_P_val", "Hyp_FDR_q",
            "Median_Excl_L4_FC", "Depleted_Excl_Markers", "Primary_Pathway",
            "Affected_Pathways_&_Genes",
        ])

    n_fdr = int(((master_df["Score_FDR_q"] < fdr_q_cut) | (master_df["Hyp_FDR_q"] < fdr_q_cut)).sum()) if len(master_df) else 0
    print(f"\nTested {n_tested} canonical classes ({n_score_perms} score perms) -> Flagged {len(master_df)} candidates ({n_fdr} pass BH-FDR q < {fdr_q_cut}).")
    display(master_df.head(35))

    if plot_heatmap and len(master_df) > 0:
        top_n = master_df.head(25)["Neuron"].tolist()
        pw_mat = pd.DataFrame(pathway_counts_by_neuron).T.fillna(0).loc[top_n]
        pw_mat = pw_mat[sorted(pw_mat.columns)]
        plt.figure(figsize=(12, 7.5))
        sns.heatmap(pw_mat, annot=True, fmt=".0f", cmap="YlOrRd", cbar_kws={"label": "# Downregulated Enriched Genes"})
        plt.title(f"Neurobiological Pathways Across Flagged Neurons ({atlas_mode})")
        plt.xlabel("Pathway Category")
        plt.ylabel("Canonical Neuron Class")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.show()

    return {
        "master_df": master_df,
        "canon_mat": canon_mat,
        "enriched_mat": enriched_mat,
        "enriched_univ_set": enriched_univ_set,
        "canon_row_sum": canon_row_sum,
        "dom_class_count": dom_class_count,
        "bulk_somatic_hits": bulk_somatic_hits,
        "cengen_canon_tpm": cengen_canon_tpm,
        "cengen_somatic_sum": cengen_somatic_sum,
        "cg_within": cg_within,
        "cg_across": cg_across,
        "null_score_p99": null_score_p99,
        "atlas_mode": atlas_mode,
        "M_univ": M_univ,
        "K_down": K_down,
        "n_tested_classes": n_tested,
        "wb_to_pub": wb_to_pub,
        "wb_to_seq": wb_to_seq,
        "wb_l1_fc": wb_l1_fc,
        "wb_l4_fc": wb_l4_fc,
        "wb_l4_padj": wb_l4_padj,
        "wb_wt_reads": wb_wt_reads,
        "wb_mut_reads": wb_mut_reads,
        "wb_wt_cpm": wb_wt_cpm,
        "wb_log2_cpm": wb_log2_cpm,
        "wb_to_pathway": wb_to_pathway,
        "strict_excl_set": strict_excl_set,
        "stage2_down_set": stage2_down_set,
        "neuron_gene_details": neuron_gene_details,
        "pathway_counts_by_neuron": pathway_counts_by_neuron,
        "params": {
            "down_fc_cut": down_fc_cut,
            "severe_lowcnt_fc": severe_lowcnt_fc,
            "min_lowcnt_wt_reads": min_lowcnt_wt_reads,
            "cengen_excl_share": cengen_excl_share,
            "fdr_q_cut": fdr_q_cut,
        },
    }


def inspect_neuron(neuron_name: str, results: dict):
    """Deep-dive gene audit for any flagged canonical neuron class."""
    details = results["neuron_gene_details"].get(neuron_name)
    if not details:
        print(f"Neuron '{neuron_name}' was not flagged in Stage 1 or Stage 2.")
        return
    cg_across = results.get("cg_across")
    print("=" * 105)
    print(f"DEEP-DIVE AUDIT FOR NEURON: {neuron_name} ({results['atlas_mode']})")
    print("=" * 105)
    excl_rows = []
    for w in details["strict_excl_all"]:
        if w in details["excl_down"]:
            status = "DEPLETED"
        elif w in details["excl_up"]:
            status = "UPREGULATED"
        elif w in details["excl_intact"]:
            status = "RETAINED"
        else:
            status = "MODERATE"
        p4 = results["wb_l4_padj"].get(w, np.nan)
        share_pct = round(100.0 * float(cg_across.loc[w, neuron_name]), 1) if (cg_across is not None and w in cg_across.index) else np.nan
        excl_rows.append({
            "Status": status,
            "Gene": results["wb_to_pub"].get(w, w),
            "TPM_Share_%": share_pct,
            "Peak_Classes": int(results["dom_class_count"].loc[w]),
            "WT_Reads": round(results["wb_wt_reads"].get(w, 0.0), 1),
            "Mut_Reads": round(results["wb_mut_reads"].get(w, 0.0), 1),
            "L1_FC": round(results["wb_l1_fc"].get(w, 0.0), 2),
            "L4_FC": round(results["wb_l4_fc"].get(w, 0.0), 2),
            "L4_padj": round(p4, 4) if pd.notna(p4) else np.nan,
        })
    print("\n1. Neuron-Dominant Exclusive Markers (>=20% Nervous System TPM):")
    display(pd.DataFrame(excl_rows).sort_values(by="L4_FC")) if excl_rows else print("  None mapped.")

    pw_rows = [{
        "Gene": results["wb_to_pub"].get(w, w),
        "TPM_Share_%": round(100.0 * float(cg_across.loc[w, neuron_name]), 1) if (cg_across is not None and w in cg_across.index) else np.nan,
        "WT_Reads": round(results["wb_wt_reads"].get(w, 0.0), 1),
        "Mut_Reads": round(results["wb_mut_reads"].get(w, 0.0), 1),
        "L1_FC": round(results["wb_l1_fc"].get(w, 0.0), 2),
        "L4_FC": round(results["wb_l4_fc"].get(w, 0.0), 2),
        "Pathway": results["wb_to_pathway"].get(w, ""),
    } for w in details["stage2_down"]]
    print(f"\n2. All {len(pw_rows)} Downregulated Enriched Signature Genes in {neuron_name}:")
    display(pd.DataFrame(pw_rows).sort_values(by=["Pathway", "L4_FC"])) if pw_rows else print("  None.")
