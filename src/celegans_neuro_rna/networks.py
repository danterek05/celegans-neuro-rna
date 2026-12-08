import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
import mygene

from .atlas import canonicalize_neuron_name, bh_fdr
from .pathways import PW_PALETTE

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

try:
    from IPython.display import display
except ImportError:
    display = print

TERMINAL_SELECTORS = {
    "ceh-14": ["ALA", "AIM", "AFD", "BDU", "DVA", "DVC", "LUA", "PHA", "PHB", "PHC", "PVC", "PVQ", "PVR", "PVT", "PVW"],
    "ceh-17": ["ALA", "RME", "SIA", "SIB"],
    "zag-1":  ["ALA", "AQR", "AVM", "DD", "DVA", "PQR", "PVM", "PVQ", "RME", "VD"],
    "unc-86": ["AIM", "AIZ", "ALM", "ALN", "AQR", "AVM", "BDU", "FLP", "HSN", "I1", "I2", "I3", "I4", "I5", "I6",
               "IL2", "M1", "M2", "M3", "M4", "M5", "MC", "MI", "NSM", "PLM", "PLN", "PQR", "PVD", "PVM", "PVQ", "PVR", "SDQ", "URA", "URB", "URY"],
    "lim-6":  ["ASE", "AVL", "DVB", "RIS", "RME"],
    "ets-5":  ["ASG", "BAG"],
    "mec-3":  ["ALM", "AVM", "FLP", "PLM", "PVD", "PVM"],
    "unc-42": ["AIB", "ASH", "AVA", "AVD", "AVE", "AVK", "RIM", "RIV", "RMD", "SAA", "SIB", "SMD"],
    "unc-3":  ["AS", "AVA", "AVB", "AVD", "AVE", "DA", "DB", "DVA", "PDA", "PDB", "PVC", "SAB", "VA", "VB"],
    "unc-30": ["ASG", "DD", "PVP", "VD"],
    "lin-11": ["ADF", "ADL", "AIZ", "ASG", "AVG", "AVH", "AVJ", "RIC", "VC"],
    "ttx-3":  ["ADL", "AIA", "AIY", "I2", "NSM"],
    "ceh-10": ["AIY", "CAN", "CEP", "RID", "RME"],
    "ceh-36": ["ASE", "AWC"],
    "ceh-37": ["AWB", "BAG"],
    "lim-4":  ["AWB", "RID", "RIV", "RMD", "SAA", "SMB", "SMD"],
    "ast-1":  ["ADE", "AUA", "AVG", "CEP", "PDE", "PVQ", "RIR"],
    "mbr-1":  ["AIM", "PVQ", "RIC"],
    "egl-5":  ["DVB", "HSN", "LUA", "PDA", "PDB", "PHB", "PHC", "PLM", "PQR", "PVC", "PVM", "PVQ"],
    "nhr-67": ["ASE", "AVL", "AWC", "BAG", "HSN", "RIS", "RME"],
}

PHARYNGEAL_NEURONS = {"I1", "I2", "I3", "I4", "I5", "I6", "M1", "M2", "M3", "M4", "M5", "MC", "MI", "NSM"}
PEPTIDERGIC_HUBS = {"ALA", "RID", "BAG", "RIS", "AVL", "AIM", "BDU", "PVW", "DVA"}


def load_connectome_edges(connectome_file="wormweb_connectome_classes.csv"):
    """Downloads and parses class-level chemical connectome CSV (StringDtype-safe)."""
    if not os.path.exists(connectome_file):
        url = "https://raw.githubusercontent.com/hiris25/Worm-Connectome-Polarity/main/wormweb_connectome_classes_correct.csv"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp, open(connectome_file, "wb") as out:
                out.write(resp.read())
        except Exception as e:
            print(f"[Connectome Notice] Could not download connectome CSV ({e}).")
            return []

    df = pd.read_csv(connectome_file)
    edges = []
    str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    if len(str_cols) >= 2 and len(num_cols) >= 1 and df.shape[1] <= 8:
        src_c, dst_c, w_c = str_cols[0], str_cols[1], num_cols[-1]
        for _, r in df.iterrows():
            w = float(r[w_c]) if pd.notna(r[w_c]) else 0.0
            if w > 0:
                edges.append((str(r[src_c]).strip(), str(r[dst_c]).strip(), w))
    else:
        idx_col = str_cols[0] if str_cols else df.columns[0]
        mat = df.set_index(idx_col).select_dtypes(include=["number"]).fillna(0.0)
        for src in mat.index:
            row = mat.loc[src]
            for dst, w in row[row > 0].items():
                edges.append((str(src).strip(), str(dst).strip(), float(w)))
    return edges


def plot_tf_bipartite_network(tf_df, top_df, save_path=None):
    """Plots a bipartite regulatory graph with a dedicated right-hand legend panel (no clipping)."""
    if not HAS_NX or len(tf_df) == 0 or len(top_df) == 0:
        return

    sub_tf = tf_df[(tf_df["Hyp_P_val"] < 0.25) | (tf_df["Affected_Target_Neurons"].str.contains(","))].head(6)
    if len(sub_tf) == 0:
        sub_tf = tf_df.head(5)

    B = nx.DiGraph()
    score_map = dict(zip(top_df["Neuron"], top_df["Two_Ratio_Score"]))
    pw_map = dict(zip(top_df["Neuron"], top_df["Primary_Pathway"]))

    tf_nodes = sub_tf["Terminal_Selector_TF"].tolist()
    neuron_nodes = top_df["Neuron"].tolist()

    for _, row in sub_tf.iterrows():
        tf = row["Terminal_Selector_TF"]
        B.add_node(tf, kind="TF", pval=row["Hyp_P_val"], qval=row["Hyp_FDR_q"], targets=row["Flagged_Targets"])
        for tgt in [x.strip() for x in row["Affected_Target_Neurons"].split(",") if x.strip() in score_map]:
            B.add_edge(tf, tgt, strong=(row["Hyp_P_val"] < 0.05))

    for n in neuron_nodes:
        B.add_node(n, kind="Neuron", score=score_map.get(n, 1.0), pathway=pw_map.get(n, "8. Uncharacterized Neuronal"))

    pos = {}
    tf_ys = np.linspace(0.86, 0.14, max(len(tf_nodes), 2))
    for i, tf in enumerate(tf_nodes):
        pos[tf] = np.array([0.0, 0.5 if len(tf_nodes) == 1 else tf_ys[i]])

    n_ys = np.linspace(0.90, 0.10, max(len(neuron_nodes), 2))
    for i, n in enumerate(neuron_nodes):
        pos[n] = np.array([1.0, 0.5 if len(neuron_nodes) == 1 else n_ys[i]])

    fig, (ax, ax_leg) = plt.subplots(
        1, 2, figsize=(14.5, 6.8), gridspec_kw={"width_ratios": [3.2, 1.3]}
    )

    strong_edges = [(u, v) for u, v, d in B.edges(data=True) if d.get("strong")]
    weak_edges = [(u, v) for u, v, d in B.edges(data=True) if not d.get("strong")]
    if weak_edges:
        nx.draw_networkx_edges(B, pos, ax=ax, edgelist=weak_edges, width=1.1, alpha=0.35, edge_color="#888888", arrows=True, arrowsize=12)
    if strong_edges:
        nx.draw_networkx_edges(B, pos, ax=ax, edgelist=strong_edges, width=2.8, alpha=0.85, edge_color="#1d3557", arrows=True, arrowsize=15)

    tf_colors = ["#1d3557" if B.nodes[t]["pval"] < 0.05 else "#6c757d" for t in tf_nodes]
    nx.draw_networkx_nodes(B, pos, ax=ax, nodelist=tf_nodes, node_shape="h", node_color=tf_colors, node_size=1350, edgecolors="black", linewidths=1.2)
    for tf in tf_nodes:
        x, y = pos[tf]
        ax.text(x, y, tf, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(
            x - 0.12, y,
            f"{B.nodes[tf]['targets']}  (p={B.nodes[tf]['pval']:.4f}, q={B.nodes[tf]['qval']:.3f})",
            ha="right", va="center", fontsize=8.5, color="#222222",
            fontweight=("bold" if B.nodes[tf]["pval"] < 0.05 else "normal"),
        )

    n_colors = [PW_PALETTE.get(B.nodes[n]["pathway"], "#adb5bd") for n in neuron_nodes]
    n_sizes = [450 + 220 * np.log10(max(B.nodes[n]["score"], 0.0) + 1.0) for n in neuron_nodes]
    nx.draw_networkx_nodes(B, pos, ax=ax, nodelist=neuron_nodes, node_shape="o", node_color=n_colors, node_size=n_sizes, edgecolors="black", linewidths=1.1)
    for n in neuron_nodes:
        x, y = pos[n]
        ax.text(x, y, n, ha="center", va="center", color="black", fontsize=9, fontweight="bold")
        ax.text(x + 0.11, y, f"Score={B.nodes[n]['score']:.1f}", ha="left", va="center", fontsize=8.5, color="#333333")

    ax.set_xlim(-1.08, 1.52)
    ax.set_ylim(-0.02, 1.04)
    ax.axis("off")
    ax.set_title(
        "Terminal Selector Regulatory Network Across Flagged Neuron Classes\n"
        "(Node Size = log10 Two-Ratio Score | Thick Edges = p < 0.05)",
        fontsize=11, pad=10,
    )

    ax_leg.axis("off")
    present_pws = sorted(set(pw_map.values()))
    pw_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=p.split(". ", 1)[-1],
                   markerfacecolor=PW_PALETTE.get(p, "#adb5bd"), markersize=9)
        for p in present_pws
    ]
    tf_handles = [
        plt.Line2D([0], [0], marker="h", color="w", label="Enriched TF (p < 0.05)", markerfacecolor="#1d3557", markersize=10),
        plt.Line2D([0], [0], marker="h", color="w", label="Other Shared TF", markerfacecolor="#6c757d", markersize=10),
    ]
    leg1 = ax_leg.legend(handles=pw_handles, title="Primary Disrupted Pathway", loc="upper left", bbox_to_anchor=(0.0, 0.92), fontsize=8.5, title_fontsize=9)
    ax_leg.add_artist(leg1)
    ax_leg.legend(handles=tf_handles, title="Terminal Selector Regulator", loc="upper left", bbox_to_anchor=(0.0, 0.42), fontsize=8.5, title_fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def run_network_context_analysis(
    results,
    l4_df,
    l1_df=None,
    gene_col="gene_id",
    fc_col="log2FoldChange",
    padj_col="padj",
    top_n_plot=22,
    n_connectome_perms=1000,
    seed=42,
    plot=True,
    save_tf_plot=None,
):
    """
    Part 1: Canonical Terminal Selector TF Enrichment (with BH-FDR across 20 TFs).
    Part 2: Somatic Chemical Connectome Sub-Network + 1,000-Draw Random-Subgraph Permutation Test.
    """
    master = results["master_df"]
    fdr_mask = (master["Hyp_FDR_q"] < 0.15)
    if "Score_FDR_q" in master.columns:
        fdr_mask = fdr_mask | (master["Score_FDR_q"] < 0.15)
    fdr_core = set(master[fdr_mask]["Neuron"])

    if len(fdr_core) >= 6:
        flagged_neurons = fdr_core
        tf_scope_label = f"FDR Core (q<0.15, n={len(fdr_core)} classes)"
    else:
        flagged_neurons = set(master["Neuron"])
        tf_scope_label = f"All Flagged (n={len(flagged_neurons)} classes)"

    all_canon_classes = set(results["canon_mat"].columns)
    M_classes = len(all_canon_classes)
    K_flagged = len(flagged_neurons)

    l4_idx = l4_df[l4_df[gene_col] != "not found"].drop_duplicates(subset=gene_col).set_index(gene_col)
    l1_idx = l1_df[l1_df[gene_col] != "not found"].drop_duplicates(subset=gene_col).set_index(gene_col) if l1_df is not None else None

    pub_to_seq = {pub: results["wb_to_seq"][wb] for wb, pub in results["wb_to_pub"].items() if wb in results["wb_to_seq"]}
    missing_tfs = [tf for tf in TERMINAL_SELECTORS if tf not in pub_to_seq]
    if missing_tfs:
        mg = mygene.MyGeneInfo()
        tf_hits = mg.querymany(missing_tfs, scopes="symbol,alias", fields="locus_tag,symbol,other_names", species=6239, verbose=False)
        for h in tf_hits:
            q = h.get("query")
            loc = str(h.get("locus_tag", ""))
            loc_clean = loc[5:] if loc.startswith("CELE_") else loc
            for c in [loc_clean, h.get("symbol", ""), q]:
                if c in l4_idx.index:
                    pub_to_seq[q] = c
                    break

    tf_rows = []
    for tf, targets in TERMINAL_SELECTORS.items():
        valid_targets = set(targets).intersection(all_canon_classes)
        overlap = sorted(valid_targets.intersection(flagged_neurons))
        N_t = len(valid_targets)
        k_obs = len(overlap)
        exp = N_t * (K_flagged / max(M_classes, 1))
        pval = float(hypergeom.sf(k_obs - 1, M_classes, K_flagged, N_t)) if (k_obs > 0 and N_t > 0) else 1.0

        seq = pub_to_seq.get(tf)
        tf_l4_fc = round(float(l4_idx.loc[seq, fc_col]), 2) if (seq and seq in l4_idx.index and pd.notna(l4_idx.loc[seq, fc_col])) else np.nan
        tf_l4_p = round(float(l4_idx.loc[seq, padj_col]), 4) if (seq and seq in l4_idx.index and pd.notna(l4_idx.loc[seq, padj_col])) else np.nan
        tf_l1_fc = round(float(l1_idx.loc[seq, fc_col]), 2) if (l1_idx is not None and seq and seq in l1_idx.index and pd.notna(l1_idx.loc[seq, fc_col])) else np.nan

        tf_rows.append({
            "Terminal_Selector_TF": tf,
            "Flagged_Targets": f"{k_obs} / {N_t}",
            "Enrich_Fold": round(k_obs / max(exp, 0.001), 2),
            "Hyp_P_val": pval,
            "TF_L1_FC": tf_l1_fc,
            "TF_L4_FC": tf_l4_fc,
            "TF_L4_padj": tf_l4_p,
            "Affected_Target_Neurons": ", ".join(overlap[:10]) if overlap else "-",
        })

    tf_df = pd.DataFrame(tf_rows)
    tf_df["Hyp_FDR_q"] = np.round(bh_fdr(tf_df["Hyp_P_val"].values), 4)
    tf_df["Hyp_P_val"] = tf_df["Hyp_P_val"].round(4)
    tf_df = tf_df[tf_df["Affected_Target_Neurons"] != "-"].sort_values(
        by=["Hyp_FDR_q", "Hyp_P_val", "Enrich_Fold"], ascending=[True, True, False]
    ).reset_index(drop=True)

    cols_tf = ["Terminal_Selector_TF", "Flagged_Targets", "Enrich_Fold", "Hyp_P_val", "Hyp_FDR_q", "TF_L1_FC", "TF_L4_FC", "TF_L4_padj", "Affected_Target_Neurons"]
    print("=" * 115)
    print(f"PART 1: TERMINAL SELECTOR ENRICHMENT ON {tf_scope_label} (BH-FDR ACROSS 20 TFs | {M_classes} CANONICAL CLASSES)")
    print("=" * 115)
    display(tf_df[cols_tf])

    edges = load_connectome_edges()
    top_df = master.head(top_n_plot)

    if not HAS_NX or not edges:
        if plot:
            plot_tf_bipartite_network(tf_df, top_df, save_path=save_tf_plot)
        return {"tf_df": tf_df, "connectome_hubs": None}

    G_full = nx.DiGraph()
    for src, dst, w in edges:
        s_cls = canonicalize_neuron_name(src)
        d_cls = canonicalize_neuron_name(dst)
        if s_cls != d_cls and w >= 2:
            if G_full.has_edge(s_cls, d_cls):
                G_full[s_cls][d_cls]["weight"] += w
            else:
                G_full.add_edge(s_cls, d_cls, weight=w)

    top_set = set(top_df["Neuron"])
    score_map = dict(zip(top_df["Neuron"], top_df["Two_Ratio_Score"]))
    pw_map = dict(zip(top_df["Neuron"], top_df["Primary_Pathway"]))

    G = nx.DiGraph()
    for n in top_set:
        if n in PHARYNGEAL_NEURONS:
            sys_type = "Pharyngeal (Separate Circuit)"
        elif n in PEPTIDERGIC_HUBS:
            sys_type = "Peptidergic / Neurosecretory Hub"
        else:
            sys_type = "Somatic Chemical Circuit"
        G.add_node(n, score=score_map.get(n, 1.0), pathway=pw_map.get(n, "8. Uncharacterized Neuronal"), system=sys_type)

    for u, v, d in G_full.edges(data=True):
        if u in top_set and v in top_set:
            G.add_edge(u, v, weight=d["weight"])

    obs_edges = G.number_of_edges()
    obs_weight = sum(d["weight"] for _, _, d in G.edges(data=True))
    somatic_in_top = [n for n in top_set if n in G_full]
    full_nodes = list(G_full.nodes())

    rng = np.random.default_rng(seed)
    null_edges = np.zeros(n_connectome_perms)
    null_weights = np.zeros(n_connectome_perms)
    k_draw = len(somatic_in_top)

    if k_draw >= 2 and len(full_nodes) >= k_draw:
        adj_w = nx.to_numpy_array(G_full, nodelist=full_nodes, weight="weight")
        adj_b = (adj_w > 0).astype(int)
        for i in range(n_connectome_perms):
            idx = rng.choice(len(full_nodes), size=k_draw, replace=False)
            null_edges[i] = adj_b[np.ix_(idx, idx)].sum()
            null_weights[i] = adj_w[np.ix_(idx, idx)].sum()
        edge_p = float((np.sum(null_edges >= obs_edges) + 1) / (n_connectome_perms + 1))
        weight_p = float((np.sum(null_weights >= obs_weight) + 1) / (n_connectome_perms + 1))
    else:
        edge_p, weight_p = 1.0, 1.0

    hub_rows = [{
        "Neuron": n,
        "Anatomical_System": G.nodes[n]["system"],
        "Out_Synapses_to_Flagged": int(sum(d["weight"] for _, _, d in G.out_edges(n, data=True))),
        "In_Synapses_from_Flagged": int(sum(d["weight"] for _, _, d in G.in_edges(n, data=True))),
        "Connected_Flagged_Partners": ", ".join(sorted(set(list(G.successors(n)) + list(G.predecessors(n))))) or "None in somatic chemical graph",
    } for n in G.nodes()]
    hub_df = pd.DataFrame(hub_rows).sort_values(by=["Out_Synapses_to_Flagged", "In_Synapses_from_Flagged"], ascending=False)

    print("\n" + "=" * 115)
    print(f"PART 2: CONNECTOME HUBS AMONG TOP {len(top_set)} FLAGGED CLASSES ({k_draw} IN SOMATIC GRAPH)")
    print(f"  Direct Edges: {obs_edges} (Null Mean: {null_edges.mean():.1f}, Perm p = {edge_p:.4f}) | "
          f"Total Synapses: {int(obs_weight)} (Null Mean: {null_weights.mean():.1f}, Perm p = {weight_p:.4f})")
    print("=" * 115)
    display(hub_df.head(18))

    if plot and (obs_edges == 0 or (len(tf_df) > 0 and tf_df["Hyp_P_val"].min() < 0.05)):
        plot_tf_bipartite_network(tf_df, top_df, save_path=save_tf_plot)

    if plot and obs_edges > 0:
        shape_map = {
            "Somatic Chemical Circuit": "o",
            "Peptidergic / Neurosecretory Hub": "D",
            "Pharyngeal (Separate Circuit)": "s",
        }
        connected_nodes = [n for n in G.nodes() if G.degree(n) > 0]
        isolated_nodes = sorted([n for n in G.nodes() if G.degree(n) == 0], key=lambda x: (G.nodes[x]["system"], x))

        G_conn = G.subgraph(connected_nodes)
        pos = nx.spring_layout(G_conn, seed=seed, k=1.25) if len(connected_nodes) > 0 else {}
        y_vals = [p[1] for p in pos.values()] if pos else [0.0]
        y_min, y_max = min(y_vals), max(y_vals)

        if isolated_nodes:
            xs = np.linspace(-0.85, 0.85, max(len(isolated_nodes), 2))
            y_tray = y_min - 0.45
            for idx, iso in enumerate(isolated_nodes):
                pos[iso] = np.array([0.0 if len(isolated_nodes) == 1 else xs[idx], y_tray])
        else:
            y_tray = y_min

        fig, (ax, ax_leg) = plt.subplots(1, 2, figsize=(14.5, 8.2), gridspec_kw={"width_ratios": [3.2, 1.3]})
        edge_widths = [0.7 + 0.4 * np.log2(G[u][v]["weight"] + 1) for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, alpha=0.45, edge_color="#555555", arrows=True, arrowsize=12, connectionstyle="arc3,rad=0.08")

        for sys_name, marker_shape in shape_map.items():
            sub_nodes = [n for n in G.nodes() if G.nodes[n]["system"] == sys_name]
            if not sub_nodes:
                continue
            colors = [PW_PALETTE.get(G.nodes[n]["pathway"], "#adb5bd") for n in sub_nodes]
            sizes = [420 + 220 * np.log10(max(G.nodes[n]["score"], 0.0) + 1.0) for n in sub_nodes]
            nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=sub_nodes, node_shape=marker_shape, node_color=colors, node_size=sizes, edgecolors="black", linewidths=1.0)

        nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight="bold")
        if isolated_nodes:
            ax.axhline(y_tray + 0.22, color="#cccccc", linestyle="--", linewidth=1.0)
            ax.text(-0.98, y_tray + 0.25, "No direct somatic chemical edges >=2 (Pharyngeal, extrasynaptic, or isolated):", fontsize=8.5, color="#555555")

        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(y_tray - 0.22, y_max + 0.20)
        ax.axis("off")
        ax.set_title(
            f"Somatic Chemical Connectome Sub-Network (Top {len(top_set)} Flagged Classes)\n"
            f"Observed: {obs_edges} edges ({int(obs_weight)} synapses) | Random Null: {null_edges.mean():.1f} edges (Perm p = {edge_p:.3f}, Weight p = {weight_p:.3f})",
            fontsize=11, pad=12,
        )

        ax_leg.axis("off")
        present_pws = sorted(set(pw_map.values()))
        pw_handles = [plt.Line2D([0], [0], marker="o", color="w", label=p.split(". ", 1)[-1], markerfacecolor=PW_PALETTE.get(p, "#adb5bd"), markersize=9) for p in present_pws]
        sys_handles = [plt.Line2D([0], [0], marker=m, color="w", label=s, markerfacecolor="#ffffff", markeredgecolor="black", markersize=8) for s, m in shape_map.items()]
        leg1 = ax_leg.legend(handles=pw_handles, title="Primary Disrupted Pathway", loc="upper left", bbox_to_anchor=(0.0, 0.94), fontsize=8.5, title_fontsize=9)
        ax_leg.add_artist(leg1)
        ax_leg.legend(handles=sys_handles, title="Anatomical System (Shape)", loc="upper left", bbox_to_anchor=(0.0, 0.45), fontsize=8.5, title_fontsize=9)
        plt.tight_layout()
        plt.show()

    return {
        "tf_df": tf_df,
        "connectome_hubs": hub_df,
        "graph": G,
        "connectome_perm": {
            "obs_edges": obs_edges,
            "null_edge_mean": float(null_edges.mean()),
            "edge_p": edge_p,
            "obs_weight": float(obs_weight),
            "weight_p": weight_p,
        },
    }
