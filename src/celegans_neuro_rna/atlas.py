import os
import glob
import numpy as np
import pandas as pd

NEURON_PREFIXES = (
    "ADA", "ADE", "ADF", "ADL", "AFD", "AIA", "AIB", "AIM", "AIN", "AIY", "AIZ",
    "ALA", "ALM", "ALN", "AQR", "AS", "ASE", "ASG", "ASH", "ASI", "ASJ", "ASK",
    "AUA", "AVA", "AVB", "AVD", "AVE", "AVG", "AVH", "AVJ", "AVK", "AVL", "AVM",
    "AWA", "AWB", "AWC", "BAG", "BDU", "CAN", "CEP", "DA", "DB", "DD", "DVA",
    "DVB", "DVC", "FLP", "HSN", "I1", "I2", "I3", "I4", "I5", "I6", "IL1", "IL2",
    "LUA", "M1", "M2", "M3", "M4", "M5", "MC", "MI", "NSM", "OLL", "OLQ", "PDA",
    "PDB", "PDE", "PHA", "PHB", "PHC", "PLM", "PLN", "PQR", "PVC", "PVD", "PVM",
    "PVN", "PVP", "PVQ", "PVR", "PVT", "PVW", "RIA", "RIB", "RIC", "RID", "RIF",
    "RIG", "RIM", "RIP", "RIR", "RIS", "RIV", "RMD", "RME", "RMF", "RMG", "RMH",
    "SAA", "SAB", "SDQ", "SIA", "SIB", "SMB", "SMD", "URA", "URB", "URX", "URY",
    "VA", "VB", "VC", "VD",
)

SYMMETRY_ROOTS = (
    "IL1", "IL2", "OLQ", "CEP", "URA", "URB", "URY", "RMD", "RME", "SMB", "SMD",
    "SAA", "SAB", "SIA", "SIB", "ADA", "ADE", "ADF", "ADL", "AFD", "AIA", "AIB", "AIM",
    "AIN", "AIY", "AIZ", "ALM", "ALN", "ASE", "ASG", "ASH", "ASI", "ASJ", "ASK",
    "AUA", "AVA", "AVB", "AVD", "AVE", "AVH", "AVJ", "AVK", "AWA", "AWB", "AWC",
    "BAG", "BDU", "CAN", "FLP", "HSN", "I1", "I2", "LUA", "M2", "M3", "MC", "NSM",
    "OLL", "PDE", "PHA", "PHB", "PHC", "PLM", "PLN", "PVC", "PVD", "PVN", "PVP",
    "PVQ", "PVW", "RIA", "RIB", "RIC", "RIF", "RIG", "RIM", "RIP", "RIR", "RIS",
    "RIV", "RMF", "RMG", "RMH", "SDQ", "URX",
)

VENTRAL_CORD_MOTOR_ROOTS = ("DA", "DB", "DD", "VA", "VB", "VC", "VD", "AS")

# Documented CeNGEN transgene-overexpression artifact genes (Taylor et al., 2021)
CENGEN_TRANSGENE_ARTIFACTS = {
    "unc-54", "dpy-20", "rol-6", "lin-15a", "lin-15b", "unc-119",
    "pha-1", "f38b6.2", "c30f8.3", "cex-1", "c30a5.16", "saeg-2",
}


def canonicalize_neuron_name(raw_name: str) -> str:
    """Maps WormBase, CeNGEN, and WormWeb sub-terms into canonical C. elegans neuron classes."""
    clean = str(raw_name).split(" WBbt:")[0].replace(" neuron", "").strip()
    if not clean:
        return ""
    token = clean.split()[0]
    if token == "VD_DD":
        return "VD_DD"

    dir_suffixes = ("DL", "DR", "VL", "VR", "D", "V", "L", "R")
    for root in SYMMETRY_ROOTS:
        if token == root:
            return root
        if token.startswith(root + "_") or token.startswith(root + "-"):
            return root
        if token.startswith(root) and token[len(root):] in dir_suffixes:
            return root

    for m_root in VENTRAL_CORD_MOTOR_ROOTS:
        if token == m_root:
            return m_root
        if token.startswith(m_root):
            rest = token[len(m_root):]
            if rest.replace("_", "").isdigit():
                return m_root

    return token


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR correction across all tested hypotheses."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def is_neuron_column(col_name: str) -> bool:
    """Checks whether a CeNGEN cluster column represents a canonical C. elegans neuron class."""
    tok = str(col_name).strip()
    non_neuro = (
        "socket", "sheath", "glia", "intestin", "muscle", "hypoderm", "germ",
        "gonad", "seam", "pharynx", "coelomocyte", "excretory", "rectal", "vulva",
    )
    if any(g in tok.lower() for g in non_neuro):
        return False
    canon = canonicalize_neuron_name(tok)
    return (
        canon in SYMMETRY_ROOTS
        or canon in VENTRAL_CORD_MOTOR_ROOTS
        or canon in NEURON_PREFIXES
        or canon == "VD_DD"
    )


def auto_find_cengen_csv(explicit_path=None, search_dir="Data"):
    """Finds and validates a full quantitative CeNGEN TPM CSV (>=5,000 genes, >=50 clusters)."""
    candidates = []
    if explicit_path and os.path.exists(explicit_path):
        candidates.append(explicit_path)
    elif os.path.isdir(search_dir):
        for fp in sorted(glob.glob(os.path.join(search_dir, "*.csv"))):
            low = os.path.basename(fp).lower()
            if any(k in low for k in ("cengen", "threshold", "tpm", "021821")):
                candidates.append(fp)

    for fp in candidates:
        try:
            raw = pd.read_csv(fp, low_memory=False)
            id_col = raw.columns[0]
            for c in raw.columns[:4]:
                if raw[c].astype(str).str.startswith("WBGene").any():
                    id_col = c
                    break
            num_df = raw.set_index(id_col).select_dtypes(include=["number"])
            if num_df.shape[0] < 300 and num_df.shape[1] >= 5000:
                num_df = num_df.T
            if num_df.shape[0] >= 5000 and num_df.shape[1] >= 50:
                print(f"[Atlas] Loaded full CeNGEN TPM matrix '{fp}': {num_df.shape[0]} genes x {num_df.shape[1]} clusters.")
                return num_df
        except Exception as e:
            print(f"[Atlas Warning] Could not read '{fp}': {e}")
    return None


def normalize_col_list(cols):
    """Accepts a single column name string or an iterable of column names."""
    if cols is None:
        return None
    if isinstance(cols, str):
        return [cols]
    return list(cols)


def merge_deg_and_counts(
    deg_df,
    counts_df,
    deg_gene_col=None,
    counts_gene_col=None,
    out_gene_col="gene_id",
):
    """
    Merges separate differential expression results (e.g. DESeq2/edgeR output) and a
    per-sample count matrix into one DataFrame for run_neuron_diagnostic_pipeline.
    Handles gene IDs stored in a named column, R's 'Unnamed: 0', or the DataFrame index.
    """
    deg = deg_df.copy()
    cnt = counts_df.copy()

    def _extract_gene_col(df, col_name):
        if col_name is not None:
            if col_name not in df.columns:
                raise KeyError(f"Column '{col_name}' not found. Available: {list(df.columns)}")
            return df.rename(columns={col_name: out_gene_col})
        for cand in ("gene_id", "gene", "wbid", "WBGene", "Unnamed: 0"):
            if cand in df.columns:
                return df.rename(columns={cand: out_gene_col})
        if not isinstance(df.index, pd.RangeIndex):
            idx_name = df.index.name or "index"
            return df.reset_index().rename(columns={idx_name: out_gene_col})
        return df.rename(columns={df.columns[0]: out_gene_col})

    deg = _extract_gene_col(deg, deg_gene_col)
    cnt = _extract_gene_col(cnt, counts_gene_col)

    deg[out_gene_col] = deg[out_gene_col].astype(str).str.strip()
    cnt[out_gene_col] = cnt[out_gene_col].astype(str).str.strip()

    overlap_cols = [c for c in cnt.columns if c != out_gene_col and c in deg.columns]
    if overlap_cols:
        cnt = cnt.drop(columns=overlap_cols)

    return pd.merge(deg, cnt, on=out_gene_col, how="inner")
