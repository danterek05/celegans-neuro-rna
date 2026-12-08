PW_PALETTE = {
    "1. Neuropeptide & Secretory": "#e63946",
    "2. Synaptic & Neurotransmitter": "#457b9d",
    "3. Receptors, GPCRs & Channels": "#2a9d8f",
    "4. Axon, Adhesion & ECM": "#8ecae6",
    "5. Transcription & Chromatin": "#9b5de5",
    "6. Proteostasis & Stress": "#f4a261",
    "7. Cellular & Lipid Metabolism": "#e9c46a",
    "8. Uncharacterized Neuronal": "#adb5bd",
}


def classify_pathway_text(pub: str, desc: str = "", domains: str = "", mg_go: str = "", loc_go: str = "") -> str:
    """
    Priority-ordered neurobiological pathway classifier.
    Checks Transcription (nhr-, hizr-) and Receptors (ckr-, npr-) BEFORE Neuropeptides
    to prevent keyword collisions on 'nuclear hormone receptor' and 'neuropeptide receptor'.
    """
    pub = str(pub).lower()
    txt = f"{pub} {desc} {domains} {mg_go} {loc_go}".lower()

    if pub.startswith((
        "nhr-", "hizr-", "ceh-", "lim-", "zag-", "egl-", "elt-", "set-", "ccch-",
        "bcl-", "ham-", "lin-", "mab-", "tra-", "alg-", "ztf-", "maf-", "hlh-",
        "unc-86", "ets-",
    )) or any(
        k in txt for k in (
            "nuclear hormone receptor", "nuclear receptor", "transcription",
            "dna-binding", "zinc finger", "rna-binding", "methyltransferase",
            "chromatin", "histone", "nuclease", "helicase", "splicing",
        )
    ):
        return "5. Transcription & Chromatin"

    if pub.startswith((
        "ckr-", "npr-", "dmsr-", "frpr-", "gnrr-", "tkr-", "ntr-", "sprr-",
        "srd-", "srh-", "str-", "sri-", "srj-", "srb-", "srx-", "srsx-", "srw-",
        "srz-", "gcy-", "nca-", "lgc-", "avr-", "deg-", "trp-", "clc-", "twk-",
        "shw-", "arrd-", "lrp-", "glb-", "glc-",
    )) or any(
        k in txt for k in (
            "g-protein coupled", "gpcr", "7tm", "chemoreceptor", "serpentine",
            "guanylyl cyclase", "ion channel", "cation channel", "potassium channel",
            "calcium channel", "chloride channel", "claudin", "arrestin", "globin",
            "receptor activity",
        )
    ):
        return "3. Receptors, GPCRs & Channels"

    if pub.startswith((
        "mod-", "ace-", "snf-", "unc-", "eat-", "cat-", "tph-", "cho-", "cha-",
        "dhhc-", "cab-", "snt-", "ric-", "drn-",
    )) or any(
        k in txt for k in (
            "synap", "neurotransmitter", "acetylcholinesterase", "serotonin",
            "dopamin", "vesicle", "exocytosis", "palmitoyltransferase",
        )
    ):
        return "2. Synaptic & Neurotransmitter"

    if pub.startswith(("flp-", "nlp-", "nssp-", "nspb-", "nsph-", "ins-", "ttr-", "far-")) or (
        "receptor" not in txt
        and any(k in txt for k in ("neuropeptide", "peptide hormone", "fmrf", "insulin", "transthyretin", "dense core"))
    ):
        return "1. Neuropeptide & Secretory"

    if pub.startswith((
        "gogo-", "igcm-", "zig-", "rig-", "lad-", "lam-", "clec-", "adt-",
        "nas-", "chtb-", "fmi-", "nid-", "let-", "pxn-", "cdh-", "fbl-",
    )) or any(
        k in txt for k in (
            "immunoglobulin", "ig-like", "thrombospondin", "adhesion", "axon",
            "lectin", "extracellular matrix", "metalloprotease", "chitin",
            "peptidase", "proteolysis", "cadherin",
        )
    ):
        return "4. Axon, Adhesion & ECM"

    if pub in ("f44e5.4", "f44e5.5") or pub.startswith((
        "abu-", "pqn-", "idpc-", "idpp-", "idpa-", "idpb-", "pgp-", "wht-",
        "mrp-", "ugt-", "cyp-", "gst-", "sod-", "mtl-", "pugs-", "scl-",
    )) or any(
        k in txt for k in (
            "heat shock", "hsp70", "unfolded protein", "abc transporter",
            "p-glycoprotein", "defense response", "detoxification",
            "endoplasmic reticulum", "chaperone", "glutathione", "cytochrome p450",
        )
    ):
        return "6. Proteostasis & Stress"

    if pub.startswith((
        "acdh-", "ech-", "hacd-", "elo-", "fat-", "ckb-", "sul-", "hmit-",
        "piit-", "folt-", "slc-", "acox-", "argk-", "lact-", "amx-", "acs-",
        "lagr-", "hex-",
    )) or any(
        k in txt for k in (
            "metaboli", "cataboli", "biosynthe", "oxidoreductase", "hydrolase",
            "transferase", "kinase", "phosphatase", "sulfatase", "dioxygenase",
            "lipid", "fatty acid", "transporter", "symporter", "mitochondri", "peroxisom",
        )
    ):
        return "7. Cellular & Lipid Metabolism"

    return "8. Uncharacterized Neuronal"


def build_pathway_map(hit_wbids, wb_to_pub, go_dict, mg) -> dict:
    """Annotates all candidate hit WormBase IDs into neurobiological pathway categories."""
    if not hit_wbids:
        return {}
    go_term_cols = [c for c in go_dict.columns if c != "wbid"]
    go_sub = go_dict[go_dict["wbid"].isin(hit_wbids)].set_index("wbid")
    wbgene_to_local_go = {
        wb: " ; ".join([c.split(" GO:")[0].lower() for c in go_term_cols if row[c] > 0])
        for wb, row in go_sub.iterrows()
    }
    func_hits = mg.getgenes(
        hit_wbids,
        fields="symbol,name,interpro.desc,go.BP.term,go.MF.term,go.CC.term",
        species=6239,
        verbose=False,
    )
    meta_func = {}
    for h in func_hits:
        wb = h.get("query")
        if not wb:
            continue
        desc = h.get("name", "")
        ipr = h.get("interpro", [])
        if isinstance(ipr, dict):
            ipr = [ipr]
        domains = ", ".join(list({d.get("desc", "") for d in ipr if d.get("desc")})[:2])
        g_terms = []
        for aspect in ("BP", "MF", "CC"):
            gl = h.get("go", {}).get(aspect, [])
            if isinstance(gl, dict):
                gl = [gl]
            g_terms.extend([g.get("term", "") for g in gl if g.get("term")])
        meta_func[wb] = (desc, domains, ", ".join(list(dict.fromkeys(g_terms))[:3]))

    return {
        w: classify_pathway_text(
            wb_to_pub.get(w, ""),
            *meta_func.get(w, ("", "", "")),
            wbgene_to_local_go.get(w, ""),
        )
        for w in hit_wbids
    }
