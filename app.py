import json
import os
import urllib.request
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from scipy.stats import spearmanr
import streamlit as st

# Import your Assignment 1 functions from your existing modules
from conservation import (
    build_msa,
    conservation_score,
    per_column_conservation,
    sp_score,
)
from network_analysis import generate_network, get_centralities

# Set page configuration
st.set_page_config(page_title="Bioinformatics Labs - NAJIHAH", layout="wide")


class SimpleRecord:
    def __init__(self, name, description, seq):
        self.name = name
        self.description = description
        self.seq = seq


# ---------------- Lab 1 Functions ----------------
def retrieve_data(id):
    """Retrieves the protein sequence data from NCBI without triggering blocked C extensions."""
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={id}&rettype=fasta&retmode=text&email=najihah.ak@graduate.utm.my"
    req = urllib.request.urlopen(url)
    fasta_text = req.read().decode("utf-8").strip()

    lines = fasta_text.splitlines()
    header = lines[0][1:]  # Remove '>'
    name = header.split()[0]
    seq = "".join(lines[1:])

    return SimpleRecord(name=name, description=header, seq=seq)


def get_basic_analysis(sequence):
    """Analyses the sequence and returns length, composition, molecular weight, and pI."""
    seq_str = str(sequence)
    seq_analysis = ProteinAnalysis(seq_str)

    length = len(seq_str)
    composition = seq_analysis.count_amino_acids()
    weight = seq_analysis.molecular_weight()
    pi = seq_analysis.isoelectric_point()

    return length, composition, weight, pi


# ---------------- Lab 2 Functions ----------------
def global_alignment(seq1, seq2, match_score, mismatch_score, gap_penalty):
    """Needleman-Wunsch Global Alignment Algorithm without external libraries."""
    n = len(seq1)
    m = len(seq2)

    score_matrix = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        score_matrix[i][0] = i * gap_penalty
    for j in range(1, m + 1):
        score_matrix[0][j] = j * gap_penalty

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                diag = score_matrix[i - 1][j - 1] + match_score
            else:
                diag = score_matrix[i - 1][j - 1] + mismatch_score

            up = score_matrix[i - 1][j] + gap_penalty
            left = score_matrix[i][j - 1] + gap_penalty

            score_matrix[i][j] = max(diag, up, left)

    align1 = ""
    align2 = ""
    i, j = n, m
    backtrace_path = [(i, j)]

    while i > 0 or j > 0:
        current_score = score_matrix[i][j]

        if i > 0 and j > 0:
            score_diag = (
                match_score if seq1[i - 1] == seq2[j - 1] else mismatch_score
            )
            if current_score == score_matrix[i - 1][j - 1] + score_diag:
                align1 = seq1[i - 1] + align1
                align2 = seq2[j - 1] + align2
                i -= 1
                j -= 1
                backtrace_path.append((i, j))
                continue

        if i > 0 and current_score == score_matrix[i - 1][j] + gap_penalty:
            align1 = seq1[i - 1] + align1
            align2 = "-" + align2
            i -= 1
            backtrace_path.append((i, j))
        else:
            align1 = "-" + align1
            align2 = seq2[j - 1] + align2
            j -= 1
            backtrace_path.append((i, j))

    final_score = score_matrix[n][m]
    return final_score, align1, align2, score_matrix, backtrace_path


def local_alignment(seq1, seq2, match_score, mismatch_score, gap_penalty):
    """Smith-Waterman Local Alignment Algorithm without external libraries."""
    n = len(seq1)
    m = len(seq2)

    score_matrix = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    max_score = 0
    max_pos = (0, 0)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                diag = score_matrix[i - 1][j - 1] + match_score
            else:
                diag = score_matrix[i - 1][j - 1] + mismatch_score

            up = score_matrix[i - 1][j] + gap_penalty
            left = score_matrix[i][j - 1] + gap_penalty

            score_matrix[i][j] = max(0, diag, up, left)

            if score_matrix[i][j] >= max_score:
                max_score = score_matrix[i][j]
                max_pos = (i, j)

    align1 = ""
    align2 = ""
    i, j = max_pos
    backtrace_path = [(i, j)]

    while i > 0 and j > 0 and score_matrix[i][j] > 0:
        current_score = score_matrix[i][j]
        score_diag = (
            match_score if seq1[i - 1] == seq2[j - 1] else mismatch_score
        )

        if current_score == score_matrix[i - 1][j - 1] + score_diag:
            align1 = seq1[i - 1] + align1
            align2 = seq2[j - 1] + align2
            i -= 1
            j -= 1
            backtrace_path.append((i, j))
        elif current_score == score_matrix[i - 1][j] + gap_penalty:
            align1 = seq1[i - 1] + align1
            align2 = "-" + align2
            i -= 1
            backtrace_path.append((i, j))
        else:
            align1 = "-" + align1
            align2 = seq2[j - 1] + align2
            j -= 1
            backtrace_path.append((i, j))

    return max_score, align1, align2, score_matrix, backtrace_path


def style_alignment_matrix(matrix, seq1, seq2, path):
    """Formats the DP matrix into a Pandas DataFrame and highlights the backtrace path."""
    row_labels = ["- (0)"] + [
        f"{char} ({idx+1})" for idx, char in enumerate(seq1)
    ]
    col_labels = ["- (0)"] + [
        f"{char} ({idx+1})" for idx, char in enumerate(seq2)
    ]

    df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
    path_set = set(path)

    def highlight_cells(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for r_idx in range(len(row_labels)):
            for c_idx in range(len(col_labels)):
                if (r_idx, c_idx) in path_set:
                    styles.iloc[r_idx, c_idx] = (
                        "background-color: #2e7d32; color: white; font-weight: bold;"
                    )
        return styles

    return df.style.apply(highlight_cells, axis=None)


# ---------------- Assignment 1 Helpers ----------------
def _clean_fasta_seq(raw_val: str) -> str:
    """Strips FASTA header line (if present) and whitespace/newlines."""
    lines = [
        line.strip()
        for line in str(raw_val).splitlines()
        if line.strip() and not line.strip().startswith(">")
    ]
    return "".join(lines).upper()


def find_cache_file(folder="data"):
    """Finds the cached JSON file saved by data_fetch.py inside data/."""
    preferred = os.path.join(folder, "task1_CASP3_dataset.json")
    if os.path.exists(preferred):
        return preferred
    if not os.path.exists(folder):
        return None
    json_files = sorted(
        [f for f in os.listdir(folder) if f.endswith(".json")],
        reverse=True,
    )
    return os.path.join(folder, json_files[0]) if json_files else None


@st.cache_data
def compute_family_alignments(proteins, families):
    """Computes MSA, SP score, per-column conservation, and mean conservation once."""
    results = {}
    for prot in proteins:
        fam_data = families[prot]
        if isinstance(fam_data, dict):
            labels = list(fam_data.keys())
            seqs = [_clean_fasta_seq(v) for v in fam_data.values()]
        else:
            labels = [
                item.get("species", f"Seq_{i+1}")
                for i, item in enumerate(fam_data)
            ]
            seqs = [
                _clean_fasta_seq(item.get("sequence", ""))
                for item in fam_data
            ]

        aligned = build_msa(seqs)
        results[prot] = {
            "labels": labels,
            "aligned": aligned,
            "sp_score": sp_score(aligned),
            "per_col": per_column_conservation(aligned),
            "conservation": round(conservation_score(aligned), 4),
        }
    return results


# ---------------- UI ----------------
st.title("Bioinformatics Practical Labs - NAJIHAH")

tab1, tab2, tab3 = st.tabs([
    "Lab 1: Protein Retrieval & Analysis",
    "Lab 2: Pairwise Sequence Alignment",
    "Assignment 1: Conservation & Connectivity",
])

# ------------------------------------------
# TAB 1: LAB 1
# ------------------------------------------
with tab1:
    st.header("Lab 1 - Protein Sequence Retrieval & Basic Analysis")

    protein_id = st.text_input("Enter Uniprot ID", key="lab1_input")
    retrieve = st.button("Retrieve", key="lab1_btn")

    if retrieve:
        if protein_id.strip() != "":
            try:
                record = retrieve_data(protein_id.strip())
                seq_len, aa_comp, mol_weight, iso_point = get_basic_analysis(
                    record.seq
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Retrieved Protein")
                    st.write(f"**Name:** {record.name}")
                    st.write(f"**Description:** {record.description}")
                    st.write("**Sequence:**")
                    st.code(str(record.seq), language="text")

                with col2:
                    st.subheader("Basic Protein Analysis")
                    st.write(f"**Sequence Length:** {seq_len}")
                    st.write(f"**Amino Acids Composition:** {aa_comp}")
                    st.write(f"**Molecular Weight:** {mol_weight:.2f}")
                    st.write(f"**Isoelectric Point:** {iso_point:.2f}")

            except Exception as e:
                st.error(f"Error retrieving protein data: {e}")
        else:
            st.warning("Please enter Uniprot ID")

# ------------------------------------------
# TAB 2: LAB 2
# ------------------------------------------
with tab2:
    st.header("Lab 2 - Pairwise Sequence Alignment")

    col_seq1, col_seq2 = st.columns(2)
    with col_seq1:
        seq1_input = (
            st.text_input("Sequence 1 (Vertical / Rows)", value="GATTACA")
            .strip()
            .upper()
        )
    with col_seq2:
        seq2_input = (
            st.text_input("Sequence 2 (Horizontal / Columns)", value="GCATGCU")
            .strip()
            .upper()
        )

    col_type, col_match, col_mismatch, col_gap = st.columns([2, 1, 1, 1])
    with col_type:
        align_type = st.radio(
            "Alignment Type",
            options=[
                "Global Alignment (Needleman-Wunsch)",
                "Local Alignment (Smith-Waterman)",
            ],
            horizontal=True,
        )
    with col_match:
        match_score = st.number_input("Match Score", value=1, step=1)
    with col_mismatch:
        mismatch_score = st.number_input("Mismatch Score", value=-1, step=1)
    with col_gap:
        gap_penalty = st.number_input("Gap Penalty", value=-2, step=1)

    align_btn = st.button("Align Sequences", type="primary")

    if align_btn:
        if not seq1_input or not seq2_input:
            st.warning("Please enter both Sequence 1 and Sequence 2.")
        else:
            if "Global" in align_type:
                score, aln1, aln2, matrix, path = global_alignment(
                    seq1_input,
                    seq2_input,
                    match_score,
                    mismatch_score,
                    gap_penalty,
                )
            else:
                score, aln1, aln2, matrix, path = local_alignment(
                    seq1_input,
                    seq2_input,
                    match_score,
                    mismatch_score,
                    gap_penalty,
                )

            match_line = ""
            for a, b in zip(aln1, aln2):
                if a == b:
                    match_line += "|"
                elif a == "-" or b == "-":
                    match_line += " "
                else:
                    match_line += "."

            st.divider()

            res_col1, res_col2 = st.columns([1, 2])
            with res_col1:
                st.subheader("Alignment Score")
                st.metric(label="Optimal Score", value=score)

            with res_col2:
                st.subheader("Aligned Sequences")
                alignment_display = (
                    f"Seq 1: {aln1}\n       {match_line}\nSeq 2: {aln2}"
                )
                st.code(alignment_display, language="text")

            st.subheader("Dynamic Programming Matrix & Backtrace Path")
            st.caption(
                "Green highlighted cells indicate the optimal backtrace path."
            )
            styled_df = style_alignment_matrix(
                matrix, seq1_input, seq2_input, path
            )
            st.dataframe(styled_df, use_container_width=True)

# ------------------------------------------
# TAB 3: ASSIGNMENT 1
# ------------------------------------------
with tab3:
    st.header("Assignment 1 — Are Well-Connected Proteins Well Conserved?")
    st.info("Seed protein from matric number ending in **4**: **CASP3**")

    st.text_input("Seed Protein", value="CASP3", disabled=True, key="a1_seed")

    cache_file = find_cache_file("data")
    if not cache_file:
        st.error(
            "No cached dataset found in `data/`. Run `python data_fetch.py` first so the app can run offline."
        )
    else:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)

        retrieval_date = cached.get("retrieval_date", "Unknown")
        proteins = cached["proteins"]
        families = cached["families"]
        raw_edges = cached.get("network_records", cached.get("network_edges", []))
        edges_df = pd.DataFrame(raw_edges)

        st.success(
            f"Offline cache loaded from `{cache_file}` (Retrieval date: **{retrieval_date}**)"
        )

        # Compute/cache MSA & conservation
        msa_results = compute_family_alignments(proteins, families)

        # Build network & centralities
        G = generate_network(edges_df, proteins)
        cent_df = get_centralities(G)
        cent_df["Conservation"] = cent_df["Protein"].map(
            lambda p: msa_results[p]["conservation"]
        )

        # --- 1. PPI Data ---
        st.subheader("1. PPI Data")
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Nodes (Proteins)", G.number_of_nodes())
        m_col2.metric("Edges (Score ≥ 0.7)", G.number_of_edges())
        m_col3.metric("Retrieval Date", str(retrieval_date))

        g_col, t_col = st.columns([1.2, 1])
        with g_col:
            fig_g, ax_g = plt.subplots(figsize=(7, 5))
            pos = nx.spring_layout(G, seed=42, k=0.6)
            node_colors = [
                "#E63946" if n == "CASP3" else "#457B9D" for n in G.nodes()
            ]
            node_sizes = [250 + G.degree(n) * 60 for n in G.nodes()]
            nx.draw_networkx_edges(G, pos, alpha=0.4, ax=ax_g)
            nx.draw_networkx_nodes(
                G, pos, node_color=node_colors, node_size=node_sizes, ax=ax_g
            )
            nx.draw_networkx_labels(
                G, pos, font_size=8, font_weight="bold", ax=ax_g
            )
            ax_g.set_title("CASP3 Subnetwork (STRING Combined Score ≥ 0.7)")
            ax_g.axis("off")
            st.pyplot(fig_g)

        with t_col:
            st.markdown("**Interaction Table**")
            st.dataframe(edges_df, use_container_width=True, height=380)

        # --- 2. Centrality Measures ---
        st.subheader("2. Centrality Measures")
        st.dataframe(cent_df, use_container_width=True)
        st.caption(
            "Proteins with high Degree or PageRank act as major interaction hubs in the subnetwork, while high Betweenness marks bridge nodes connecting different pathways."
        )

        # --- 3. Conservation ---
        st.subheader("3. Conservation")
        selected_prot = st.selectbox(
            "Choose a protein to view its alignment and per-column conservation:",
            options=proteins,
            key="a1_prot_select",
        )
        p_res = msa_results[selected_prot]

        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric("Mean Conservation (bits)", p_res["conservation"])
        c_m2.metric("Sum-of-Pairs (SP) Score", p_res["sp_score"])
        c_m3.metric("Alignment Length", len(p_res["per_col"]))

        fig_c, ax_c = plt.subplots(figsize=(10, 2.5))
        col_vals = [v if v is not None else 0.0 for v in p_res["per_col"]]
        ax_c.bar(range(1, len(col_vals) + 1), col_vals, color="#2A9D8F", width=1.0)
        ax_c.set_xlabel("Alignment Column")
        ax_c.set_ylabel("Conservation (bits)")
        ax_c.set_title(f"{selected_prot} — Per-Column Conservation")
        st.pyplot(fig_c)

        with st.expander("View Multiple Sequence Alignment", expanded=False):
            aln_lines = [
                f"{lbl:<22} {seq}"
                for lbl, seq in zip(p_res["labels"], p_res["aligned"])
            ]
            st.code("\n".join(aln_lines), language="text")

        # --- 4. Analysis and Interpretation ---
        st.subheader("4. Analysis and Interpretation")
        centrality_options = [
            "Degree",
            "Betweenness",
            "Closeness",
            "Eigenvector",
            "PageRank",
        ]
        chosen_cent = st.selectbox(
            "Choose centrality measure for scatter plot:",
            options=centrality_options,
            key="a1_cent_select",
        )

        spearman_rows = []
        for c_name in centrality_options:
            rho, p_val = spearmanr(cent_df[c_name], cent_df["Conservation"])
            spearman_rows.append({
                "Centrality": c_name,
                "Spearman ρ": round(float(rho), 4),
                "p-value": round(float(p_val), 4),
            })
        spearman_df = pd.DataFrame(spearman_rows)

        s_col1, s_col2 = st.columns([1.2, 1])
        with s_col1:
            fig_s, ax_s = plt.subplots(figsize=(6.5, 4.5))
            ax_s.scatter(
                cent_df[chosen_cent],
                cent_df["Conservation"],
                color="#264653",
                s=65,
            )
            for _, row in cent_df.iterrows():
                ax_s.annotate(
                    row["Protein"],
                    (row[chosen_cent], row["Conservation"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                )
            ax_s.set_xlabel(f"{chosen_cent} Centrality")
            ax_s.set_ylabel("Conservation Score (bits)")
            ax_s.set_title(f"Conservation vs. {chosen_cent}")
            ax_s.grid(True, linestyle=":", alpha=0.5)
            st.pyplot(fig_s)

        with s_col2:
            st.markdown("**Spearman Correlation Across All 5 Centralities**")
            st.dataframe(spearman_df, use_container_width=True)
            st.markdown(
                "No, within this **CASP3** subnetwork, better-connected proteins are not significantly more conserved. "
                "Spearman rank correlations across all five centrality measures are weak-to-moderate and statistically non-significant "
                "(highest: PageRank $\\rho = 0.3403, p = 0.1312$; Degree and Closeness $\\rho = 0.3297, p = 0.1444$), "
                "with `CASP3` (degree centrality `1.0`, conservation `3.8502` bits) less conserved than hubs like `ACTB` or `CTNNB1`.\n\n"
                "This relationship may not hold in general for two reasons: "
                "1.**Subnetwork truncation:** restricting the graph to 21 `CASP3`-linked proteins omits external partners outside this slice, distorting degree and path centralities; and "
                "2. **Disordered interaction regions:** hub proteins frequently bind partners via flexible, intrinsically disordered regions or short linear motifs that tolerate higher sequence variation than conserved catalytic cores."
            )