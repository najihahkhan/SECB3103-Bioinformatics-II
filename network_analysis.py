import networkx as nx
import pandas as pd


def generate_network(dataframe: pd.DataFrame, nodes: list[str] | None = None) -> nx.Graph:
    """Task 3.1: Builds and returns an undirected NetworkX graph from the interaction DataFrame."""
    G = nx.Graph()
    if nodes:
        G.add_nodes_from(nodes)

    if dataframe is None or dataframe.empty:
        return G

    col_a = "preferredName_A" if "preferredName_A" in dataframe.columns else "stringId_A"
    col_b = "preferredName_B" if "preferredName_B" in dataframe.columns else "stringId_B"

    if col_a not in dataframe.columns or col_b not in dataframe.columns:
        return G

    for _, row in dataframe.iterrows():
        u = str(row[col_a]).strip()
        v = str(row[col_b]).strip()
        if not u or not v or u == v:
            continue
        if nodes and (u not in nodes or v not in nodes):
            continue
        weight = float(row["score"]) if "score" in row and pd.notna(row["score"]) else 1.0
        G.add_edge(u, v, weight=weight)

    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Task 3.2: Computes the five centrality measures from Appendix B for every protein."""
    if network_graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=["Protein", "Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]
        )

    deg = nx.degree_centrality(network_graph)
    bet = nx.betweenness_centrality(network_graph, normalized=True)
    clo = nx.closeness_centrality(network_graph)

    try:
        eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = nx.eigenvector_centrality_numpy(network_graph)

    pr = nx.pagerank(network_graph, alpha=0.85)

    rows = []
    for node in network_graph.nodes():
        rows.append({
            "Protein": node,
            "Degree": round(float(deg[node]), 4),
            "Betweenness": round(float(bet[node]), 4),
            "Closeness": round(float(clo[node]), 4),
            "Eigenvector": round(float(eig[node]), 4),
            "PageRank": round(float(pr[node]), 4),
        })

    df = pd.DataFrame(rows).sort_values(by=["Degree", "PageRank"], ascending=False)
    return df.reset_index(drop=True)