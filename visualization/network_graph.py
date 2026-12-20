import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def plot_markov_graph(states, P):

    G = nx.DiGraph()

    for i, s1 in enumerate(states):
        for j, s2 in enumerate(states):
            prob = P[i, j]

            if prob > 0:
                G.add_edge(s1, s2, weight=prob)

    plt.figure(figsize=(10, 8))

    pos = nx.spring_layout(G, seed=42, k=2)

    node_colors = {
        "Crise": "lightcoral",
        "Transition": "gold",
        "Stabilite": "lightgreen",
        "Expansion": "orange"
    }

    colors = [node_colors.get(state, "lightblue") for state in G.nodes()]

    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=2200,
        node_color=colors
    )

    nx.draw_networkx_labels(
        G,
        pos,
        font_size=12,
        font_weight="bold"
    )

    for u, v, d in G.edges(data=True):

        if u == v:
            rad = 0.45
        elif (v, u) in G.edges():
            rad = 0.35 if u < v else -0.35
        else:
            rad = 0.0

        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v)],
            arrows=True,
            arrowstyle="-|>",
            arrowsize=35,
            width=2.5,
            min_source_margin=25,
            min_target_margin=25,
            connectionstyle=f"arc3,rad={rad}"
        )

    edge_labels = {
        (u, v): f"{u}→{v}\n{d['weight']:.1f}"
        for u, v, d in G.edges(data=True)
    }

    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=11,
        label_pos=0.35,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.8
        )
    )

    #plt.title("Graphe de transition Markov")
    plt.axis("off")

    output_file = OUTPUT_DIR / "markov_graph.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Graphe exporté vers : {output_file}"
    )