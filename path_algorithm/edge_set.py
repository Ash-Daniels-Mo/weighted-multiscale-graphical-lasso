import numpy as np
import matplotlib.pyplot as plt


def extract_adjacency(beta, p, symmetry, threshold):
    adj = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            pos = j if j < i else j - 1
            if np.abs(beta[pos, i]) > threshold:
                adj[i, j] = 1
    if symmetry == "and":
        return adj * adj.T
    elif symmetry == "or":
        return ((adj + adj.T) > 0).astype(int)
    else:
        raise ValueError(f"symmetry must be 'and' or 'or', got '{symmetry}'")


def plot_level_adjacencies(path_results_dict, datasets_std, dataset_labels, symmetry, threshold):

    SYMMETRY  = symmetry
    THRESHOLD = threshold

    block_rows = [int(np.ceil(len(path_results_dict[name]["path_results"]) / 5)) for name, df in datasets_std]
    n_rows     = sum(block_rows)

    fig, axes = plt.subplots(n_rows, 5, figsize=(25, 5.625 * n_rows), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(hspace=0.85, wspace=0.40, top=0.93, bottom=0.05, left=0.05, right=0.97)

    for ax in axes.flat:
        ax.axis("off")

    row_offsets = [sum(block_rows[:k]) for k in range(len(block_rows))]

    for period_idx, (name, df) in enumerate(datasets_std):
        path_result = path_results_dict[name]
        levels      = path_result["path_results"]
        p           = df.shape[1]
        n           = df.shape[0]

        tick_labels    = list(range(10, p + 1, 10))
        tick_positions = [t - 1 for t in tick_labels]

        row_offset = row_offsets[period_idx]

        for col, level in enumerate(levels):
            r = row_offset + col // 5
            c = col % 5

            ax = axes[r, c]
            ax.axis("on")

            coefficients = level["u"] if isinstance(level["u"], np.ndarray) else np.array(level["u"])
            adj          = extract_adjacency(coefficients, p, symmetry=SYMMETRY, threshold=THRESHOLD)
            n_edges = int(np.triu(adj, k=1).sum())

            ax.imshow(adj, cmap="Greys", interpolation="nearest", vmin=0, vmax=1, aspect="equal")
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, fontsize=12, fontfamily="serif")
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels, fontsize=12, fontfamily="serif")
            ax.tick_params(axis="both", length=4.8, width=1.0, color="#555")
            for spine in ax.spines.values():
                spine.set_linewidth(1.3)
                spine.set_edgecolor("#333")

            ax.set_xlabel("Nodes", fontsize=13, fontfamily="serif", labelpad=6.4)
            ax.set_ylabel("Nodes", fontsize=13, fontfamily="serif", labelpad=6.4)
            ax.set_title(
                f"$\\lambda_2 = {level['lambda2']:.4f}$\n"
                f"clusters $= {level['n_clusters']}$,  edges $= {n_edges}$",
                fontsize=14.5, fontfamily="serif", pad=9.6
            )

    fig_height = fig.get_figheight()
    for period_idx, (name, df) in enumerate(datasets_std):
        top_y = axes[row_offsets[period_idx], 0].get_position().y1
        fig.text(
            0.5, top_y + 1.12 / fig_height,
            dataset_labels.get(name, name),
            ha="center", va="center",
            fontsize=24, fontfamily="serif", fontweight="bold", color="#111",
        )

    plt.show()
