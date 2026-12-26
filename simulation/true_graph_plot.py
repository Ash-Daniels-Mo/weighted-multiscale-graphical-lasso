import numpy as np
import matplotlib.pyplot as plt

from simulation.data_generation import generate_graph


def PLOT_TRUE_GRAPHS(sample_sizes, p, block_settings, seed, save_path):

    tick_labels    = list(range(10, p + 1, 10))
    tick_positions = [t - 1 for t in tick_labels]

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, len(sample_sizes), figsize=(129 / 25.4, 2.12), dpi=300, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.8, wspace=0.28)

        for column, n in enumerate(sample_sizes):
            ax           = axes[0, column]
            _, adjacency = generate_graph(n, p, block_settings, seed + 1000 * column)

            ax.imshow(adjacency, cmap="Greys", interpolation="nearest", vmin=0, vmax=1, aspect="equal")
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, fontsize=8)
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels, fontsize=8)
            ax.tick_params(axis="both", length=2.5, width=0.5, color="#555", pad=2)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_edgecolor("#333")
            ax.set_title(f"$n = {n}$", fontsize=8.5, pad=4)

        fig.suptitle(f"$p = {p}$", fontsize=9.5, y=0.99)
        fig.supxlabel("Nodes", fontsize=9, y=0.015)
        fig.supylabel("Nodes", fontsize=9, x=0.012)
        fig.savefig(save_path)
        plt.show()
