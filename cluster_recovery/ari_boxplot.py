import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


METHOD_COLORS = {"weighted": "#1F4E9D", "equal": "#2E8B57", "hierarchical": "#D55E00"}


def PLOT_ARI_BOXPLOT(cluster_table, correlations, sample_sizes, cluster_counts, title, weightings, weighting_labels,
                     save_path):

    methods     = [weighting_labels[weighting] for weighting in weightings] + ["hierarchical clustering"]
    names       = [weighting_labels[weighting] for weighting in weightings] + ["Hierarchical clustering"]
    colors      = [METHOD_COLORS[weighting] for weighting in weightings] + [METHOD_COLORS["hierarchical"]]
    ticks       = [0, 0.25, 0.5, 0.75, 1]
    tick_labels = ["0", "0.25", "0.5", "0.75", "1"]
    height      = 1.7 * len(correlations) + 1.0

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig   = plt.figure(figsize=(129 / 25.4, height), dpi=300)
        fig.patch.set_facecolor("white")
        outer = fig.add_gridspec(len(correlations), len(sample_sizes), left=0.16, right=0.985,
                                 bottom=0.62 / height + 0.05, top=1 - 0.42 / height, wspace=0.4, hspace=0.32)
        first = None

        for row, correlation in enumerate(correlations):
            for column, n in enumerate(sample_sizes):
                block = cluster_table[(cluster_table["correlation"] == correlation) & (cluster_table["n"] == n)]
                inner = outer[row, column].subgridspec(1, len(cluster_counts), wspace=0.06)

                for index, count in enumerate(cluster_counts):
                    ax    = fig.add_subplot(inner[0, index], sharey=first)
                    first = first or ax

                    for position, (method, color) in enumerate(zip(methods, colors)):
                        values = block[(block["method"] == method) & (block["cluster_count"] == count)]["ari"].values
                        boxes  = ax.boxplot([values], positions=[position], widths=0.7, patch_artist=True,
                                            boxprops=dict(linewidth=0.5), whiskerprops=dict(linewidth=0.5),
                                            capprops=dict(linewidth=0.5), medianprops=dict(linewidth=0.8))
                        boxes["boxes"][0].set(facecolor=color, alpha=0.55, edgecolor=color)
                        for part in ("whiskers", "caps"):
                            for line in boxes[part]:
                                line.set(color=color)
                        boxes["medians"][0].set(color="black")
                        for flier in boxes["fliers"]:
                            flier.set(markeredgecolor=color, marker="o", markersize=2, markeredgewidth=0.5)

                    ax.set_xlim(-0.6, len(methods) - 0.4)
                    ax.set_ylim(-0.05, 1.05)
                    ax.set_xticks([])
                    ax.set_yticks(ticks)
                    ax.set_yticklabels(tick_labels)
                    ax.grid(alpha=0.25, axis="y", linewidth=0.4)
                    ax.tick_params(axis="both", labelsize=7.5, length=2.5, width=0.5, pad=2)
                    for spine in ax.spines.values():
                        spine.set_linewidth(0.6)
                    ax.annotate(str(count), xy=(0.5, -0.02), xycoords="axes fraction", ha="center", va="top", fontsize=7.5,
                                bbox=dict(boxstyle="square,pad=0.25", facecolor="#e6e6e6", edgecolor="none"))
                    if index > 0:
                        ax.tick_params(axis="y", labelleft=False)
                    if index == 0 and column == 0:
                        ax.annotate(rf"$\chi = {correlation}$", xy=(0.075, 0.5), xycoords=("figure fraction", "axes fraction"),
                                    rotation=90, ha="center", va="center", fontsize=8.5)
                    if row == 0 and index == len(cluster_counts) // 2 - 1:
                        ax.annotate(f"$n = {n}$", xy=(1.03, 1.04), xycoords="axes fraction", ha="center", va="bottom",
                                    fontsize=8.5)

        fig.legend([Patch(facecolor=color, alpha=0.55, edgecolor=color) for color in colors], names,
                   loc="lower center", ncol=len(names), fontsize=8, frameon=False, handlelength=1.2,
                   handletextpad=0.5, columnspacing=1.0, bbox_to_anchor=(0.54, 0.0))
        fig.suptitle(title, fontsize=9.5, x=0.5725, y=1 - 0.06 / height)
        fig.supylabel("Adjusted Rand index", fontsize=9, x=0.012)
        fig.supxlabel("Number of clusters", fontsize=9, x=0.57, y=0.3 / height)
        if save_path is not None:
            fig.savefig(save_path)
        plt.show()
