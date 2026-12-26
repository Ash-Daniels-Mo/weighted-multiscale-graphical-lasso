import numpy as np
import matplotlib.pyplot as plt

from application.cluster_summary import within_cluster_correlation, between_cluster_correlation


def PLOT_WITHIN_CLUSTER_CORRELATION(path_results_dict, datasets_std, dataset_labels, save_path):

    n_panels = len(datasets_std)

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, n_panels, figsize=(129 / 25.4, 2.65), dpi=300, sharex=True, sharey=True, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.1, right=0.985, bottom=0.88 / 2.65, top=1 - 0.4 / 2.65, wspace=0.12)

        for period_idx, (name, df) in enumerate(datasets_std):
            ax     = axes[0, period_idx]
            levels = path_results_dict[name]["path_results"]

            cluster_counts, mean_within, background = [], [], []

            for level in levels:
                clusters   = level["clusters"]
                n_clusters = len(np.unique(clusters))
                if n_clusters == len(clusters) or n_clusters == 1:
                    continue

                table      = within_cluster_correlation(df, clusters)
                pair_count = table["size"] * (table["size"] - 1) / 2

                cluster_counts.append(n_clusters)
                mean_within.append(float((table["within_correlation"] * pair_count).sum() / pair_count.sum()))
                background.append(between_cluster_correlation(df, clusters))

            ax.plot(cluster_counts, mean_within, color="#1f4e9c", lw=1.1, marker="o", ms=1.8,
                    label="average within-cluster correlation")
            ax.plot(cluster_counts, background, color="#D55E00", lw=1.1, marker="o", ms=1.8,
                    label="between-cluster correlation")

            if period_idx == 0:
                ax.invert_xaxis()
            if period_idx == 0:
                ax.set_ylabel("correlation", fontsize=8, labelpad=2)
            ax.set_title(dataset_labels.get(name, name), fontsize=8, pad=4)
            ax.grid(alpha=0.25, linewidth=0.4)
            ax.tick_params(axis="both", labelsize=7, length=2.5, width=0.5, pad=2)
            ax.tick_params(axis="y", labelleft=True)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.supxlabel("number of clusters", fontsize=8, x=0.5425, y=0.44 / 2.65)
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False,
                   handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(save_path)
        plt.show()
