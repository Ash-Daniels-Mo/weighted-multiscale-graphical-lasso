import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram


def PLOT_CLUSTERING_DENDROGRAM(path_results_dict, datasets_std, variable_to_group, group_colors, dataset_labels, legend_title, save_path):

    cross_sector_color = "#000000"

    def build_linkage_from_path(levels, p):
        levels_sorted = sorted(levels, key=lambda x: x["lambda2"])

        node_of_member = {i: i for i in range(p)}
        cluster_size   = {i: 1 for i in range(p)}
        next_node      = p
        Z_rows         = []

        heights    = [lvl["lambda2"] for lvl in levels_sorted]
        max_lambda = max(heights) if max(heights) > 0 else 1.0

        prev_labels = np.array(levels_sorted[0]["clusters"])

        for li in range(1, len(levels_sorted)):
            curr_labels = np.array(levels_sorted[li]["clusters"])
            height      = levels_sorted[li]["lambda2"]
            if height <= 0:
                height = 1e-6

            for cc in np.unique(curr_labels):
                members_now = np.where(curr_labels == cc)[0]

                node_ids = []
                seen     = set()
                for m in members_now:
                    nd = node_of_member[m]
                    if nd not in seen:
                        seen.add(nd)
                        node_ids.append(nd)

                if len(node_ids) <= 1:
                    continue

                merged = node_ids[0]
                for k in range(1, len(node_ids)):
                    a = merged
                    b = node_ids[k]
                    new_size = cluster_size[a] + cluster_size[b]
                    Z_rows.append([a, b, height, new_size])
                    cluster_size[next_node] = new_size
                    merged = next_node
                    next_node += 1

                for m in members_now:
                    node_of_member[m] = merged

            prev_labels = curr_labels.copy()

        roots = list(dict.fromkeys(node_of_member.values()))
        if len(roots) > 1:
            merged = roots[0]
            for k in range(1, len(roots)):
                a = merged
                b = roots[k]
                new_size = cluster_size[a] + cluster_size[b]
                Z_rows.append([a, b, max_lambda * 1.05, new_size])
                cluster_size[next_node] = new_size
                merged = next_node
                next_node += 1

        Z = np.array(Z_rows, dtype=float)

        order = np.argsort(Z[:, 2], kind="stable")
        Z = Z[order]
        for r in range(1, len(Z)):
            if Z[r, 2] <= Z[r - 1, 2]:
                Z[r, 2] = Z[r - 1, 2] + 1e-6

        return Z

    n_panels = len(datasets_std)

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, n_panels, figsize=(129 / 25.4, 6.9), dpi=300, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.98 / 6.9, top=1 - 0.5 / 6.9, wspace=0.34)

        for ax_idx, (name, df) in enumerate(datasets_std):
            ax = axes[0, ax_idx]

            levels = sorted(path_results_dict[name]["path_results"], key=lambda x: x["lambda2"])
            stocks = list(df.columns)
            p      = len(stocks)
            n      = df.shape[0]

            Z = build_linkage_from_path(levels, p)
            assert Z.shape[0] == p - 1, f"linkage has {Z.shape[0]} rows, expected {p - 1}"

            node_sectors = {i: {variable_to_group.get(stocks[i], "Other")} for i in range(p)}
            for r in range(Z.shape[0]):
                node_sectors[p + r] = node_sectors[int(Z[r, 0])] | node_sectors[int(Z[r, 1])]

            link_colors = {}
            for r in range(Z.shape[0]):
                secs = node_sectors[p + r]
                link_colors[p + r] = group_colors.get(next(iter(secs)), cross_sector_color) if len(secs) == 1 else cross_sector_color

            def link_color_func(node_id):
                if node_id < p:
                    return group_colors.get(variable_to_group.get(stocks[node_id], "Other"), cross_sector_color)
                return link_colors.get(node_id, cross_sector_color)

            for spine in ax.spines.values():
                spine.set_visible(False)

            dendrogram(Z, labels=stocks, ax=ax, orientation="right", link_color_func=link_color_func, leaf_font_size=4.4)

            for collection in ax.collections:
                collection.set_linewidth(0.8)

            ax.set_xscale("log", nonpositive="clip")
            ax.set_xlim(Z[:, 2].max() * 1.5, Z[:, 2].min() / 1.5)
            ax.invert_xaxis()

            for lbl in ax.get_yticklabels():
                sec = variable_to_group.get(lbl.get_text(), "Other")
                lbl.set_color(group_colors.get(sec, "#555555"))
                lbl.set_fontweight("bold")
                lbl.set_fontsize(4.4)

            ax.set_xlabel(r"$\lambda_2$", fontsize=8, labelpad=2, color="#222")
            ax.tick_params(axis="x", labelsize=7, length=2.5, width=0.5, pad=2, color="#444")
            ax.tick_params(axis="y", length=0, pad=1.5)

            ax.set_title(f"{dataset_labels.get(name, name)}\n$p = {p}$, $n = {n}$, {len(levels)} levels", fontsize=7.5,
                         color="#111", pad=4)

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=group_colors[sec], markeredgecolor="white",
                   markeredgewidth=0.4, markersize=5.5, label=sec)
            for sec in group_colors.keys()
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, fontsize=6.6, title=legend_title,
                   title_fontsize=7.5, handletextpad=0.2, columnspacing=0.7, labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(save_path)
        plt.show()
