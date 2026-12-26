import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from matplotlib import patheffects
from sklearn.decomposition import PCA
from adjustText import adjust_text


def PLOT_CLUSTERING_PATH(path_results_dict, datasets_std, variable_to_group, group_colors, dataset_labels, legend_title, linear_width, save_path):

    def _segment_color(member_indices, stock_sectors):
        sectors = set(stock_sectors[i] for i in member_indices)
        if len(sectors) == 1:
            return group_colors.get(next(iter(sectors)), "#555555"), 0.95
        return "#7f7f7f", 0.50

    def _to_screen(point):
        return linear_width * np.arcsinh(np.asarray(point, dtype=float) / linear_width)

    def _from_screen(point):
        return linear_width * np.sinh(point / linear_width)

    def _bezier_curve(p0, p1, curvature):
        p0 = _to_screen(p0)
        p1 = _to_screen(p1)
        mid = (p0 + p1) / 2.0
        direction = p1 - p0
        normal = np.array([-direction[1], direction[0]])
        norm_len = np.linalg.norm(normal)
        if norm_len > 1e-9:
            normal = normal / norm_len
        control = mid + normal * curvature * np.linalg.norm(direction)
        t = np.linspace(0, 1, 60).reshape(-1, 1)
        curve = _from_screen((1 - t) ** 2 * p0 + 2 * (1 - t) * t * control + t ** 2 * p1)
        return curve[:, 0], curve[:, 1]

    def _line_width(size):
        return min(0.9 + 0.35 * np.log2(size), 2.6)

    def _merge_tree(levels, coords):
        p        = coords.shape[0]
        members  = [np.array([i]) for i in range(p)]
        position = [coords[i] for i in range(p)]
        children = [[] for _ in range(p)]
        active   = np.arange(p)

        for lvl in levels:
            labels = np.asarray(lvl["clusters"])
            for cl in np.unique(labels):
                mask  = labels == cl
                nodes = np.unique(active[mask])
                if len(nodes) < 2:
                    continue
                union = np.flatnonzero(mask)
                members.append(union)
                position.append(coords[union].mean(axis=0))
                children.append(list(nodes))
                active[mask] = len(members) - 1

        roots = np.unique(active)
        if len(roots) > 1:
            members.append(np.arange(p))
            position.append(coords.mean(axis=0))
            children.append(list(roots))

        return members, position, children

    n_panels = len(datasets_std)
    height   = 2.85 * n_panels + 1.2
    scale_ticks = np.array([-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40])

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(n_panels, 1, figsize=(129 / 25.4, height), dpi=300, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.115, right=0.975, bottom=1.15 / height, top=1 - 0.5 / height, hspace=0.36)

        for ax_idx, (name, df) in enumerate(datasets_std):
            ax = axes[ax_idx, 0]

            levels = sorted(path_results_dict[name]["path_results"], key=lambda x: x["lambda2"])
            stocks = list(df.columns)
            p      = len(stocks)
            n      = df.shape[0]

            pca    = PCA(n_components=2)
            coords = pca.fit_transform(df.values.T)

            stock_sectors   = [variable_to_group.get(s, "Other") for s in stocks]
            stock_color_arr = [group_colors.get(sec, "#666666") for sec in stock_sectors]

            ax.set_facecolor("#EFEFEF")
            ax.grid(True, color="white", linewidth=0.7, zorder=0)
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xscale("asinh", linear_width=linear_width)
            ax.set_yscale("asinh", linear_width=linear_width)

            members, position, children = _merge_tree(levels, coords)
            root = len(members) - 1

            for node in range(p, len(members)):
                for child in children[node]:
                    color_c, alpha_c = _segment_color(members[child], stock_sectors)
                    xs, ys = _bezier_curve(position[child], position[node], 0.06)
                    ax.plot(xs, ys, color=color_c, linewidth=_line_width(len(members[child])), alpha=alpha_c,
                            solid_capstyle="round", solid_joinstyle="round", zorder=5 if alpha_c > 0.5 else 4)

            for node in range(p, root):
                color_n, alpha_n = _segment_color(members[node], stock_sectors)
                ax.scatter(position[node][0], position[node][1], color=color_n, alpha=min(1.0, alpha_n + 0.35),
                           s=6 + 1.6 * np.sqrt(len(members[node])), edgecolor="white", linewidth=0.4, zorder=7)

            ax.scatter(position[root][0], position[root][1], color="#222222", s=42, edgecolor="white", linewidth=0.7,
                       zorder=9)
            ax.scatter(coords[:, 0], coords[:, 1], c=stock_color_arr, s=22, edgecolor="white", linewidth=0.6, zorder=8)

            texts = [
                ax.text(coords[i, 0], coords[i, 1], s, fontsize=4.6, fontweight="bold", color="#111", zorder=3,
                        path_effects=[patheffects.withStroke(linewidth=0.8, foreground="white")])
                for i, s in enumerate(stocks)
            ]
            adjust_text(texts, ax=ax, expand=(1.4, 1.6), force_static=(1.0, 1.2), force_text=(0.8, 1.0), iter_lim=300,
                        only_move={"text": "xy", "static": "xy", "explode": "xy", "pull": "xy"},
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.3, alpha=0.6, shrinkA=1.5, shrinkB=1.5))

            var_exp = pca.explained_variance_ratio_
            ax.set_xlabel(f"PC1 ({var_exp[0] * 100:.1f}%)", fontsize=8, labelpad=2, color="#222")
            ax.set_ylabel(f"PC2 ({var_exp[1] * 100:.1f}%)", fontsize=8, labelpad=2, color="#222")
            ax.tick_params(labelsize=7, length=0, pad=2, color="#444")

            ax.annotate(f"{dataset_labels.get(name, name)}, $p = {p}$, $n = {n}$, {len(levels)} levels",
                        xy=(0.5, 1.015), xycoords="axes fraction", ha="center", va="bottom", fontsize=8.5,
                        color="#111")

            xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
            ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
            x_pad = (xmax - xmin) * 0.18
            y_pad = (ymax - ymin) * 0.18
            ax.set_xlim(xmin - x_pad, xmax + x_pad)
            ax.set_ylim(ymin - y_pad, ymax + y_pad)

            ax.xaxis.set_major_locator(FixedLocator(scale_ticks[(scale_ticks >= xmin - x_pad) & (scale_ticks <= xmax + x_pad)]))
            ax.yaxis.set_major_locator(FixedLocator(scale_ticks[(scale_ticks >= ymin - y_pad) & (scale_ticks <= ymax + y_pad)]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_locator(FixedLocator([]))
            ax.yaxis.set_minor_locator(FixedLocator([]))

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=group_colors[sec], markeredgecolor="white",
                   markeredgewidth=0.4, markersize=5.5, label=sec)
            for sec in group_colors.keys()
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, fontsize=6.6, title=legend_title,
                   title_fontsize=7.5, handletextpad=0.2, columnspacing=0.7, labelspacing=0.3,
                   bbox_to_anchor=(0.5, 0.0))
        fig.savefig(save_path)
        plt.show()
