import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from path_algorithm.edge_set import extract_adjacency


def PLOT_CLUSTER_GRAPH(path_results_dict, datasets_std, dataset_labels, selected_levels, symmetry, threshold, palette,
                       isolated_color, within_color, between_color, seed, region_width, min_dist, node_size, label_size, save_path):

    def _poisson_points(n, x_center, y_center, half_width, half_height, point_seed, distance):
        rng      = np.random.RandomState(point_seed)
        points   = []
        attempts = 0
        while len(points) < n:
            candidate = np.array([rng.uniform(x_center - half_width, x_center + half_width),
                                  rng.uniform(y_center - half_height, y_center + half_height)])
            if all(np.linalg.norm(candidate - point) >= distance for point in points):
                points.append(candidate)
            attempts += 1
            if attempts >= 10000:
                distance *= 0.92
                attempts  = 0
        return np.array(points)

    def _box_side(n):
        return 1.3 * min_dist * np.sqrt(n) + min_dist

    def _layout(cluster_ids, period_seed):
        p      = len(cluster_ids)
        coords = np.zeros((p, 2))
        colors = [isolated_color] * p

        groups   = [np.where(cluster_ids == cid)[0] for cid in np.unique(cluster_ids)]
        clusters = sorted([g for g in groups if len(g) > 1], key=lambda g: -len(g))
        isolated = [g[0] for g in groups if len(g) == 1]

        gap        = 0.1
        areas      = [_box_side(len(members)) ** 2 for members in clusters]
        full_width = region_width - 0.0
        n_shelves  = max(1, int(np.ceil(sum(areas) / (full_width * 1.15))))
        loads      = [0.0] * n_shelves
        shelves    = [[] for _ in range(n_shelves)]
        for members, area in zip(clusters, areas):
            target = int(np.argmin(loads))
            shelves[target].append((members, area))
            loads[target] += area
        shelf_height = max(loads) / (full_width - gap * (max(len(shelf) for shelf in shelves) - 1))

        y_top = 0.0
        for shelf_idx, shelf in enumerate(shelves):
            usable = full_width - gap * (len(shelf) - 1)
            x_left = -full_width / 2.0
            for slot, (members, area) in enumerate(shelf):
                width    = usable * area / loads[shelf_idx]
                points   = _poisson_points(len(members), x_left + width / 2.0, y_top - shelf_height / 2.0,
                                           width / 2.0 - min_dist / 2.0, shelf_height / 2.0 - min_dist / 2.0,
                                           period_seed + 100 * shelf_idx + slot, min_dist)
                for k, idx in enumerate(members):
                    coords[idx] = points[k]
                x_left += width + gap
            y_top -= shelf_height + gap

        for k, members in enumerate(clusters):
            for idx in members:
                colors[idx] = palette[k]

        if isolated:
            band_height = 2.2 * min_dist * np.ceil(len(isolated) * 1.8 * min_dist / region_width) + min_dist
            points = _poisson_points(len(isolated), 0.0, y_top - band_height / 2.0, region_width / 2.0 - min_dist / 2.0,
                                     band_height / 2.0 - min_dist / 2.0, period_seed + 5000, min_dist)
            for k, idx in enumerate(isolated):
                coords[idx] = points[k]
            y_top -= band_height

        return coords, colors, y_top

    n_panels = len(datasets_std)
    panels   = []
    for ax_idx, (name, df) in enumerate(datasets_std):
        level        = path_results_dict[name]["path_results"][selected_levels[name]]
        p            = df.shape[1]
        coefficients = level["u"] if isinstance(level["u"], np.ndarray) else np.array(level["u"])
        adjacency    = extract_adjacency(coefficients, p, symmetry=symmetry, threshold=threshold)
        cluster_ids  = np.array(level["clusters"])
        coords, colors, y_bottom = _layout(cluster_ids, seed + 1000 * ax_idx)
        panels.append((name, df, level, adjacency, cluster_ids, coords, colors, y_bottom))

    x_half  = region_width / 2.0 + 0.2
    heights = [abs(panel[7]) + 0.2 for panel in panels]
    width_in = 129 / 25.4
    axes_width = width_in * 0.96
    unit = axes_width / (2 * x_half)
    axes_heights = [h * unit for h in heights]
    title_space  = 0.28
    legend_space = 0.35
    total_height = sum(axes_heights) + n_panels * title_space + legend_space + 0.05

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=(width_in, total_height), dpi=300)
        fig.patch.set_facecolor("white")

        y_cursor = total_height - 0.05
        for (name, df, level, adjacency, cluster_ids, coords, colors, y_bottom), axes_height in zip(panels, axes_heights):
            y_cursor -= title_space
            ax = fig.add_axes([0.02, (y_cursor - axes_height) / total_height, 0.96, axes_height / total_height])
            y_cursor -= axes_height

            p     = df.shape[1]
            edges = [(i, j) for i in range(p) for j in range(i + 1, p) if adjacency[i, j] > 0]

            within  = [[coords[i], coords[j]] for i, j in edges if cluster_ids[i] == cluster_ids[j]]
            between = [[coords[i], coords[j]] for i, j in edges if cluster_ids[i] != cluster_ids[j]]
            ax.add_collection(LineCollection(within, colors=within_color, linewidths=0.5, alpha=0.9, zorder=1))
            ax.add_collection(LineCollection(between, colors=between_color, linewidths=0.2, alpha=0.22, zorder=2))

            ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=node_size, edgecolors="#333333", linewidths=0.4, zorder=3)
            for i, stock in enumerate(df.columns):
                ax.text(coords[i, 0], coords[i, 1], stock, ha="center", va="center", fontsize=label_size, fontweight="bold",
                        color="#1a1a4a", zorder=4)

            ax.set_xlim(-x_half, x_half)
            ax.set_ylim(y_bottom - 0.2, 0.2)
            ax.set_aspect("equal")
            ax.axis("off")

            n_clusters = len(np.unique(cluster_ids))
            fig.text(0.5, (y_cursor + axes_height + 0.06) / total_height,
                     f"{dataset_labels.get(name, name)}, level {selected_levels[name]}, {n_clusters} clusters, "
                     f"{len(edges)} edges", ha="center", va="bottom", fontsize=8, color="#111")

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=isolated_color, markeredgecolor="#333333",
                   markeredgewidth=0.4, markersize=6, label="singleton"),
            Line2D([0], [0], color=within_color, lw=1.2, alpha=0.9, label="edge within a cluster"),
            Line2D([0], [0], color=between_color, lw=1.2, alpha=0.5, label="edge between clusters"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=1.8,
                   columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(save_path)
        plt.show()
