import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import adjusted_rand_score

from simulation.data_generation import generate_block_model
from simulation.simulation_lambda_selection import level_closest_to
from simulation.fit_paths import FIT_MGLASSO_PATHS


def RUN_CLUSTER_RECOVERY(correlations, sample_sizes, p, n_datasets, seed, n_blocks, within_probability, cluster_counts,
                         weightings, weighting_labels, stars_settings, weight_settings, scan_settings, path_settings,
                         solver, solver_settings, n_jobs):

    rows = []

    for correlation_index, correlation in enumerate(correlations):
        for size_index, n in enumerate(sample_sizes):

            setting_seed = seed + 1000 * (len(sample_sizes) * correlation_index + size_index)
            datasets     = [generate_block_model(n, p, n_blocks, within_probability, correlation, setting_seed + replicate)
                            for replicate in range(n_datasets)]

            fits = Parallel(n_jobs=n_jobs)(
                delayed(FIT_MGLASSO_PATHS)(X, weightings, stars_settings, weight_settings, scan_settings,
                                           path_settings, solver, solver_settings, setting_seed + replicate)
                for replicate, (X, adjacency, labels) in enumerate(datasets)
            )

            for replicate, ((X, adjacency, labels), fit) in enumerate(zip(datasets, fits)):
                tree = linkage(X.T, method="ward")
                for count in cluster_counts:
                    for weighting in weightings:
                        level = level_closest_to(fit[weighting]["levels"], count)
                        rows.append({"correlation" : correlation, "n" : n, "replicate" : replicate,
                                     "cluster_count" : count, "method" : weighting_labels[weighting],
                                     "clusters_found" : int(level["n_clusters"]),
                                     "ari" : adjusted_rand_score(labels, level["clusters"])})
                    ward = fcluster(tree, t=count, criterion="maxclust")
                    rows.append({"correlation" : correlation, "n" : n, "replicate" : replicate,
                                 "cluster_count" : count, "method" : "hierarchical clustering",
                                 "clusters_found" : int(len(np.unique(ward))),
                                 "ari" : adjusted_rand_score(labels, ward)})

            table = pd.DataFrame(rows)
            block = table[(table["correlation"] == correlation) & (table["n"] == n)]
            names = [weighting_labels[weighting] for weighting in weightings]

            print(f"\n{'='*90}")
            print(f"  rho = {correlation}  |  n = {n}  |  p = {p}")
            print(f"{'='*90}")
            print(f"  {'':>9}  " + "  ".join(f"{name:^24}" for name in names) + f"  {'hierarchical':>14}")
            print(f"  {'clusters':>9}  " + "  ".join(f"{'ARI':>10}  {'off target':>12}" for _ in names) + f"  {'ARI':>14}")
            print(f"  {'-'*86}")
            for count in cluster_counts:
                cells = []
                for name in names:
                    mg  = block[(block["cluster_count"] == count) & (block["method"] == name)]
                    off = int((mg["clusters_found"] != count).sum())
                    cells.append(f"{mg['ari'].mean():>10.3f}  {off:>12}")
                hc = block[(block["cluster_count"] == count) & (block["method"] == "hierarchical clustering")]
                print(f"  {count:>9}  " + "  ".join(cells) + f"  {hc['ari'].mean():>14.3f}")

    return pd.DataFrame(rows)
