import numpy as np


def lambda1_grid(X, n_lambda1, lambda1_ratio):

    gram         = np.abs(X.T @ X)
    np.fill_diagonal(gram, 0.0)
    lambda1_max  = gram.max()
    return lambda1_max * np.logspace(0.0, np.log10(lambda1_ratio), n_lambda1)


def lambda2_at_cluster_count(levels, cluster_count):

    for level in levels:
        if level["n_clusters"] <= cluster_count:
            return level["lambda2"]
    return levels[-1]["lambda2"]


def level_closest_to(levels, cluster_count):

    distance = [abs(level["n_clusters"] - cluster_count) for level in levels]
    return levels[int(np.argmin(distance))]
