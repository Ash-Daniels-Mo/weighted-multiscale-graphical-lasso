import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.covariance import empirical_covariance

from solvers.solver_helpers import build_solver_cache, pair_differences


def CORRELATION_PROFILE_VECTORS(X):

    n, p         = X.shape
    covariance   = empirical_covariance(X)
    beta_profile = np.empty((p - 1, p))
    for i in range(p):
        others             = np.concatenate([np.arange(i), np.arange(i + 1, p)])
        beta_profile[:, i] = covariance[others, i]
    return beta_profile


def BUILD_FUSION_WEIGHTS(X, k_neighbors, phi_grid, scaling):

    n, p      = X.shape
    cache     = build_solver_cache(X)
    pair_head = cache["pair_head"]
    pair_tail = cache["pair_tail"]

    beta_pilot = CORRELATION_PROFILE_VECTORS(X)
    distance   = np.linalg.norm(pair_differences(beta_pilot, pair_head, pair_tail, cache["tau_map"]), axis=0)

    distance_matrix                        = np.zeros((p, p))
    distance_matrix[pair_head, pair_tail]  = distance
    distance_matrix[pair_tail, pair_head]  = distance

    neighbors = np.zeros((p, p), dtype=bool)
    for i in range(p):
        order          = np.argsort(np.where(np.arange(p) == i, np.inf, distance_matrix[i]))
        neighbors[i, order[:k_neighbors]] = True
    neighbors = neighbors | neighbors.T

    spanning_tree = minimum_spanning_tree(distance_matrix).toarray() > 0
    spanning_tree = spanning_tree | spanning_tree.T

    in_graph          = (neighbors | spanning_tree)[pair_head, pair_tail]
    if scaling == "local":
        local_scale    = np.sort(np.where(np.eye(p, dtype=bool), np.inf, distance_matrix), axis=1)[:, k_neighbors - 1]
        scaled_squared = distance[in_graph] ** 2 / (local_scale[pair_head[in_graph]] * local_scale[pair_tail[in_graph]])
    else:
        scaled_squared = distance[in_graph] ** 2 / np.mean(distance[in_graph] ** 2)
    weight_variance   = [np.var(np.exp(-phi_value * scaled_squared)) for phi_value in phi_grid]
    phi               = phi_grid[int(np.argmax(weight_variance))]
    weights           = np.zeros_like(distance)
    weights[in_graph] = np.exp(-phi * scaled_squared)

    print(f"\n  fusion graph  : k = {k_neighbors}, phi = {phi:.4f}")
    print(f"  weighted pairs: {int(in_graph.sum())} of {len(distance)}")
    print(f"  weight range  : {weights[in_graph].min():.4f} to {weights[in_graph].max():.4f}")

    return weights

