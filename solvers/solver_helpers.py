import numpy as np
from numba import njit
from itertools import combinations


def build_nodes_cache(p):
    return {i: np.concatenate([np.arange(i), np.arange(i + 1, p)]) for i in range(p)}


def tau_index(i, j, nodes_cache):
    nodes_i = nodes_cache[i]
    mapped  = nodes_i.copy()
    mapped[mapped == j] = i
    return np.where(mapped < j, mapped, mapped - 1)


def apply_tau(beta_j, i, j, p, nodes_cache):
    return beta_j[tau_index(i, j, nodes_cache)]


def soft_threshold(a, kappa):
    return np.sign(a) * np.maximum(np.abs(a) - kappa, 0.0)


def block_soft_threshold_columns(w, kappa):
    norm_w    = np.linalg.norm(w, axis=0)
    kappa_all = np.broadcast_to(kappa, norm_w.shape)
    shrink    = np.zeros_like(norm_w)
    above     = norm_w > kappa_all
    shrink[above] = 1.0 - kappa_all[above] / norm_w[above]
    return w * shrink


@njit(cache=True)
def pair_differences(beta, pair_head, pair_tail, tau_map):
    pm1 = beta.shape[0]
    q   = pair_head.shape[0]
    out = np.empty((pm1, q))
    for k in range(q):
        h = pair_head[k]
        t = pair_tail[k]
        for r in range(pm1):
            out[r, k] = beta[r, h] - beta[tau_map[k, r], t]
    return out


@njit(cache=True)
def apply_D_T(w, pair_head, pair_tail, tau_map, p):
    pm1 = w.shape[0]
    q   = w.shape[1]
    out = np.zeros((pm1, p))
    for k in range(q):
        h = pair_head[k]
        t = pair_tail[k]
        for r in range(pm1):
            out[r, h]             += w[r, k]
            out[tau_map[k, r], t] -= w[r, k]
    return out


def build_solver_cache(X):
    n, p        = X.shape
    pm1         = p - 1
    nodes_cache = build_nodes_cache(p)
    pairs       = list(combinations(range(p), 2))

    pair_head = np.array([i for i, j in pairs], dtype=np.int64)
    pair_tail = np.array([j for i, j in pairs], dtype=np.int64)
    tau_map   = np.empty((len(pairs), pm1), dtype=np.int64)
    for k_idx, (i, j) in enumerate(pairs):
        tau_map[k_idx] = tau_index(i, j, nodes_cache)

    G       = np.zeros((pm1, p))
    M_stack = np.zeros((p, pm1, pm1))
    for i in range(p):
        X_no_i     = X[:, nodes_cache[i]]
        M_stack[i] = X_no_i.T @ X_no_i
        G[:, i]    = X_no_i.T @ X[:, i]

    return {
        "n"           : n,
        "p"           : p,
        "q"           : len(pairs),
        "pair_head"   : pair_head,
        "pair_tail"   : pair_tail,
        "tau_map"     : tau_map,
        "M_stack"     : M_stack,
        "G"           : G,
        "column_norm" : np.einsum("ij,ij->j", X, X),
        "linearization" : float(p + 2),
    }


def restrict_solver_cache(cache, fusion_weights):

    keep                      = np.flatnonzero(fusion_weights > 0.0)
    restricted                = dict(cache)
    restricted["pair_head"]   = np.ascontiguousarray(cache["pair_head"][keep])
    restricted["pair_tail"]   = np.ascontiguousarray(cache["pair_tail"][keep])
    restricted["tau_map"]     = np.ascontiguousarray(cache["tau_map"][keep])
    restricted["q"]           = len(keep)

    p        = cache["p"]
    vector   = np.random.default_rng(0).standard_normal((p - 1, p))
    vector   = vector / np.linalg.norm(vector)
    largest  = 0.0
    for _ in range(1000):
        image   = apply_D_T(np.ascontiguousarray(pair_differences(vector, restricted["pair_head"], restricted["pair_tail"], restricted["tau_map"])),
                            restricted["pair_head"], restricted["pair_tail"], restricted["tau_map"], p)
        updated = np.linalg.norm(image)
        vector  = image / updated
        if abs(updated - largest) <= 1e-12 * updated:
            break
        largest = updated

    restricted["linearization"] = float(np.ceil(updated + 1.0))

    return restricted, fusion_weights[keep]
