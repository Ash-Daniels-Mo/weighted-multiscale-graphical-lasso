import numpy as np


def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


def generate_block_model(n, p, n_blocks, within_probability, correlation, seed):

    rng        = np.random.default_rng(seed)
    block_size = p // n_blocks
    labels     = np.repeat(np.arange(n_blocks), block_size)
    scale      = 1.0 + (block_size - 2) * correlation - (block_size - 1) * correlation ** 2
    precision  = np.eye(p) * (1.0 + (block_size - 2) * correlation) / scale

    for block in range(n_blocks):
        members = np.flatnonzero(labels == block)
        for a in range(block_size):
            for b in range(a + 1, block_size):
                if rng.random() < within_probability:
                    precision[members[a], members[b]] = -correlation / scale
                    precision[members[b], members[a]] = -correlation / scale

    smallest = np.linalg.eigvalsh(precision).min()
    if smallest < 0.1:
        precision = precision + (0.1 - smallest) * np.eye(p)

    covariance = np.linalg.inv(precision)
    X          = rng.multivariate_normal(np.zeros(p), covariance, size=n)
    adjacency  = (np.abs(precision) > 0).astype(int)
    np.fill_diagonal(adjacency, 0)

    return standardize(X), adjacency, labels


def generate_graph(n, p, block_settings, seed):

    X, adjacency, _ = generate_block_model(n, p, seed=seed, **block_settings)
    return X, adjacency
