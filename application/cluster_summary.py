import numpy as np
import pandas as pd

from path_algorithm.edge_set import extract_adjacency


def within_cluster_correlation(df, clusters):

    correlation = np.corrcoef(df.values.T)
    sizes       = np.bincount(clusters)
    rows        = []

    for k in np.flatnonzero(sizes > 1):
        members = np.flatnonzero(clusters == k)
        block   = correlation[np.ix_(members, members)]
        rows.append({
            "cluster"            : int(k),
            "size"               : int(sizes[k]),
            "within_correlation" : float(block[np.triu_indices(len(members), k=1)].mean()),
        })

    return pd.DataFrame(rows, columns=["cluster", "size", "within_correlation"])


def between_cluster_correlation(df, clusters):

    correlation = np.corrcoef(df.values.T)
    upper       = np.triu_indices(len(clusters), k=1)
    different   = clusters[upper[0]] != clusters[upper[1]]

    if not different.any():
        return np.nan
    return float(correlation[upper][different].mean())


def level_counts(level, p, symmetry, threshold):

    clusters = level["clusters"]
    sizes    = np.bincount(clusters)
    adj      = extract_adjacency(level["u"], p, symmetry=symmetry, threshold=threshold)

    return {
        "clusters"             : int(len(sizes)),
        "edges"                : int(np.triu(adj, k=1).sum()),
        "multi_stock_clusters" : int((sizes > 1).sum()),
        "singletons"           : int((sizes == 1).sum()),
        "largest_cluster"      : int(sizes.max()),
    }


def level_summary(path_results_dict, dataset_labels, symmetry, threshold):

    summaries = {}

    for name, path_result in path_results_dict.items():
        levels = path_result["path_results"]
        p      = len(levels[0]["clusters"])
        rows   = []

        for level_idx, level in enumerate(levels):
            rows.append({"level": level_idx, "lambda2": level["lambda2"],
                         **level_counts(level, p, symmetry, threshold)})

        summary         = pd.DataFrame(rows)
        summaries[name] = summary

        print(f"\n{'='*86}")
        print(f"  {dataset_labels.get(name, name)}")
        print(f"{'='*86}")
        print(f"  {'level':>5}  {'lambda2':>14}  {'clusters':>9}  {'edges':>7}  "
              f"{'multi-stock':>12}  {'singletons':>11}  {'largest':>8}")
        print(f"  {'-'*82}")
        for row in summary.itertuples():
            print(f"  {row.level:>5}  {row.lambda2:>14.4f}  {row.clusters:>9}  {row.edges:>7}  "
                  f"{row.multi_stock_clusters:>12}  {row.singletons:>11}  {row.largest_cluster:>8}")
        print(f"  {'-'*82}")

    return summaries


def print_level_clusters(path_results_dict, datasets_std, dataset_labels, selected_levels, stock_to_sector, symmetry, threshold):

    for name, df in datasets_std:
        levels = path_results_dict[name]["path_results"]
        stocks = list(df.columns)
        p      = len(stocks)

        for level_idx in selected_levels[name]:
            level    = levels[level_idx]
            clusters = level["clusters"]
            sizes    = np.bincount(clusters)
            counts   = level_counts(level, p, symmetry, threshold)
            table    = within_cluster_correlation(df, clusters)

            print(f"\n{'='*86}")
            print(f"  {dataset_labels.get(name, name)}  |  level {level_idx}  |  lambda2 = {level['lambda2']:.4f}")
            print(f"{'='*86}")
            print(f"  clusters             : {counts['clusters']}")
            print(f"  edges                : {counts['edges']}")
            print(f"  multi-stock clusters : {counts['multi_stock_clusters']} "
                  f"({int(sizes[sizes > 1].sum())} stocks)")
            print(f"  singletons           : {counts['singletons']}")
            print(f"  largest cluster      : {counts['largest_cluster']}")

            ordered = sorted(table.itertuples(), key=lambda row: (-row.size, np.flatnonzero(clusters == row.cluster)[0]))

            print(f"\n  multi-stock clusters")
            print(f"  {'-'*82}")
            for position, row in enumerate(ordered, start=1):
                members      = np.flatnonzero(clusters == row.cluster)
                sector_count = pd.Series([stock_to_sector[stocks[i]] for i in members]).value_counts()
                print(f"\n  cluster {position}  |  size {row.size}  |  within-cluster correlation {row.within_correlation:.2f}")
                print(f"  sectors : " + ", ".join(f"{sector} {count}" for sector, count in sector_count.items()))
                for i in members:
                    print(f"      {stocks[i]:<8} {stock_to_sector[stocks[i]]}")

            singles   = [i for i in range(p) if sizes[clusters[i]] == 1]
            by_sector = {}
            for i in singles:
                by_sector.setdefault(stock_to_sector[stocks[i]], []).append(stocks[i])

            print(f"\n  singletons ({len(singles)})")
            print(f"  {'-'*82}")
            for sector in sorted(by_sector, key=lambda s: (-len(by_sector[s]), s)):
                print(f"  {sector:<24} {len(by_sector[sector]):>3}  " + ", ".join(by_sector[sector]))
