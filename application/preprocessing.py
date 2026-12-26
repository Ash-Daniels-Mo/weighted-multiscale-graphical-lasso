def handle_zeros(df, name, threshold):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Shape before : {df.shape}")

    df_clean = df.replace(0, float('nan'))

    missing_pct = df_clean.isna().mean()

    to_discard = missing_pct[missing_pct > threshold].index.tolist()
    to_keep    = missing_pct[missing_pct <= threshold].index.tolist()

    if to_discard:
        print(f"\n  Stocks DISCARDED (>{int(threshold*100)}% missing):")
        for stock in to_discard:
            print(f"    {stock}: {missing_pct[stock]*100:.1f}% missing")
    else:
        print(f"\n  No stocks discarded — all under {int(threshold*100)}% threshold.")

    df_clean = df_clean[to_keep]

    df_clean = df_clean.ffill().bfill()

    print(f"\n  Stocks filled  (<={int(threshold*100)}% missing):")
    filled = missing_pct[missing_pct > 0][missing_pct <= threshold]
    if filled.empty:
        print(f"    None — no zeros found in kept stocks.")
    else:
        for stock, pct in filled.items():
            print(f"    {stock}: {pct*100:.1f}% filled")

    print(f"\n  Shape after  : {df_clean.shape}")
    print(f"  Zeros remaining : {(df_clean == 0).sum().sum()}")
    print(f"  NaNs remaining  : {df_clean.isna().sum().sum()}")

    return df_clean


def split_periods(df, periods, name):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Full dataset : n={df.shape[0]}, p={df.shape[1]}\n")

    splits = {}
    for label, (start, end) in periods.items():
        subset = df.loc[start:end]
        splits[label] = subset
        print(f"  {label:<12} : n={subset.shape[0]:<4}  p={subset.shape[1]}  "
              f"  n/p={subset.shape[0]/subset.shape[1]:.2f}  "
              f"  [{subset.index.min().date()}  →  {subset.index.max().date()}]")

    return splits


def standardize_datasets(datasets):
    standardized = {}

    for name, df in datasets:
        df_std = (df - df.mean()) / df.std()
        standardized[name] = df_std
        print(f"{name}")
        print(f"  Shape : {df_std.shape}")
        print(f"  Mean  : {df_std.mean().mean():.6f}")
        print(f"  Std   : {df_std.std().mean():.6f}")
        print()

    return standardized
