import os
import time

import numpy as np
import pandas as pd
import yfinance as yf


BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")

SP500_START = "2015-01-01"
SP500_END   = "2026-01-01"


sp500_stocks = {
    "Information Technology": [
        ("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "NVIDIA"), ("ORCL", "Oracle"),
        ("CSCO", "Cisco Systems"), ("INTC", "Intel"), ("IBM", "IBM"), ("QCOM", "Qualcomm"),
        ("TXN", "Texas Instruments"), ("ADBE", "Adobe"),
    ],
    "Health Care": [
        ("JNJ", "Johnson & Johnson"), ("UNH", "UnitedHealth Group"), ("PFE", "Pfizer"), ("MRK", "Merck"),
        ("ABBV", "AbbVie"), ("LLY", "Eli Lilly"), ("ABT", "Abbott Laboratories"), ("AMGN", "Amgen"),
        ("GILD", "Gilead Sciences"), ("TMO", "Thermo Fisher Scientific"),
    ],
    "Financials": [
        ("JPM", "JPMorgan Chase"), ("BAC", "Bank of America"), ("WFC", "Wells Fargo"), ("C", "Citigroup"),
        ("GS", "Goldman Sachs"), ("MS", "Morgan Stanley"), ("AXP", "American Express"), ("USB", "U.S. Bancorp"),
        ("BLK", "BlackRock"), ("SCHW", "Charles Schwab"),
    ],
    "Consumer Discretionary": [
        ("AMZN", "Amazon"), ("HD", "Home Depot"), ("MCD", "McDonald's"), ("NKE", "Nike"),
        ("LOW", "Lowe's"), ("SBUX", "Starbucks"), ("TJX", "TJX Companies"), ("BKNG", "Booking Holdings"),
        ("ORLY", "O'Reilly Automotive"), ("ROST", "Ross Stores"),
    ],
    "Consumer Staples": [
        ("PG", "Procter & Gamble"), ("KO", "Coca-Cola"), ("PEP", "PepsiCo"), ("WMT", "Walmart"),
        ("COST", "Costco"), ("PM", "Philip Morris International"), ("MO", "Altria"), ("CL", "Colgate-Palmolive"),
        ("MDLZ", "Mondelez International"), ("KMB", "Kimberly-Clark"),
    ],
    "Energy": [
        ("XOM", "Exxon Mobil"), ("CVX", "Chevron"), ("COP", "ConocoPhillips"), ("SLB", "Schlumberger"),
        ("EOG", "EOG Resources"), ("OXY", "Occidental Petroleum"), ("PSX", "Phillips 66"), ("MPC", "Marathon Petroleum"),
        ("VLO", "Valero Energy"), ("HAL", "Halliburton"),
    ],
    "Industrials": [
        ("HON", "Honeywell"), ("UNP", "Union Pacific"), ("CAT", "Caterpillar"), ("LMT", "Lockheed Martin"),
        ("BA", "Boeing"), ("UPS", "United Parcel Service"), ("DE", "Deere & Company"), ("GD", "General Dynamics"),
        ("NOC", "Northrop Grumman"), ("ITW", "Illinois Tool Works"),
    ],
    "Utilities": [
        ("NEE", "NextEra Energy"), ("DUK", "Duke Energy"), ("SO", "Southern Company"), ("D", "Dominion Energy"),
        ("AEP", "American Electric Power"), ("SRE", "Sempra"), ("XEL", "Xcel Energy"), ("ED", "Consolidated Edison"),
        ("PEG", "Public Service Enterprise Group"), ("EIX", "Edison International"),
    ],
    "Materials": [
        ("SHW", "Sherwin-Williams"), ("APD", "Air Products and Chemicals"), ("ECL", "Ecolab"), ("NUE", "Nucor"),
        ("FCX", "Freeport-McMoRan"), ("NEM", "Newmont"), ("VMC", "Vulcan Materials"), ("PPG", "PPG Industries"),
        ("BALL", "Ball Corporation"), ("AVY", "Avery Dennison"),
    ],
    "Communication Services": [
        ("GOOGL", "Alphabet Class A"), ("META", "Meta Platforms"), ("NFLX", "Netflix"), ("CMCSA", "Comcast"),
        ("DIS", "Walt Disney"), ("VZ", "Verizon"), ("T", "AT&T"), ("TTWO", "Take-Two Interactive"),
        ("OMC", "Omnicom Group"), ("NWSA", "News Corp Class A"),
    ],
}

def download_close(ticker, max_tries=3):
    for attempt in range(1, max_tries + 1):
        try:
            data = yf.download(ticker, start=SP500_START, end=SP500_END,
                               auto_adjust=True, progress=False, threads=False)
            if data is not None and not data.empty:
                close = data["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close.name = ticker
                return close
            print(f"    {ticker}: empty download (attempt {attempt}/{max_tries})")
        except Exception as e:
            print(f"    {ticker}: download failed (attempt {attempt}/{max_tries}): {e}")
        time.sleep(2)
    return None


def build_sp500_dataset():
    print(f"\n{'='*70}")
    print(f"  S&P 500 daily log returns  ({SP500_START} to {SP500_END}, end exclusive)")
    print(f"{'='*70}")

    rows    = [(t, c, sec) for sec, lst in sp500_stocks.items() for t, c in lst]
    tickers = [t for t, _, _ in rows]

    closes = {}
    failed = []
    for k, t in enumerate(tickers, start=1):
        close = download_close(t)
        if close is None:
            failed.append(t)
            print(f"  [{k:>3}/{len(tickers)}]  {t:<6}  NO DATA")
            continue
        closes[t] = close
        print(f"  [{k:>3}/{len(tickers)}]  {t:<6}  {len(close):>5} prices")

    close_df = pd.DataFrame(closes).reindex(columns=tickers)
    close_df.index = pd.to_datetime(close_df.index)
    close_df.index.name = "Date"
    close_df = close_df.sort_index()

    returns = np.log(close_df).diff().iloc[1:]

    print(f"\n  Trading days : {close_df.shape[0]}")
    print(f"  Returns      : {returns.shape}")

    print(f"\n  {'ticker':<7}  {'sector':<24}  {'first date':>11}  {'last date':>11}  {'missing':>8}  {'zero ret':>9}")
    print(f"  {'-'*80}")
    late_start = []
    zero_counts = {}
    first_trading_day = pd.Timestamp("2015-01-02")
    for t, c, sec in rows:
        prices = close_df[t].dropna()
        if prices.empty:
            print(f"  {t:<7}  {sec:<24}  {'-':>11}  {'-':>11}  {returns.shape[0]:>8}  {'-':>9}")
            continue
        first = prices.index.min()
        last  = prices.index.max()
        n_mis = int(returns[t].isna().sum())
        n_zer = int((returns[t] == 0).sum())
        zero_counts[t] = n_zer
        if first > first_trading_day:
            late_start.append((t, first.date()))
        print(f"  {t:<7}  {sec:<24}  {str(first.date()):>11}  {str(last.date()):>11}  {n_mis:>8}  {n_zer:>9}")

    os.makedirs(DATA_DIR, exist_ok=True)
    returns.to_csv(os.path.join(DATA_DIR, "sp500_daily_returns.csv"))
    pd.DataFrame(rows, columns=["ticker", "company", "sector"]).to_csv(
        os.path.join(DATA_DIR, "sp500_groups.csv"), index=False)

    return {
        "returns"    : returns,
        "failed"     : failed,
        "late_start" : late_start,
        "zero_counts": zero_counts,
    }



if __name__ == "__main__":

    sp500 = build_sp500_dataset()

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  S&P 500 returns       : {sp500['returns'].shape}   (expected (2765, 100))")
    print(f"  Tickers with no data  : {sp500['failed'] if sp500['failed'] else 'none'}")
    print(f"  Tickers starting late : {[f'{t} ({d})' for t, d in sp500['late_start']] if sp500['late_start'] else 'none'}")
    print(f"  Total missing returns : {int(sp500['returns'].isna().sum().sum())}")
    print(f"  Total zero returns    : {sum(sp500['zero_counts'].values())}")
