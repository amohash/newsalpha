import pandas as pd
import yfinance as yf

# Load your sentiment data
news_df = pd.read_csv("news_data.csv")
news_df["date"] = pd.to_datetime(news_df["date"])

# Average sentiment per company per day
daily_sentiment = news_df.groupby(["company", "date"]).agg(
    finbert_sentiment=("finbert_sentiment", "mean"),
    ai_sentiment=("ai_sentiment", "mean"),
    headline_count=("headline", "count")
).reset_index()

print(daily_sentiment.head(20))

ticker_map = {"Apple": "AAPL", "Tesla": "TSLA", "Nvidia": "NVDA"}

price_data = {}
for company, ticker in ticker_map.items():
    prices = yf.download(ticker, start="2026-07-27", end="2026-08-26")
    prices = prices[["Close"]].reset_index()
    prices.columns = ["date", "close_price"]
    prices["company"] = company
    price_data[company] = prices

all_prices = pd.concat(price_data.values(), ignore_index=True)
print(all_prices.head(10))

# Merge sentiment with same-day closing price
merged = pd.merge(daily_sentiment, all_prices, on=["company", "date"], how="inner")

# Sort so "next day" makes sense within each company
merged = merged.sort_values(["company", "date"])

# For each company, compute next-day return
merged["next_close"] = merged.groupby("company")["close_price"].shift(-1)
merged["next_day_return"] = (merged["next_close"] - merged["close_price"]) / merged["close_price"]

print(merged[["company", "date", "ai_sentiment", "headline_count", "close_price", "next_day_return"]].head(15))

from scipy.stats import pearsonr

# Drop rows with no next-day return (the very last day per company has nothing to shift into)
clean = merged.dropna(subset=["next_day_return"])

for company in clean["company"].unique():
    subset = clean[clean["company"] == company]

    corr_ai, pval_ai = pearsonr(subset["ai_sentiment"], subset["next_day_return"])
    corr_finbert, pval_finbert = pearsonr(subset["finbert_sentiment"], subset["next_day_return"])

    print(f"\n{company} (n={len(subset)} days):")
    print(f"  AI sentiment vs next-day return:      corr={corr_ai:.3f}, p={pval_ai:.3f}")
    print(f"  FinBERT sentiment vs next-day return:  corr={corr_finbert:.3f}, p={pval_finbert:.3f}")