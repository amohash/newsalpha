# NewsAlpha

A pipeline that tests whether news sentiment predicts next-day stock returns for Apple, Tesla, and Nvidia — built to rigorously check a common quant-finance hypothesis rather than assume it works.

## What it does

1. **Fetches historical news** for AAPL, TSLA, and NVDA using [GDELT](https://www.gdeltproject.org/)'s DOC 2.0 API.
2. **Filters noise** in two stages: a cheap keyword pre-filter removes obvious junk (deal listings, unrelated homonyms, crypto-adjacent spam), then a batched call to Google's Gemini API performs semantic relevance classification to keep only genuine financial/business news.
3. **Scores sentiment two ways**, for comparison:
   - **FinBERT** (`ProsusAI/finbert`) — a general-purpose financial sentiment model that scores overall tone.
   - **Gemini (company-aware)** — a custom prompt that scores sentiment specifically from the tagged company's perspective, correcting cases where FinBERT misreads tone (e.g., "competitor beats Nvidia" reads as generically positive language despite being negative *for Nvidia*).
4. **Aggregates and merges** daily sentiment scores with next-day stock returns (via `yfinance`), carefully avoiding lookahead bias — only same-day-or-earlier sentiment is used to predict the *next* trading day's return.
5. **Tests the hypothesis** using Pearson correlation and significance testing (`scipy.stats.pearsonr`).

## Findings

Across ~3-4 weeks of data:

| Company | Correlation (Gemini sentiment vs next-day return) | p-value |
|---|---|---|
| Apple | -0.478 | 0.052 |
| Nvidia | 0.365 | 0.221 |
| Tesla | 0.197 | 0.449 |

**No statistically significant relationship was found** at the conventional p < 0.05 threshold. Apple's result is the most interesting — a moderate negative correlation just short of significance — but the sample size (13-17 trading days per company) is too small to draw confident conclusions either way.

This is treated as an honest, informative result rather than a failure: the project demonstrates a rigorous methodology (proper lookahead-bias handling, dual sentiment scoring, statistical testing) applied to a hypothesis that — consistent with a lot of real quant research — doesn't show an obvious, easily-exploitable signal at this sample size. A natural next step is extending the date range to 2-3 months to increase statistical power.

## A concrete finding along the way

Comparing FinBERT against the company-aware Gemini scoring surfaced clear disagreements. Example:

> *"OpenAI's 700W Jalapeño ASIC outpaces 1,400W Nvidia flagship GPU..."*
> FinBERT: **+0.94** (reads generic positive tone: "outpaces," competitive language)
> Gemini (company-aware): **-0.8** (correctly identifies this as bad news *for Nvidia specifically*)

This suggests general-purpose sentiment models can systematically misjudge competitor-comparison headlines, since they score tone rather than entity-specific direction.

## Tech stack

Python · pandas · GDELT (`gdeltdoc`) · yfinance · Google Gemini API (`gemini-3.5-flash-lite`) · Hugging Face `transformers` (FinBERT) · PyTorch · SciPy

## Setup

```bash
git clone https://github.com/amohash/newsalpha
cd newsalpha
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own API keys:
- Get a free NewsAPI key at [newsapi.org](https://newsapi.org)
- Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com)

## Usage

```bash
python fetch_news.py    # fetches, filters, and sentiment-scores news -> news_data.csv
python backtest.py      # merges with stock prices and runs the correlation test
```

## Limitations

- Small sample size (a few weeks of trading days per company) limits statistical power.
- GDELT's free-tier search coverage and rate limits constrain how much historical data can be pulled in one run.
- Wire-service and aggregator republishing means some "independent" headlines are really the same underlying event covered multiple times.
- Sentiment reflects headline text only, not full article content.
