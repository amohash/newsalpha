import os
import json
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai
from gdeltdoc import GdeltDoc, Filters
from transformers import pipeline

load_dotenv()
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

companies = ["Apple", "Tesla", "Nvidia"]

# ---------- Step 1: cheap keyword pre-filter ----------
exclude_keywords = [
    "fruit", "crop", "orchard", "harvest", "cider", "juice",
    "tokenized", "crypto", "blockchain", "web3", "onchain", "defi",
    "% off", "deal", "deals", "discount", "coupon", "promo code",
    "w/ code", "sale", "price cut", "prime day", "clearance",
    "bundle", "giveaway", "sweepstakes",
    "best deals", "top picks", "buying guide",
]


def basic_filter(headline, company):
    mentions_company = company in headline  # exact-case match, avoids "apple" the fruit
    has_excluded_word = any(keyword in headline.lower() for keyword in exclude_keywords)
    return mentions_company and not has_excluded_word


# ---------- Step 2: fetch from GDELT, with retry/backoff for rate limits ----------
def fetch_with_retry(gd, filters, max_retries=4, delay=30):
    for attempt in range(max_retries):
        try:
            return gd.article_search(filters)
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed: {type(e).__name__}")
            if attempt < max_retries - 1:
                print(f"  Waiting {delay}s before retrying...")
                time.sleep(delay)
            else:
                print(f"  Giving up on this request after {max_retries} attempts")
                return None
    return None


# ---------- Step 3: AI relevance filter (batched, to avoid huge single prompts) ----------
def ai_filter_batch(articles, batch_size=50):
    all_relevant = []
    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]
        numbered_list = "\n".join(
            f'{i}: [{a["company"]}] "{a["headline"]}"'
            for i, a in enumerate(batch)
        )

        prompt = f"""Below is a numbered list of news headlines, each tagged with the company they mention.

For each one, decide if it reflects real financial/business news that could move that company's stock
price (earnings, product launches, leadership, legal issues, market-moving events) — as opposed to
product deals/discounts, reviews, or unrelated mentions.

Respond with ONLY a JSON array of the index numbers that are RELEVANT. Example format: [0, 3, 7, 12]
Do not include any other text.

Headlines:
{numbered_list}"""

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        relevant_indices = json.loads(raw_text)
        all_relevant.extend(batch[i] for i in relevant_indices)

        print(f"  Filter batch {start}-{start + len(batch)}: kept {len(relevant_indices)}")

    return all_relevant


# ---------- Step 4a: FinBERT sentiment (tone-based) ----------
finbert_model = pipeline("sentiment-analysis", model="ProsusAI/finbert")


def score_finbert(headline):
    result = finbert_model(headline)[0]
    label = result["label"]
    confidence = result["score"]
    if label == "positive":
        return confidence
    elif label == "negative":
        return -confidence
    else:
        return 0.0


# ---------- Step 4b: AI sentiment, company-aware (batched) ----------
def ai_sentiment_batch(articles, batch_size=50):
    all_scores = {}
    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]
        numbered_list = "\n".join(
            f'{i}: [{a["company"]}] "{a["headline"]}"'
            for i, a in enumerate(batch)
        )

        prompt = f"""Below is a numbered list of financial news headlines, each tagged with a company.

For each headline, rate how positive or negative it is SPECIFICALLY FOR THAT COMPANY'S stock —
not just the general tone of the sentence. For example, if a competitor's product is described as
beating or outperforming the tagged company, that is NEGATIVE for the tagged company, even though
the language describing the competitor's product may sound positive.

Give each one a score from -1.0 (very negative for the company) to 1.0 (very positive for the company),
with 0.0 meaning neutral/no clear stock impact.

Respond with ONLY a JSON object mapping index numbers to scores, like:
{{"0": 0.8, "1": -0.6, "2": 0.0}}
Do not include any other text.

Headlines:
{numbered_list}"""

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        batch_scores = json.loads(raw_text)

        # shift local batch indices (0,1,2...) back to their real position in the full list
        for local_idx, score in batch_scores.items():
            all_scores[start + int(local_idx)] = score

        print(f"  Sentiment batch {start}-{start + len(batch)} done")

    return all_scores


# ---------- Main pipeline ----------

gd = GdeltDoc()

candidate_articles = []
for company in companies:
    filters = Filters(
        keyword=company,
        start_date="2026-07-27",
        end_date="2026-08-25",
        language="english",
        num_records=200
    )

    result = fetch_with_retry(gd, filters)

    if result is None:
        print(f"Skipping {company} — could not fetch data")
        continue

    for _, row in result.iterrows():
        headline = row["title"]
        if basic_filter(headline, company):
            candidate_articles.append({
                "company": company,
                "date": row["seendate"],
                "headline": headline,
                "source": row["domain"]
            })

    print(f"Fetched {company}, waiting before next request...")
    time.sleep(30)

print(f"\nCandidates after keyword filter: {len(candidate_articles)}")

relevant_articles = ai_filter_batch(candidate_articles)
print(f"Final relevant after AI filter: {len(relevant_articles)}")

ai_scores = ai_sentiment_batch(relevant_articles)

for i, article in enumerate(relevant_articles):
    article["finbert_sentiment"] = score_finbert(article["headline"])
    article["ai_sentiment"] = ai_scores.get(i, 0.0)

df = pd.DataFrame(relevant_articles)
df = df.drop_duplicates(subset="headline")
df["date"] = pd.to_datetime(df["date"]).dt.date

pd.set_option("display.max_colwidth", None)
print(df[["company", "date", "headline", "finbert_sentiment", "ai_sentiment"]])

df.to_csv("news_data.csv", index=False)
print("\nSaved to news_data.csv")