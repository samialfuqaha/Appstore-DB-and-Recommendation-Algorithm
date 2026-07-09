# ml_pipeline/pipeline.py
# Full hybrid recommendation pipeline:
#   1. Load app data from the database
#   2. Preprocess text and numerical features
#   3. Content-based filtering (TF-IDF + cosine similarity)
#   4. Quality scoring (rating, downloads, recency, sentiment) 
#   4. security scoring
#   5. Collaborative filtering (SVD on user-item interactions)
#   6. Hybrid scoring (weighted combination)
#   7. Write results back to ml_features table
#   8. Expose a recommend() function for the API
#
# Run:  python ml_pipeline/pipeline.py

from __future__ import annotations

import os
import sys
import json
import logging
import math
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from textblob import TextBlob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.database import get_session
from models.models import App, AppMetadata, Review, UserInteraction, MLFeatures

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

#  Weights for the final hybrid score 
W_CONTENT   = 0.30   # TF-IDF content similarity
W_QUALITY   = 0.35   # quality score (rating + downloads + recency + sentiment)
W_COLLAB    = 0.20   # collaborative filtering score
W_SECURITY  = 0.15   # security score
#  Quality sub-weights 
W_RATING    = 0.40
W_DOWNLOADS = 0.30
W_RECENCY   = 0.20
W_SENTIMENT = 0.10


#  STEP 1 — Load data from DB

def load_apps() -> pd.DataFrame:
    """Load all apps + metadata into a DataFrame."""
    log.info(" Loading apps from database...")
    with get_session() as session:
        rows = (
            session.query(App, AppMetadata)
            .join(AppMetadata, App.id == AppMetadata.app_id, isouter=True)
            .all()
        )
        records = []
        for app, meta in rows:
            records.append({
                "app_id":         app.id,
                "name":           app.name,
                "store":          app.store.value,
                "category_id":    app.category_id,
                "is_free":        app.is_free,
                "description":    (meta.description or "") if meta else "",
                "short_desc":     (meta.short_description or "") if meta else "",
                "avg_rating":     float(meta.avg_rating or 0) if meta else 0.0,
                "rating_count":   int(meta.rating_count or 0) if meta else 0,
                "download_count": int(meta.download_count or 0) if meta else 0,
                "last_updated":   meta.last_updated if meta else None,
                "scraped_at":     meta.scraped_at if meta else None,
            })

    df = pd.DataFrame(records)
    log.info(f"   Loaded {len(df)} apps")
    return df


def load_reviews() -> pd.DataFrame:
    """Load all reviews for sentiment scoring."""
    log.info("💬 Loading reviews from database...")
    with get_session() as session:
        rows = session.query(Review.app_id, Review.rating, Review.review_text).all()
        df = pd.DataFrame(rows, columns=["app_id", "rating", "review_text"])
    log.info(f"   Loaded {len(df)} reviews")
    return df


def load_interactions() -> pd.DataFrame:
    """Load user interactions for collaborative filtering."""
    log.info("👥 Loading user interactions from database...")
    with get_session() as session:
        rows = session.query(
            UserInteraction.user_id,
            UserInteraction.app_id,
            UserInteraction.action,
        ).all()
        df = pd.DataFrame(rows, columns=["user_id", "app_id", "action"])

    # Map actions to implicit scores
    score_map = {
        "view": 0.1, "search_click": 0.2,
        "wishlist": 0.5, "rate": 0.7, "download": 1.0,
    }
    df["score"] = df["action"].map(score_map).fillna(0.1)
    # Aggregate: one score per (user, app)
    df = df.groupby(["user_id", "app_id"])["score"].sum().reset_index()
    log.info(f"   Loaded {len(df)} user-app interactions")
    return df


#  STEP 2 — Preprocess

def preprocess_text(df: pd.DataFrame) -> pd.DataFrame:
    """Combine name + description into a single clean text field."""
    log.info(" Preprocessing text...")
    df["text"] = (df["name"] + " " + df["description"] + " " + df["short_desc"])
    df["text"] = (
        df["text"]
        .str.lower()
        .str.replace(r"<[^>]+>", " ", regex=True)   # strip HTML
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return df


#  STEP 3 — Content-based filtering (TF-IDF)

def compute_tfidf(df: pd.DataFrame) -> tuple[np.ndarray, TfidfVectorizer]:
    """Fit TF-IDF on app text. Returns (matrix, vectorizer)."""
    log.info(" Computing TF-IDF vectors...")
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df["text"].fillna(""))
    log.info(f"   TF-IDF matrix: {matrix.shape}")
    return matrix, vectorizer


def content_score_for_app(app_idx: int, tfidf_matrix: np.ndarray) -> np.ndarray:
    """Return cosine similarity of one app against all others (0-1 per app)."""
    app_vec = tfidf_matrix[app_idx]
    scores  = cosine_similarity(app_vec, tfidf_matrix).flatten()
    scores[app_idx] = 0   # exclude self
    return scores


#  STEP 4 — Quality score

def compute_sentiment(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Average TextBlob sentiment per app (-1 to 1)."""
    log.info(" Computing sentiment scores...")

    def sentiment(text: str) -> float:
        if not text or len(text.strip()) < 5:
            return 0.0
        return TextBlob(str(text)).sentiment.polarity

    reviews_df["sentiment"] = reviews_df["review_text"].apply(sentiment)
    result = reviews_df.groupby("app_id")["sentiment"].mean().reset_index()
    result.columns = ["app_id", "sentiment_avg"]
    log.info("   Sentiment computed")
    return result


def compute_recency_score(last_updated) -> float:
    """Score 0-1 based on how recently the app was updated (1 = updated today)."""
    if last_updated is None:
        return 0.3  # neutral default
    now = datetime.now(tz=timezone.utc)
    if last_updated.tzinfo is None:
        last_updated = last_updated.replace(tzinfo=timezone.utc)
    days_old = (now - last_updated).days
    # Decay: score = e^(-days/365) — apps updated within a year score well
    return math.exp(-days_old / 365)


def compute_quality_scores(df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized quality score for every app."""
    log.info(" Computing quality scores...")

    df = df.merge(sentiment_df, on="app_id", how="left")
    df["sentiment_avg"] = df["sentiment_avg"].fillna(0.0)

    scaler = MinMaxScaler()

    # Normalize rating (0-5 → 0-1)
    df["rating_norm"] = df["avg_rating"] / 5.0

    # Normalize download count (log scale then min-max)
    df["download_log"] = np.log1p(df["download_count"])
    df["download_norm"] = scaler.fit_transform(df[["download_log"]]).flatten()

    # Recency score
    df["recency_score"] = df["last_updated"].apply(compute_recency_score)

    # Sentiment: map -1..1 → 0..1
    df["sentiment_norm"] = (df["sentiment_avg"] + 1) / 2

    # Weighted quality score
    df["quality_score"] = (
        W_RATING    * df["rating_norm"]   +
        W_DOWNLOADS * df["download_norm"] +
        W_RECENCY   * df["recency_score"] +
        W_SENTIMENT * df["sentiment_norm"]
    )

    log.info("   Quality scores computed")
    return df

def compute_security_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a security score per app based on permissions,
    ads, in-app purchases, and content rating."""
    log.info(" Computing security scores...")

    with get_session() as session:
        rows = session.query(
            AppMetadata.app_id,
            AppMetadata.permissions,
            AppMetadata.ads_supported,
            AppMetadata.in_app_purchases,
            AppMetadata.content_rating,
        ).all()

    meta_df = pd.DataFrame(rows, columns=[
        "app_id", "permissions", "ads_supported",
        "in_app_purchases", "content_rating"
    ])

    # --- Sub-score 1: Permission risk ---
    # Fewer and less invasive permissions = safer app
    DANGEROUS_PERMISSIONS = [
        "android.permission.CAMERA",
        "android.permission.RECORD_AUDIO",
        "android.permission.ACCESS_FINE_LOCATION",
        "android.permission.READ_CONTACTS",
        "android.permission.READ_CALL_LOG",
        "android.permission.PROCESS_OUTGOING_CALLS",
        "android.permission.READ_SMS",
        "android.permission.SEND_SMS",
        "android.permission.BODY_SENSORS",
    ]

    def permission_score(perms):
        if not perms:
            return 1.0   # no permissions = perfectly safe
        dangerous = sum(
            1 for p in perms if any(d in str(p) for d in DANGEROUS_PERMISSIONS)
        )
        total = len(perms)
        # More dangerous permissions = lower score
        danger_ratio = dangerous / max(total, 1)
        return round(1.0 - (danger_ratio * 0.7), 4)   # never below 0.3

    meta_df["permission_score"] = meta_df["permissions"].apply(permission_score)

    # --- Sub-score 2: No ads bonus ---
    # Apps with no ads are considered safer / more trustworthy
    meta_df["ads_score"] = meta_df["ads_supported"].apply(
        lambda x: 0.6 if x else 1.0
    )

    # --- Sub-score 3: No in-app purchases bonus ---
    meta_df["iap_score"] = meta_df["in_app_purchases"].apply(
        lambda x: 0.7 if x else 1.0
    )

    # --- Sub-score 4: Content rating score ---
    # Apps rated for everyone score higher than mature-rated apps
    RATING_SCORES = {
        "Everyone":    1.0,
        "Everyone 10+": 0.85,
        "Teen":        0.70,
        "Mature 17+":  0.50,
        "Adults only": 0.30,
    }
    meta_df["content_score_sec"] = meta_df["content_rating"].apply(
        lambda r: RATING_SCORES.get(str(r), 0.75)
    )

    # --- Weighted security score ---
    meta_df["security_score"] = (
        0.50 * meta_df["permission_score"]  +
        0.20 * meta_df["ads_score"]         +
        0.20 * meta_df["iap_score"]         +
        0.10 * meta_df["content_score_sec"]
    )

    df = df.merge(meta_df[["app_id", "security_score"]], on="app_id", how="left")
    df["security_score"] = df["security_score"].fillna(0.75)  # neutral default

    log.info("   Security scores computed")
    return df

#  STEP 5 — Collaborative filtering (SVD)

def compute_collaborative_scores(
    df: pd.DataFrame,
    interactions_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a user-item matrix, apply TruncatedSVD,
    and derive a popularity/collaborative score per app.
    Falls back to zeros if not enough interaction data.
    """
    log.info(" Computing collaborative filtering scores...")

    if interactions_df.empty or len(interactions_df["user_id"].unique()) < 2:
        log.warning("    Not enough interaction data — using zero collab scores")
        df["collab_score"] = 0.0
        return df

    # Build user-item pivot matrix
    pivot = interactions_df.pivot_table(
        index="user_id", columns="app_id", values="score", fill_value=0
    )

    n_components = min(50, pivot.shape[0] - 1, pivot.shape[1] - 1)
    if n_components < 1:
        df["collab_score"] = 0.0
        return df

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(pivot)           # (users × k)
    item_factors = svd.components_.T                  # (apps × k)

    # App "popularity" = L2 norm of its latent factor vector
    app_ids_in_matrix = list(pivot.columns)
    collab_raw = np.linalg.norm(item_factors, axis=1)

    collab_df = pd.DataFrame({
        "app_id":      app_ids_in_matrix,
        "collab_raw":  collab_raw,
    })

    # Normalise 0-1
    min_v, max_v = collab_df["collab_raw"].min(), collab_df["collab_raw"].max()
    if max_v > min_v:
        collab_df["collab_score"] = (collab_df["collab_raw"] - min_v) / (max_v - min_v)
    else:
        collab_df["collab_score"] = 0.0

    df = df.merge(collab_df[["app_id", "collab_score"]], on="app_id", how="left")
    df["collab_score"] = df["collab_score"].fillna(0.0)

    log.info("   Collaborative scores computed")
    return df


#  STEP 6 — Hybrid scoring + ranking

def compute_hybrid_scores(df: pd.DataFrame, tfidf_matrix) -> pd.DataFrame:
    """
    For each app, content score = average similarity to all other apps
    (proxy for how well it fits the overall catalogue).
    Then combine with quality + collab scores.
    """
    log.info(" Computing hybrid scores...")

    # Content score = mean cosine similarity to all other apps (catalogue fit)
    sim_matrix   = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(sim_matrix, 0)
    content_scores = sim_matrix.mean(axis=1)          # shape (n_apps,)

    # Normalise content scores 0-1
    c_min, c_max = content_scores.min(), content_scores.max()
    if c_max > c_min:
        content_scores = (content_scores - c_min) / (c_max - c_min)

    df["content_score"] = content_scores

    # Final hybrid score
    df["final_score"] = (
    0.30 * df["content_score"]  +
    0.35 * df["quality_score"]  +
    0.20 * df["collab_score"]   +
    0.15 * df["security_score"]
)


    # Rank (1 = best)
    df["final_rank"] = df["final_score"].rank(ascending=False, method="min").astype(int)

    log.info("   Hybrid scores and ranks computed")
    return df


#  STEP 7 — Save results to ml_features table

def save_ml_features(df: pd.DataFrame, vectorizer: TfidfVectorizer, tfidf_matrix) -> None:
    """Write computed scores and TF-IDF vectors back to the database."""
    log.info(" Saving ML features to database...")

    feature_names = vectorizer.get_feature_names_out()
    saved = 0

    with get_session() as session:
        for i, row in df.iterrows():
            # Build sparse tfidf dict for this app (top 50 terms only)
            app_vec   = tfidf_matrix[i].toarray().flatten()
            top_idx   = app_vec.argsort()[-50:][::-1]
            tfidf_dict = {
                feature_names[j]: round(float(app_vec[j]), 6)
                for j in top_idx if app_vec[j] > 0
            }

            ml = session.query(MLFeatures).filter_by(app_id=row["app_id"]).first()
            if not ml:
                ml = MLFeatures(app_id=row["app_id"])
                session.add(ml)

            ml.tfidf_vector     = tfidf_dict
            ml.embedding        = None          # pgvector not installed; set later
            ml.quality_score    = round(float(row["quality_score"]),   5)
            ml.popularity_score = round(float(row["download_norm"]),   5)
            ml.recency_score    = round(float(row["recency_score"]),   5)
            ml.sentiment_avg    = round(float(row["sentiment_avg"]),   4)
            ml.final_score      = round(float(row["final_score"]),     5)
            ml.final_rank       = int(row["final_rank"])
            ml.security_score = round(float(row["security_score"]), 5)
            ml.computed_at      = datetime.now(tz=timezone.utc)
            saved += 1

    log.info(f"   Saved ML features for {saved} apps")


#  STEP 8 — Recommend function (used by the API)

def recommend(
    query: Optional[str] = None,
    category_id: Optional[int] = None,
    top_n: int = 10,
) -> list[dict]:
    """
    Return top_n recommended apps.

    - If query is given: rank by cosine similarity to query text
    - If category_id given: filter to that category first
    - Otherwise: return top apps by final_score
    """
    from models.models import MLFeatures, App, AppMetadata, Category

    with get_session() as session:
        q = (
            session.query(App, AppMetadata, MLFeatures)
            .join(AppMetadata, App.id == AppMetadata.app_id, isouter=True)
            .join(MLFeatures,  App.id == MLFeatures.app_id,  isouter=True)
        )

        if category_id:
            q = q.filter(App.category_id == category_id)

        rows = q.all()

    if not rows:
        return []

    results = []
    for app, meta, ml in rows:
        results.append({
            "app_id":       app.id,
            "name":         app.name,
            "store":        app.store.value,
            "icon_url":     app.icon_url,
            "avg_rating":   float(meta.avg_rating or 0) if meta else 0,
            "download_count": int(meta.download_count or 0) if meta else 0,
            "final_score":  float(ml.final_score or 0) if ml else 0,
            "final_rank":   int(ml.final_rank or 9999) if ml else 9999,
            "description":  (meta.description or "")[:200] if meta else "",
        })

    if query:
        # Re-rank by TF-IDF similarity to query
        texts     = [r["description"] for r in results]
        vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
        try:
            mat          = vectorizer.fit_transform(texts)
            query_vec    = vectorizer.transform([query])
            sims         = cosine_similarity(query_vec, mat).flatten()
            for i, r in enumerate(results):
                r["final_score"] = float(sims[i])
        except Exception:
            pass

    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results[:top_n]


#  MAIN — run the full pipeline

def run_pipeline() -> None:
    log.info(" Starting ML pipeline...")

    # Load
    apps_df         = load_apps()
    reviews_df      = load_reviews()
    interactions_df = load_interactions()

    if apps_df.empty:
        log.error("No apps found in database. Run the scraper first.")
        return

    # Preprocess
    apps_df = preprocess_text(apps_df)

    # TF-IDF
    tfidf_matrix, vectorizer = compute_tfidf(apps_df)

    # Quality
    sentiment_df = compute_sentiment(reviews_df)
    apps_df      = compute_quality_scores(apps_df, sentiment_df)
    
    # Security
    apps_df = compute_security_scores(apps_df)

    # Collaborative
    apps_df = compute_collaborative_scores(apps_df, interactions_df)

    # Hybrid
    apps_df = compute_hybrid_scores(apps_df, tfidf_matrix)

    # Save
    save_ml_features(apps_df, vectorizer, tfidf_matrix)

    # Preview top 10
    top10 = apps_df.nsmallest(10, "final_rank")[["name", "final_score", "final_rank", "quality_score"]]
    log.info("\n Top 10 apps:\n" + top10.to_string(index=False))

    log.info("\n Pipeline complete!")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_pipeline()