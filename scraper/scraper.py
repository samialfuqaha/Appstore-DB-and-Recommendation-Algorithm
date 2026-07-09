# scraper/scraper.py
# Scrapes Google Play Store using google-play-scraper
# and seeds the database via SQLAlchemy models.
#
# Install dependencies:
#   pip install google-play-scraper requests sqlalchemy psycopg2-binary pgvector python-dotenv

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

from google_play_scraper import app as gp_app
from google_play_scraper import reviews as gp_reviews
from google_play_scraper import search as gp_search
from google_play_scraper.exceptions import NotFoundError

# Add parent directory to path so we can import models
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.database import create_tables, get_session
from models.models import (
    App, AppMetadata, Category, Developer, Review,
    ScrapingJob, StoreType, JobStatus,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────
SEARCH_TERMS = [
    "photo editor",
    "music player",
    "fitness tracker",
    "language learning",
    "budget tracker",
    "vpn",
    "todo list",
    "weather",
    "podcast",
    "note taking",
]

APPS_PER_TERM    = 10   # number of search results per keyword
REVIEWS_PER_APP  = 20   # number of reviews to scrape per app
REQUEST_DELAY    = 0.5  # seconds between requests (be polite)

# Predefined categories (seeded once)
CATEGORIES = [
    {"name": "Productivity",    "slug": "productivity"},
    {"name": "Health & Fitness","slug": "health_fitness"},
    {"name": "Music & Audio",   "slug": "music_audio"},
    {"name": "Photography",     "slug": "photography"},
    {"name": "Finance",         "slug": "finance"},
    {"name": "Education",       "slug": "education"},
    {"name": "Entertainment",   "slug": "entertainment"},
    {"name": "Travel & Local",  "slug": "travel_local"},
    {"name": "Tools",           "slug": "tools"},
    {"name": "Communication",   "slug": "communication"},
    {"name": "Other",           "slug": "other"},
]

# Map Play Store genre strings → our category slugs
GENRE_MAP: dict[str, str] = {
    "PRODUCTIVITY":     "productivity",
    "HEALTH_AND_FITNESS":"health_fitness",
    "MUSIC_AND_AUDIO":  "music_audio",
    "PHOTOGRAPHY":      "photography",
    "FINANCE":          "finance",
    "EDUCATION":        "education",
    "ENTERTAINMENT":    "entertainment",
    "TRAVEL_AND_LOCAL": "travel_local",
    "TOOLS":            "tools",
    "COMMUNICATION":    "communication",
}


# ── Helpers ───────────────────────────────────────────────────────────

def seed_categories(session) -> dict[str, int]:
    """Insert predefined categories; return {slug: id} map."""
    slug_to_id: dict[str, int] = {}
    for cat_data in CATEGORIES:
        cat = session.query(Category).filter_by(slug=cat_data["slug"]).first()
        if not cat:
            cat = Category(name=cat_data["name"], slug=cat_data["slug"])
            session.add(cat)
            session.flush()
        slug_to_id[cat.slug] = cat.id
    return slug_to_id


def get_or_create_developer(session, dev_id: str, dev_name: str) -> Developer:
    dev = session.query(Developer).filter_by(
        store=StoreType.google_play, store_dev_id=dev_id
    ).first()
    if not dev:
        dev = Developer(
            name=dev_name or "Unknown",
            store=StoreType.google_play,
            store_dev_id=dev_id,
        )
        session.add(dev)
        session.flush()
    return dev


def parse_download_count(installs_str: Optional[str]) -> int:
    """Convert '10,000,000+' → 10000000."""
    if not installs_str:
        return 0
    clean = installs_str.replace("+", "").replace(",", "").strip()
    try:
        return int(clean)
    except ValueError:
        return 0


def scrape_app_detail(package_id: str) -> Optional[dict]:
    """Fetch full app details from Play Store."""
    try:
        result = gp_app(package_id, lang="en", country="us")
        time.sleep(REQUEST_DELAY)
        return result
    except NotFoundError:
        log.warning(f"App not found: {package_id}")
        return None
    except Exception as e:
        log.error(f"Error fetching {package_id}: {e}")
        return None


def scrape_reviews(package_id: str, count: int = REVIEWS_PER_APP) -> list[dict]:
    """Fetch reviews for an app."""
    try:
        result, _ = gp_reviews(package_id, lang="en", country="us", count=count)
        time.sleep(REQUEST_DELAY)
        return result
    except Exception as e:
        log.error(f"Error fetching reviews for {package_id}: {e}")
        return []


def save_app_to_db(session, detail: dict, slug_to_id: dict[str, int]) -> Optional[App]:
    """Upsert a single app + metadata into the database."""
    package_id = detail.get("appId")
    if not package_id:
        return None

    # Resolve category
    genre     = (detail.get("genre") or "").upper().replace(" & ", "_AND_").replace(" ", "_")
    cat_slug  = GENRE_MAP.get(genre, "other")
    cat_id    = slug_to_id.get(cat_slug)

    # Developer
    dev = get_or_create_developer(
        session,
        dev_id=detail.get("developerId", package_id),
        dev_name=detail.get("developer", "Unknown"),
    )

    # App (upsert via merge)
    app = session.query(App).filter_by(
        store=StoreType.google_play, store_app_id=package_id
    ).first()

    if not app:
        app = App(
            store=StoreType.google_play,
            store_app_id=package_id,
            name=detail.get("title", "Unknown"),
            developer_id=dev.id,
            category_id=cat_id,
            price=float(detail.get("price") or 0),
            is_free=detail.get("free", True),
            package_name=package_id,
            store_url=detail.get("url"),
            icon_url=detail.get("icon"),
        )
        session.add(app)
        session.flush()
    else:
        app.name      = detail.get("title", app.name)
        app.icon_url  = detail.get("icon", app.icon_url)
        app.store_url = detail.get("url", app.store_url)

    # Metadata (upsert)
    meta = session.query(AppMetadata).filter_by(app_id=app.id).first()
    if not meta:
        meta = AppMetadata(app_id=app.id)
        session.add(meta)

    meta.description       = detail.get("description")
    meta.short_description = detail.get("summary")
    meta.avg_rating        = round(float(detail.get("score") or 0), 2) or None
    meta.rating_count      = int(detail.get("ratings") or 0)
    meta.download_count    = parse_download_count(detail.get("installs"))
    meta.current_version   = detail.get("version")
    meta.content_rating    = detail.get("contentRating")
    meta.in_app_purchases  = bool(detail.get("containsAds") or detail.get("offersIAP"))
    meta.permissions       = detail.get("permissions") or []
    meta.screenshots       = detail.get("screenshots") or []
    meta.tags              = [detail.get("genre")] if detail.get("genre") else []

    released = detail.get("released")
    if released:
        try:
            meta.release_date = datetime.strptime(released, "%b %d, %Y").replace(tzinfo=timezone.utc)
        except Exception:
            pass

    updated = detail.get("updated")
    if updated:
        try:
            meta.last_updated = datetime.fromtimestamp(updated, tz=timezone.utc)
        except Exception:
            pass

    meta.scraped_at = datetime.now(tz=timezone.utc)
    return app


def save_reviews_to_db(session, app: App, raw_reviews: list[dict]) -> int:
    """Insert new reviews, skip duplicates. Returns count inserted."""
    inserted = 0
    for r in raw_reviews:
        review_id = r.get("reviewId")
        if not review_id:
            continue
        exists = session.query(Review).filter_by(
            app_id=app.id, store_review_id=review_id
        ).first()
        if exists:
            continue
        review = Review(
            app_id=app.id,
            store_review_id=review_id,
            reviewer_name=r.get("userName"),
            rating=int(r.get("score") or 3),
            review_text=r.get("content"),
            thumbs_up_count=int(r.get("thumbsUpCount") or 0),
        )
        at = r.get("at")
        if at:
            review.reviewed_at = at if isinstance(at, datetime) else datetime.fromtimestamp(at, tz=timezone.utc)
        session.add(review)
        inserted += 1
    return inserted


# ── Main scraper ──────────────────────────────────────────────────────

def run_scraper(
    search_terms: list[str] = SEARCH_TERMS,
    apps_per_term: int = APPS_PER_TERM,
    reviews_per_app: int = REVIEWS_PER_APP,
) -> None:
    """Full scrape: search → detail → reviews → DB."""
    log.info("🚀 Starting scraper...")
    create_tables()

    with get_session() as session:
        slug_to_id = seed_categories(session)
        log.info(f"✅ Seeded {len(slug_to_id)} categories")

    total_apps    = 0
    total_reviews = 0

    for term in search_terms:
        log.info(f"🔍 Searching: '{term}'")

        # Log job
        with get_session() as session:
            job = ScrapingJob(
                store=StoreType.google_play,
                category=term,
                status=JobStatus.running,
                started_at=datetime.now(tz=timezone.utc),
            )
            session.add(job)
            session.flush()
            job_id = job.id

        try:
            search_results = gp_search(term, lang="en", country="us", n_hits=apps_per_term)
            time.sleep(REQUEST_DELAY)

            term_count = 0
            for result in search_results:
                package_id = result.get("appId")
                if not package_id:
                    continue

                log.info(f"  📦 Fetching: {package_id}")
                detail = scrape_app_detail(package_id)
                if not detail:
                    continue

                with get_session() as session:
                    slug_to_id_local = seed_categories(session)
                    app = save_app_to_db(session, detail, slug_to_id_local)
                    if app:
                        raw_reviews = scrape_reviews(package_id, count=reviews_per_app)
                        n = save_reviews_to_db(session, app, raw_reviews)
                        total_reviews += n
                        log.info(f"    ✅ {detail.get('title')} — {n} reviews saved")
                        term_count += 1

            total_apps += term_count

            # Update job: completed
            with get_session() as session:
                job = session.query(ScrapingJob).get(job_id)
                job.status       = JobStatus.completed
                job.apps_scraped = term_count
                job.completed_at = datetime.now(tz=timezone.utc)

        except Exception as e:
            log.error(f"  ❌ Failed for term '{term}': {e}")
            with get_session() as session:
                job = session.query(ScrapingJob).get(job_id)
                job.status        = JobStatus.failed
                job.error_message = str(e)
                job.completed_at  = datetime.now(tz=timezone.utc)

    log.info(f"\n✅ Scraping complete — {total_apps} apps, {total_reviews} reviews saved.")


# ── Entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_scraper()