# models/models.py
# SQLAlchemy 2.x ORM models mirroring schema.sql
# Install: pip install sqlalchemy psycopg2-binary pgvector

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, Column, DateTime,
    Enum, ForeignKey, Index, Integer, JSON, Numeric,
    SmallInteger, String, Text, UniqueConstraint, func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ── Base ──────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── Enums ─────────────────────────────────────────────────────────────
class StoreType(str, enum.Enum):
    google_play = "google_play"
    app_store   = "app_store"


class InteractionType(str, enum.Enum):
    view         = "view"
    download     = "download"
    rate         = "rate"
    wishlist     = "wishlist"
    search_click = "search_click"


class JobStatus(str, enum.Enum):
    pending   = "pending"
    running   = "running"
    completed = "completed"
    failed    = "failed"


# ── Developer ─────────────────────────────────────────────────────────
class Developer(Base):
    __tablename__ = "developers"

    id           : Mapped[str]           = mapped_column(UUID(as_uuid=False), primary_key=True, server_default=func.uuid_generate_v4())
    name         : Mapped[str]           = mapped_column(String(255), nullable=False)
    country      : Mapped[Optional[str]] = mapped_column(String(100))
    website      : Mapped[Optional[str]] = mapped_column(Text)
    store        : Mapped[StoreType]     = mapped_column(Enum(StoreType), nullable=False)
    store_dev_id : Mapped[Optional[str]] = mapped_column(String(255))
    created_at   : Mapped[datetime]      = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at   : Mapped[datetime]      = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    apps: Mapped[list["App"]] = relationship("App", back_populates="developer")

    __table_args__ = (
        Index("idx_developers_store_dev_id", "store", "store_dev_id"),
    )

    def __repr__(self) -> str:
        return f"<Developer name={self.name!r} store={self.store}>"


# ── Category ──────────────────────────────────────────────────────────
class Category(Base):
    __tablename__ = "categories"

    id         : Mapped[int]            = mapped_column(Integer, primary_key=True, autoincrement=True)
    name       : Mapped[str]            = mapped_column(String(100), nullable=False, unique=True)
    slug       : Mapped[str]            = mapped_column(String(100), nullable=False, unique=True)
    parent_id  : Mapped[Optional[int]]  = mapped_column(Integer, ForeignKey("categories.id", ondelete="SET NULL"))
    store      : Mapped[Optional[StoreType]] = mapped_column(Enum(StoreType))
    created_at : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    parent   : Mapped[Optional["Category"]]  = relationship("Category", remote_side="Category.id")
    children : Mapped[list["Category"]]      = relationship("Category", back_populates="parent")
    apps     : Mapped[list["App"]]           = relationship("App", back_populates="category")

    def __repr__(self) -> str:
        return f"<Category name={self.name!r}>"


# ── App ───────────────────────────────────────────────────────────────
class App(Base):
    __tablename__ = "apps"

    id           : Mapped[str]            = mapped_column(UUID(as_uuid=False), primary_key=True, server_default=func.uuid_generate_v4())
    store        : Mapped[StoreType]      = mapped_column(Enum(StoreType), nullable=False)
    store_app_id : Mapped[str]            = mapped_column(String(255), nullable=False)
    name         : Mapped[str]            = mapped_column(String(255), nullable=False)
    developer_id : Mapped[Optional[str]]  = mapped_column(UUID(as_uuid=False), ForeignKey("developers.id", ondelete="SET NULL"))
    category_id  : Mapped[Optional[int]]  = mapped_column(Integer, ForeignKey("categories.id", ondelete="SET NULL"))
    price        : Mapped[float]          = mapped_column(Numeric(10, 2), nullable=False, default=0.00)
    currency     : Mapped[str]            = mapped_column(String(10), nullable=False, default="USD")
    is_free      : Mapped[bool]           = mapped_column(Boolean, nullable=False, default=True)
    package_name : Mapped[Optional[str]]  = mapped_column(String(255))
    store_url    : Mapped[Optional[str]]  = mapped_column(Text)
    icon_url     : Mapped[Optional[str]]  = mapped_column(Text)
    created_at   : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at   : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    developer : Mapped[Optional["Developer"]]  = relationship("Developer", back_populates="apps")
    category  : Mapped[Optional["Category"]]   = relationship("Category",  back_populates="apps")
    app_metadata  : Mapped[Optional["AppMetadata"]] = relationship("AppMetadata", back_populates="app", uselist=False)
    reviews   : Mapped[list["Review"]]          = relationship("Review",      back_populates="app")
    ml_features: Mapped[Optional["MLFeatures"]] = relationship("MLFeatures",  back_populates="app", uselist=False)
    interactions: Mapped[list["UserInteraction"]] = relationship("UserInteraction", back_populates="app")

    __table_args__ = (
        UniqueConstraint("store", "store_app_id"),
        Index("idx_apps_store",      "store"),
        Index("idx_apps_category",   "category_id"),
        Index("idx_apps_developer",  "developer_id"),
        Index("idx_apps_updated_at", "updated_at"),
    )

    def __repr__(self) -> str:
        return f"<App name={self.name!r} store={self.store}>"


# ── AppMetadata ───────────────────────────────────────────────────────
class AppMetadata(Base):
    __tablename__ = "app_metadata"

    app_id            : Mapped[str]            = mapped_column(UUID(as_uuid=False), ForeignKey("apps.id", ondelete="CASCADE"), primary_key=True)
    description       : Mapped[Optional[str]]  = mapped_column(Text)
    short_description : Mapped[Optional[str]]  = mapped_column(String(500))
    avg_rating        : Mapped[Optional[float]]= mapped_column(Numeric(3, 2))
    rating_count      : Mapped[int]            = mapped_column(BigInteger, nullable=False, default=0)
    download_count    : Mapped[int]            = mapped_column(BigInteger, nullable=False, default=0)
    size_bytes        : Mapped[Optional[int]]  = mapped_column(BigInteger)
    current_version   : Mapped[Optional[str]]  = mapped_column(String(50))
    min_os_version    : Mapped[Optional[str]]  = mapped_column(String(50))
    content_rating    : Mapped[Optional[str]]  = mapped_column(String(50))
    last_updated      : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    release_date      : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    in_app_purchases  : Mapped[bool]           = mapped_column(Boolean, nullable=False, default=False)
    ads_supported     : Mapped[bool]           = mapped_column(Boolean, nullable=False, default=False)
    permissions       : Mapped[dict]           = mapped_column(JSON, nullable=False, default=list)
    screenshots       : Mapped[dict]           = mapped_column(JSON, nullable=False, default=list)
    tags              : Mapped[dict]           = mapped_column(JSON, nullable=False, default=list)
    scraped_at        : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    app: Mapped["App"] = relationship("App", back_populates="app_metadata")

    __table_args__ = (
        CheckConstraint("avg_rating BETWEEN 0 AND 5", name="chk_avg_rating"),
        Index("idx_metadata_avg_rating",     "avg_rating"),
        Index("idx_metadata_download_count", "download_count"),
    )

    def __repr__(self) -> str:
        return f"<AppMetadata app_id={self.app_id!r} rating={self.avg_rating}>"


# ── Review ────────────────────────────────────────────────────────────
class Review(Base):
    __tablename__ = "reviews"

    id              : Mapped[str]            = mapped_column(UUID(as_uuid=False), primary_key=True, server_default=func.uuid_generate_v4())
    app_id          : Mapped[str]            = mapped_column(UUID(as_uuid=False), ForeignKey("apps.id", ondelete="CASCADE"), nullable=False)
    store_review_id : Mapped[Optional[str]]  = mapped_column(String(255))
    reviewer_name   : Mapped[Optional[str]]  = mapped_column(String(255))
    rating          : Mapped[int]            = mapped_column(SmallInteger, nullable=False)
    review_text     : Mapped[Optional[str]]  = mapped_column(Text)
    sentiment_score : Mapped[Optional[float]]= mapped_column(Numeric(5, 4))
    thumbs_up_count : Mapped[int]            = mapped_column(Integer, nullable=False, default=0)
    reviewed_at     : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    scraped_at      : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    app: Mapped["App"] = relationship("App", back_populates="reviews")

    __table_args__ = (
        CheckConstraint("rating BETWEEN 1 AND 5", name="chk_review_rating"),
        UniqueConstraint("app_id", "store_review_id"),
        Index("idx_reviews_app_id",      "app_id"),
        Index("idx_reviews_rating",      "rating"),
        Index("idx_reviews_reviewed_at", "reviewed_at"),
    )

    def __repr__(self) -> str:
        return f"<Review app_id={self.app_id!r} rating={self.rating}>"


# ── User ──────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id          : Mapped[str]            = mapped_column(UUID(as_uuid=False), primary_key=True, server_default=func.uuid_generate_v4())
    external_id : Mapped[Optional[str]]  = mapped_column(String(255), unique=True)
    created_at  : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    interactions: Mapped[list["UserInteraction"]] = relationship("UserInteraction", back_populates="user")

    def __repr__(self) -> str:
        return f"<User id={self.id!r}>"


# ── UserInteraction ───────────────────────────────────────────────────
class UserInteraction(Base):
    __tablename__ = "user_interactions"

    id             : Mapped[int]           = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id        : Mapped[str]           = mapped_column(UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    app_id         : Mapped[str]           = mapped_column(UUID(as_uuid=False), ForeignKey("apps.id",  ondelete="CASCADE"), nullable=False)
    action         : Mapped[InteractionType] = mapped_column(Enum(InteractionType), nullable=False)
    implicit_score : Mapped[Optional[float]] = mapped_column(Numeric(4, 3))
    created_at     : Mapped[datetime]      = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped["User"] = relationship("User", back_populates="interactions")
    app : Mapped["App"]  = relationship("App",  back_populates="interactions")

    # Implicit score weights for the ML pipeline
    SCORE_WEIGHTS: dict[str, float] = {
        "view":         0.1,
        "search_click": 0.2,
        "wishlist":     0.5,
        "rate":         0.7,
        "download":     1.0,
    }

    __table_args__ = (
        Index("idx_interactions_user",    "user_id"),
        Index("idx_interactions_app",     "app_id"),
        Index("idx_interactions_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<UserInteraction user={self.user_id!r} app={self.app_id!r} action={self.action}>"


# ── MLFeatures ────────────────────────────────────────────────────────
class MLFeatures(Base):
    __tablename__ = "ml_features"

    app_id           : Mapped[str]            = mapped_column(UUID(as_uuid=False), ForeignKey("apps.id", ondelete="CASCADE"), primary_key=True)
    tfidf_vector     : Mapped[Optional[dict]] = mapped_column(JSON)           # {term: weight}
    embedding        : Mapped[Optional[list]] = mapped_column(Vector(384))    # sentence-transformers dim
    quality_score    : Mapped[Optional[float]]= mapped_column(Numeric(6, 5))
    popularity_score : Mapped[Optional[float]]= mapped_column(Numeric(6, 5))
    recency_score    : Mapped[Optional[float]]= mapped_column(Numeric(6, 5))
    sentiment_avg    : Mapped[Optional[float]]= mapped_column(Numeric(5, 4))
    final_score      : Mapped[Optional[float]]= mapped_column(Numeric(6, 5))
    security_score   : Mapped[Optional[float]]= mapped_column(Numeric(6, 5))
    final_rank       : Mapped[Optional[int]]  = mapped_column(Integer)
    final_rank       : Mapped[Optional[int]]  = mapped_column(Integer)
    computed_at      : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    app: Mapped["App"] = relationship("App", back_populates="ml_features")

    __table_args__ = (
        Index("idx_ml_final_score", "final_score"),
        Index("idx_ml_final_rank",  "final_rank"),
    )

    def __repr__(self) -> str:
        return f"<MLFeatures app_id={self.app_id!r} rank={self.final_rank}>"


# ── ScrapingJob ───────────────────────────────────────────────────────
class ScrapingJob(Base):
    __tablename__ = "scraping_jobs"

    id            : Mapped[int]            = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    store         : Mapped[StoreType]      = mapped_column(Enum(StoreType), nullable=False)
    category      : Mapped[Optional[str]]  = mapped_column(String(100))
    status        : Mapped[JobStatus]      = mapped_column(Enum(JobStatus), nullable=False, default=JobStatus.pending)
    apps_scraped  : Mapped[int]            = mapped_column(Integer, nullable=False, default=0)
    error_message : Mapped[Optional[str]]  = mapped_column(Text)
    started_at    : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    completed_at  : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    created_at    : Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self) -> str:
        return f"<ScrapingJob id={self.id} store={self.store} status={self.status}>"