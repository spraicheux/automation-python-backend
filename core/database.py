"""
core/database.py
SQLAlchemy engine + session factory for Azure PostgreSQL.
"""
import os
import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")

# Declarative base used by all ORM models
Base = declarative_base()

_engine = None
SessionLocal = None


def get_engine():
    """Lazily create and return the SQLAlchemy engine."""
    global _engine
    if _engine is None:
        if not DATABASE_URL:
            raise RuntimeError(
                "DATABASE_URL environment variable is not set. "
                "Add it to your .env file."
            )
        # SQLite (used by the committed demo scripts / unit tests) does not
        # accept the pooled-connection arguments; apply them only to the real
        # server engines (Azure PostgreSQL in production).
        _kwargs = {"pool_pre_ping": True, "echo": False}
        if not str(DATABASE_URL).startswith("sqlite"):
            _kwargs.update(pool_size=5, max_overflow=10)
        _engine = create_engine(DATABASE_URL, **_kwargs)
        logger.info("✓ SQLAlchemy engine created for Azure PostgreSQL")
    return _engine


def get_session_factory():
    """Return (and lazily create) the SessionLocal factory."""
    global SessionLocal
    if SessionLocal is None:
        SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return SessionLocal


def get_db():
    """FastAPI dependency — yields a DB session and closes it after use."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables defined via Base.metadata if they do not exist,
    then apply any lightweight schema additions (add-only, idempotent)."""
    try:
        # Import models so their tables are registered on Base.metadata
        from models import offer_item, source_file, price_event  # noqa: F401
        from models import raw_blob  # noqa: F401  durable raw-bytes archive
        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        logger.info("✓ Database tables verified / created")

        # Add-only schema evolution: SQLAlchemy's create_all won't ALTER an
        # existing table, so new columns need explicit statements. IF NOT
        # EXISTS keeps this idempotent so restarts are safe.
        from sqlalchemy import text
        added_columns = [
            # Multi-category (Phase 3 M1)
            ("quantity_unit",       "VARCHAR(32)"),
            ("range_name",          "VARCHAR(255)"),
            ("category_slug",       "VARCHAR(32)"),
            ("perfume_format",      "VARCHAR(32)"),
            ("retail_state",        "VARCHAR(32)"),
            ("gender",              "VARCHAR(32)"),
            ("product_type",        "VARCHAR(64)"),
            ("shade",               "VARCHAR(128)"),
            ("size_weight_g",       "DOUBLE PRECISION"),
            # Phase 3 retest fixes (R-03, R-16): immutable raw descriptions
            ("product_name_raw",    "VARCHAR(1024)"),
            ("brand_raw",           "VARCHAR(255)"),
            ("moq_unit",            "VARCHAR(32)"),
            # Samuel 2026-10-31: source counts in their native unit so that
            # the drawer surfaces "1 FTL available", "100 pieces available",
            # or "12 btls MOQ (= 2 cs)" even when the normalised case field is
            # null (A11 FTL) or converted (A12 MOQ, A07/B05/H02 loose pack).
            # Add-only, nullable — no production rows need backfill.
            ("moq_bottles",         "DOUBLE PRECISION"),
            # Samuel 2026-11-10 (E07): MOQ stated in pallets / FTL kept in its
            # native unit so "MOQ 1 pallet" / "MOQ 1 FTL" is not blank.
            ("moq_pallets",         "DOUBLE PRECISION"),
            ("moq_ftl",             "DOUBLE PRECISION"),
            ("quantity_bottles",    "DOUBLE PRECISION"),
            ("quantity_pallets",    "DOUBLE PRECISION"),
            ("quantity_ftl",        "DOUBLE PRECISION"),
            # Phase 3 acceptance (R-09): FX provenance so Samuel can
            # reconcile EUR amounts against a known FX source. fx_source
            # records whether the rate came from the source document, a
            # static fallback table, or an external daily feed; fx_date
            # (already in model) stays null unless upstream supplies one.
            ("fx_source",           "VARCHAR(128)"),
            # R-07 supersession (acceptance retest): explicit
            # "replaces our earlier Xnn" statements link rows together so
            # history stays accessible but the superseded row is excluded
            # from ACTIONABLE CURRENT / best_price / alerts.
            ("supersedes_ref",      "VARCHAR(255)"),
            ("superseded_by_uid",   "VARCHAR(64)"),
            ("superseded_by_ref",   "VARCHAR(255)"),
            # client §4 (2026-11-06): a filename-derived date must NOT become
            # the commercial offer_date. It is stored here with its provenance
            # and excluded from expiry / alerts / commercial history.
            ("document_date",         "TIMESTAMP"),
            ("document_date_source",  "VARCHAR(255)"),
            # client §6.3: offer-level commercial conditions preserved verbatim.
            ("commercial_conditions", "TEXT"),
            # client §2: what the extraction ran on (never a signature logo).
            ("source_type",           "VARCHAR(255)"),
            # Samuel 2026-11-11: non-numeric MOQ ("Full lot") and the contact
            # person split out of a "Company - Person" supplier string.
            ("moq_text",              "VARCHAR(64)"),
            ("contact_name",          "VARCHAR(255)"),
            # Samuel 2026-12-16 pt5: reversible file-override — JSON snapshot of a
            # row's pre-override comparable values, so a correction can be undone
            # and the original supplier price is preserved and recoverable.
            ("override_backup",       "TEXT"),
        ]
        with engine.begin() as conn:
            for col, coltype in added_columns:
                conn.execute(text(
                    f"ALTER TABLE offer_items "
                    f"ADD COLUMN IF NOT EXISTS {col} {coltype}"
                ))
            # Index on category_slug for dashboard filter speed.
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_offer_items_category_slug "
                "ON offer_items (category_slug)"
            ))
            # Phase 3 M1: content-hash duplicate guard + source-vs-imported
            # audit on the source_files table. Client requirement §2 / §1.
            source_file_columns = [
                ("content_hash",         "VARCHAR(64)"),
                ("expected_row_count",   "INTEGER"),
                ("imported_row_count",   "INTEGER"),
                ("import_incomplete",    "BOOLEAN"),
                # client §2 (2026-11-06): durable copy of the raw offer content
                # so a source survives Redis payload expiry for audit/reprocess.
                ("source_text",          "TEXT"),
                # Tier-2 self-check (2026-11-18): JSON {missed:[lines], phantom:[rows]}
                # naming the exact source lines dropped and the phantom rows added.
                ("reconciliation",       "TEXT"),
            ]
            for col, coltype in source_file_columns:
                conn.execute(text(
                    f"ALTER TABLE source_files "
                    f"ADD COLUMN IF NOT EXISTS {col} {coltype}"
                ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_source_files_content_hash "
                "ON source_files (content_hash)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_offer_items_superseded_by_uid "
                "ON offer_items (superseded_by_uid)"
            ))
            # Post-import speed fix. Both are add-only and idempotent (restart-safe).
            # (1) Supplier canonicalisation (_canonical_supplier_name) runs once per
            #     offer row and matched lower(trim(supplier_name)) with no index, so
            #     every row triggered a full-table scan — O(rows × batch) per import,
            #     the worst scaler as the table grows. A functional index turns each
            #     lookup into an index probe. The expression mirrors the query
            #     (func.lower(func.trim(OfferItemDB.supplier_name))) exactly so the
            #     planner can use it.
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_offer_items_supplier_lower_trim "
                "ON offer_items (lower(trim(supplier_name)))"
            ))
            # (2) The cross-source basis-twin lookup (_sync_basis_from_twin) scans
            #     for review rows that have no stated price, once per import. A
            #     partial index over just those rows keeps that scan tiny regardless
            #     of table size.
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_offer_items_basis_twin "
                "ON offer_items (job_id) "
                "WHERE needs_manual_review = true "
                "AND price_per_case IS NULL AND price_per_unit IS NULL"
            ))
        logger.info("✓ Column additions verified")
    except Exception as e:
        logger.error(f"✗ Failed to initialise database: {e}")
        raise
