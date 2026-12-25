"""recon156 — Best Prices / Alerts through DB persistence (Samuel review-2 §6).

Samuel asked for the comparison engine demonstrated THROUGH ingestion and DB
persistence: duplicate prevention, price history, and auto alerts — not just the
deterministic core in isolation (recon152). These are pure unit tests driving the
REAL record_price_events() engine against an in-memory SQLite database (the repo
convention, see recon100), so they run in CI with no network and no OpenAI. The
client-facing evidence additionally runs the SAME engine through the production
save_offer_to_db() path on PostgreSQL (scripts/best_prices_db_demo.py).
"""
import os
import pathlib
import sys
from datetime import datetime, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "x")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.database import Base
from core.event_writer import record_price_events
from core.normalization import peer_group_id
from models.offer_item import OfferItemDB
from models.price_event import PriceEventDB
from models.source_file import SourceFileDB  # noqa: F401 — FK target, needed by create_all

_T0 = datetime(2026, 6, 1, 12, 0, 0)


def _session():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _ingest(db, uid, job, brand, supplier, price_eur, order):
    """Persist one qualified, eligible, dated offer. `order` fixes ingest order
    (created_at) and keeps the offer recent (non-expired)."""
    db.add(OfferItemDB(
        uid=uid, job_id=job, brand=brand, product_name=f"{brand} 70cl",
        unit_volume_ml=700, units_per_case=6, incoterm="DAP", location="Antwerp",
        custom_status="T2", price_per_unit_eur=price_eur, supplier_name=supplier,
        offer_date=_T0 - timedelta(days=5) + timedelta(hours=order),
        created_at=_T0 + timedelta(hours=order),
    ))
    db.commit()


def _best_per_peer(db):
    """Cheapest persisted offer per peer group, as the Best Prices view derives
    it from the DB."""
    rows = db.query(OfferItemDB).all()
    by = {}
    for r in rows:
        k = peer_group_id(r.brand, r.product_name, unit_volume_ml=r.unit_volume_ml,
                          units_per_case=r.units_per_case, incoterm=r.incoterm,
                          location=r.location, custom_status=r.custom_status)
        by.setdefault(k, []).append(r)
    return {k: min(v, key=lambda r: r.price_per_unit_eur) for k, v in by.items()}


def test_new_best_price_alert_on_cross_supplier_undercut():
    db = _session()
    _ingest(db, "a1", "jobA", "Grey Goose", "Alpha Drinks Ltd", 22.00, 0)
    assert record_price_events(db, scope_job_id="jobA") == []      # nothing to compare yet
    _ingest(db, "b1", "jobB", "Grey Goose", "Beta Wholesale SA", 20.50, 1)
    ev = record_price_events(db, scope_job_id="jobB")
    assert len(ev) == 1
    assert ev[0].event_type == "new_best_price"
    assert ev[0].previous_supplier == "Alpha Drinks Ltd" and ev[0].previous_price_eur == 22.00
    assert ev[0].current_supplier == "Beta Wholesale SA" and ev[0].current_price_eur == 20.50
    db.close()


def test_competitive_supplier_alert_within_5pct():
    db = _session()
    _ingest(db, "a1", "jobA", "Hendricks", "Alpha Drinks Ltd", 25.00, 0)
    record_price_events(db, scope_job_id="jobA")
    _ingest(db, "b1", "jobB", "Hendricks", "Beta Wholesale SA", 26.00, 1)   # +4% from a new supplier
    ev = record_price_events(db, scope_job_id="jobB")
    assert len(ev) == 1 and ev[0].event_type == "competitive_supplier"
    db.close()


def test_duplicate_run_adds_no_events():
    db = _session()
    _ingest(db, "a1", "jobA", "Grey Goose", "Alpha Drinks Ltd", 22.00, 0)
    _ingest(db, "b1", "jobB", "Grey Goose", "Beta Wholesale SA", 20.50, 1)
    first = record_price_events(db, scope_job_id="jobB")
    assert len(first) == 1
    # re-running the engine (as happens after every ingest) must not duplicate
    again = record_price_events(db, scope_job_id="jobB")
    assert again == []
    assert db.query(PriceEventDB).count() == 1
    db.close()


def test_best_price_per_peer_from_db():
    db = _session()
    _ingest(db, "a1", "jobA", "Grey Goose", "Alpha Drinks Ltd", 22.00, 0)
    _ingest(db, "b1", "jobB", "Grey Goose", "Beta Wholesale SA", 20.50, 1)
    best = _best_per_peer(db)
    assert len(best) == 1
    winner = next(iter(best.values()))
    assert winner.supplier_name == "Beta Wholesale SA" and winner.price_per_unit_eur == 20.50
    db.close()


def test_price_history_chains_over_time():
    db = _session()
    _ingest(db, "a1", "jobA", "Grey Goose", "Alpha Drinks Ltd", 22.00, 0)
    record_price_events(db, scope_job_id="jobA")
    _ingest(db, "b1", "jobB", "Grey Goose", "Beta Wholesale SA", 20.50, 1)
    record_price_events(db, scope_job_id="jobB")
    _ingest(db, "a2", "jobD", "Grey Goose", "Alpha Drinks Ltd", 19.75, 2)   # Alpha v2 undercuts
    record_price_events(db, scope_job_id="jobD")
    hist = db.query(PriceEventDB).order_by(PriceEventDB.id).all()
    chain = [(e.previous_price_eur, e.current_price_eur) for e in hist if e.event_type == "new_best_price"]
    assert (22.00, 20.50) in chain and (20.50, 19.75) in chain
    db.close()
