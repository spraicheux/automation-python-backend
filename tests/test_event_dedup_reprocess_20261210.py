"""Samuel 2026-12-10 — reprocessing a file must not duplicate the price-change
history at /api/events. The event de-dup used to be keyed on the offer's internal
uid, and a re-import gets a new uid, so a dated reprocess added a second copy of
the same price move. The content-based guard in core.event_writer makes event
writing idempotent across reprocess while still recording genuinely new events.
"""
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture()
def Session(tmp_path):
    import models.offer_item, models.source_file, models.price_event  # noqa: F401
    from core.database import Base
    eng = create_engine(f"sqlite:///{tmp_path/'ev.db'}")
    Base.metadata.create_all(bind=eng)
    return sessionmaker(bind=eng)


def _mk(uid, supplier, price, created, filename, offer_date):
    from models.offer_item import OfferItemDB
    now = datetime.utcnow()
    return OfferItemDB(
        uid=uid, job_id="j-" + uid, source_filename=filename,
        brand="Kestrel Wharf", product_name="Dry Gin", unit_volume_ml=700,
        units_per_case=6, incoterm="EXW", location="nl", supplier_name=supplier,
        retail_state="retail", price_per_unit=price, price_per_unit_eur=price,
        offer_date=offer_date, date_received=now - timedelta(days=1),
        fx_rate=1.0, fx_source="ECB", created_at=created, needs_manual_review=False)


def _count(Session):
    from models.price_event import PriceEventDB
    with Session() as db:
        return db.query(PriceEventDB).count()


def test_reprocess_does_not_duplicate_event_and_real_event_still_fires(Session):
    from models.offer_item import OfferItemDB
    from core.event_writer import record_price_events
    now = datetime.utcnow()

    with Session() as db:
        db.add(_mk("hill_1", "Hillside Ledger Wholesale", 18.0,
                   now - timedelta(minutes=10), "HL1207.xlsx", now - timedelta(days=2)))
        db.add(_mk("firth_1", "Firth & Barrow Wholesale", 17.0,
                   now - timedelta(minutes=5), "FB1207.xlsx", now - timedelta(days=1)))
        db.commit()
    with Session() as db:
        record_price_events(db); db.commit()
    assert _count(Session) == 1  # Firth €17 beats Hillside €18

    # reprocess Firth's file: delete + re-import with a NEW uid, dates preserved
    with Session() as db:
        for r in db.query(OfferItemDB).filter(OfferItemDB.source_filename == "FB1207.xlsx").all():
            od, dr = r.offer_date, r.date_received
            db.delete(r)
        db.commit()
        nr = _mk("firth_2", "Firth & Barrow Wholesale", 17.0,
                 datetime.utcnow(), "FB1207.xlsx", od)
        nr.date_received = dr
        db.add(nr); db.commit()
    with Session() as db:
        record_price_events(db); db.commit()
    assert _count(Session) == 1  # no duplicate despite the new uid

    # a genuine new cheaper best must still fire
    with Session() as db:
        db.add(_mk("cedar_1", "Cedar Bay Traders", 16.0, datetime.utcnow(),
                   "CEDAR.xlsx", now))
        db.commit()
    with Session() as db:
        record_price_events(db); db.commit()
    assert _count(Session) == 2
