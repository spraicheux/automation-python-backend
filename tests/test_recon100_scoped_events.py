"""recon100 — post-import speed fix: scoped price-event recording.

`record_price_events` runs after EVERY ingest. It used to re-walk the whole
`offer_items` table and re-attempt an INSERT for every historical trading event,
each of which the unique dedup index then rejected (an INSERT → IntegrityError →
ROLLBACK round-trip to Postgres, per event, per import). That failed-insert storm
grows with the database and was the bulk of the ~75 s/import time.

The fix restricts the walk to the peer groups the just-imported job actually
touched. Every other group is unchanged since its own last walk, so re-walking it
could only re-emit already-recorded (de-duplicated) events. These tests prove the
scoped run produces EXACTLY the same new events as the full scan, never
duplicates, and that a new row into an existing group still (re)builds that
group's whole chain.

Pure unit tests — real `record_price_events` against in-memory SQLite, no network,
no production, no OpenAI.
"""
import os
import sys
import pathlib
from datetime import datetime, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "x")

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from core.database import Base  # noqa: E402
from models.offer_item import OfferItemDB  # noqa: E402
from models.source_file import SourceFileDB  # noqa: E402  (FK target table)
from models.price_event import PriceEventDB  # noqa: E402
from core.event_writer import record_price_events  # noqa: E402

_ = SourceFileDB  # keep import so create_all builds source_files

_T0 = datetime(2026, 1, 1, 12, 0, 0)


def _session():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _offer(db, uid, job, brand, supplier, price_eur, order):
    """Add one qualified, eligible offer row. `order` fixes ingest order
    (created_at) and the (non-expired, present) offer_date."""
    db.add(OfferItemDB(
        uid=uid, job_id=job,
        brand=brand, product_name=f"{brand} Product",
        unit_volume_ml=700, units_per_case=6,
        incoterm="EXW", location="Rotterdam",
        price_per_unit_eur=price_eur, supplier_name=supplier,
        offer_date=_T0 - timedelta(days=90) + timedelta(hours=order),
        created_at=_T0 + timedelta(hours=order),
    ))
    db.commit()


def _event_keys(db):
    return {
        (e.peer_group_id, e.current_uid, e.previous_uid)
        for e in db.query(PriceEventDB).all()
    }


def _two_groups(db):
    # Group A (BrandA): SupA 100 then SupB 90 (undercut) — job j2 lands the 2nd row.
    _offer(db, "a1", "j1", "BrandA", "SupA", 100.0, order=0)
    _offer(db, "a2", "j2", "BrandA", "SupB", 90.0, order=1)
    # Group B (BrandB): SupA 50 then SupB 45 (undercut) — job j3 lands the 2nd row.
    _offer(db, "b1", "j1", "BrandB", "SupA", 50.0, order=0)
    _offer(db, "b2", "j3", "BrandB", "SupB", 45.0, order=1)


class TestScopedEventRecording:
    def test_scope_walks_only_the_touched_group(self):
        db = _session()
        _two_groups(db)
        # j2 only touched group A -> exactly the A event, group B untouched.
        new = record_price_events(db, scope_job_id="j2")
        assert len(new) == 1, [e.message for e in new]
        # The one event is the group-A transition (a1 -> a2), not a B event.
        assert new[0].current_uid == "a2" and new[0].previous_uid == "a1"
        # Group B produced nothing because it was never walked.
        assert db.query(PriceEventDB).count() == 1

    def test_scoped_union_equals_full_scan(self):
        # A full scan writes both groups' events; scoping each touching job in
        # turn must write the SAME set of events, no more and no fewer.
        full_db = _session()
        _two_groups(full_db)
        record_price_events(full_db, scope_job_id=None)  # full rebuild
        full = _event_keys(full_db)
        assert len(full) == 2

        scoped_db = _session()
        _two_groups(scoped_db)
        record_price_events(scoped_db, scope_job_id="j2")
        record_price_events(scoped_db, scope_job_id="j3")
        assert _event_keys(scoped_db) == full

    def test_scoped_rerun_is_idempotent(self):
        db = _session()
        _two_groups(db)
        record_price_events(db, scope_job_id="j2")
        before = _event_keys(db)
        new = record_price_events(db, scope_job_id="j2")  # replay
        assert new == []
        assert _event_keys(db) == before

    def test_new_row_rebuilds_whole_chain_and_dedups(self):
        db = _session()
        _two_groups(db)
        record_price_events(db, scope_job_id="j2")  # a1 -> a2 recorded
        # A cheaper third offer arrives in group A under a new job.
        _offer(db, "a3", "j4", "BrandA", "SupC", 80.0, order=2)
        new = record_price_events(db, scope_job_id="j4")
        # Only the new transition a2 -> a3 is written; a1 -> a2 dedups.
        assert len(new) == 1, [e.message for e in new]
        ev = new[0]
        assert ev.current_uid == "a3" and ev.previous_uid == "a2"
        # Exactly the two A-group events now exist (a1->a2 and a2->a3), no dup.
        keys = _event_keys(db)
        assert len(keys) == 2
        assert {(c, p) for (_pg, c, p) in keys} == {("a2", "a1"), ("a3", "a2")}

    def test_none_scope_is_full_scan(self):
        db = _session()
        _two_groups(db)
        new = record_price_events(db, scope_job_id=None)
        assert len(new) == 2
        assert len(_event_keys(db)) == 2

    def test_untouched_group_not_backfilled_when_not_scoped(self):
        # Group B has 2 rows but if no job in scope touched it, it is left as-is
        # (it will self-heal the next time a row lands in it — see the chain test).
        db = _session()
        _two_groups(db)
        record_price_events(db, scope_job_id="j2")  # touches A only
        _b_uids = {"b1", "b2"}
        b_events = [e for e in db.query(PriceEventDB).all()
                    if e.current_uid in _b_uids]
        assert b_events == []
        # Now a row lands in B -> its whole chain is built.
        record_price_events(db, scope_job_id="j3")
        b_events = [e for e in db.query(PriceEventDB).all()
                    if e.current_uid in _b_uids]
        assert len(b_events) == 1
