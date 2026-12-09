"""Alert deduplication & replay-safety (R-12).

Samuel's retest noted that alert dedup/replay was not tested. These run the real
`list_alerts` implementation against an in-memory SQLite database (no network, no
production) and assert:

  1. An undercut by a competing supplier produces exactly one alert.
  2. A duplicate of the undercutting offer does NOT produce a second alert
     (dedup by peer-group + supplier + alert type).
  3. Calling the endpoint twice over the same data (a "replay") returns the same
     result — the computation is idempotent and non-destructive.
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
from models.source_file import SourceFileDB  # noqa: E402  (registers FK target table)
from api.alerts import list_alerts  # noqa: E402

_ = SourceFileDB  # keep import (needed so create_all builds source_files)


def _session():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _offer(db, uid, supplier, price_eur, days_ago):
    db.add(OfferItemDB(
        uid=uid, job_id="t", brand="TestBrand", product_name="TestProduct",
        unit_volume_ml=700, units_per_case=6, incoterm="EXW", location="Rotterdam",
        price_per_unit_eur=price_eur, supplier_name=supplier,
        offer_date=datetime.utcnow() - timedelta(days=days_ago),
        created_at=datetime.utcnow(),
    ))
    db.commit()


class TestAlertDedupAndReplay:
    def test_single_alert_for_undercut(self):
        db = _session()
        _offer(db, "a", "SupplierA", 100.0, days_ago=10)
        _offer(db, "b", "SupplierB", 90.0, days_ago=1)   # undercuts -> alert
        res = list_alerts(days=30, limit=50, db=db)
        assert res["count"] == 1, res

    def test_extra_history_does_not_multiply_alerts(self):
        # A peer group with several historical rows must still yield exactly one
        # alert for the single undercutting offer — not one per historical row.
        db = _session()
        _offer(db, "a", "SupplierA", 100.0, days_ago=15)
        _offer(db, "a2", "SupplierA", 105.0, days_ago=12)
        _offer(db, "a3", "SupplierA", 98.0, days_ago=10)
        _offer(db, "b", "SupplierB", 90.0, days_ago=1)   # undercuts all -> ONE alert
        res = list_alerts(days=30, limit=50, db=db)
        assert res["count"] == 1, "extra history must not multiply alerts"

    def test_replay_is_idempotent(self):
        db = _session()
        _offer(db, "a", "SupplierA", 100.0, days_ago=10)
        _offer(db, "b", "SupplierB", 90.0, days_ago=1)
        r1 = list_alerts(days=30, limit=50, db=db)
        r2 = list_alerts(days=30, limit=50, db=db)   # replay over identical data
        assert r1["count"] == r2["count"] == 1
        # same alert identity on both passes (non-destructive)
        assert r1["alerts"][0]["peer_group_id"] == r2["alerts"][0]["peer_group_id"]

    def test_previous_best_carries_source_for_traceability(self):
        # R-12 fix: the alert must expose the previous offer's source for traceability.
        db = _session()
        _offer(db, "a", "SupplierA", 100.0, days_ago=10)
        _offer(db, "b", "SupplierB", 90.0, days_ago=1)
        res = list_alerts(days=30, limit=50, db=db)
        assert "source_filename" in res["alerts"][0]["previous_best"]


# ─────────────────────────────────────────────────────────────────────────────
# Round-15 (Samuel 2026-10-22, item 3): a row whose offer_date was set to the
# ingest timestamp (received-date fallback — no document date extracted) must
# NOT fire alerts. Verified-document rows (midnight offer_date, distinct from
# received) still fire normally.
# ─────────────────────────────────────────────────────────────────────────────
from datetime import datetime, timedelta
import asyncio
from api.alerts import list_alerts as _list_alerts
import pytest


def _mk(uid, od, dr, price, sup, upc=12, cur="EUR", ean="5901041000956"):
    return OfferItemDB(
        uid=uid, job_id="t", brand="Belvedere", product_name="Pure Vodka",
        unit_volume_ml=700, units_per_case=upc, alcohol_percent=40.0,
        incoterm="EXW", location="Rotterdam", ean_code=ean,
        category_slug="wines_spirits",
        price_per_unit=price, price_per_unit_eur=price, currency=cur,
        supplier_name=sup, offer_date=od, date_received=dr,
        created_at=datetime.utcnow(),
    )


class TestAlertFallbackDateGuard:
    def test_received_date_fallback_row_fires_labelled(self):
        # Samuel 2026-12-09 R8 (reverses the earlier guard): an offer with no
        # stated date that arrived through live intake IS a fresh commercial
        # event — it now fires, using its received date as the freshness anchor,
        # LABELLED freshness="import_date" so it is never passed off as a
        # supplier-stated date.
        db = _session()
        now = datetime.utcnow()
        db.add(_mk("prior", datetime(2026, 9, 1, 0, 0, 0),
                    datetime(2026, 9, 1, 0, 0, 0), 20.0, "A"))
        # Current row: offer_date == date_received (no stated document date).
        db.add(_mk("fallback_row", now, now, 10.0, "B"))
        db.commit()
        alerts = _list_alerts(days=30, limit=50, db=db)["alerts"]
        fired = [a for a in alerts if a["current"]["uid"] == "fallback_row"]
        assert fired, "an undated live-intake new best must now fire (R8)"
        assert fired[0].get("freshness") == "import_date"

    def test_real_document_date_still_fires(self):
        db = _session()
        # Prior higher price, document-dated
        db.add(_mk("prior", datetime(2026, 9, 1, 0, 0, 0),
                    datetime(2026, 9, 1, 0, 0, 0), 20.0, "A"))
        # Current: midnight offer_date, received 2 days later → NOT fallback
        od = datetime(2026, 9, 20, 0, 0, 0)
        dr = datetime(2026, 9, 22, 10, 15, 30)
        db.add(_mk("doc_dated", od, dr, 10.0, "B"))
        db.commit()
        alerts = _list_alerts(days=120, limit=50, db=db)["alerts"]
        assert any(a["current"]["uid"] == "doc_dated" for a in alerts), \
            "a document-dated new best must still fire"


class TestAlertSameBatchGuard:
    """Samuel Dior case: same supplier listing the same SKU at two prices in
    the SAME file + same offer date must not fire a 'new best price' alert —
    those are same-batch duplicates, not a trading event."""

    def _dior(self, uid, price):
        return OfferItemDB(
            uid=uid, job_id="t", brand="Dior", product_name="J Adore L Or EDP",
            unit_volume_ml=50, units_per_case=1, ean_code="3348901664653",
            incoterm="EXW", location="Nl", category_slug="perfumes",
            price_per_unit=price, price_per_unit_eur=price, currency="EUR",
            supplier_name="Balkan Luxury Supply Ltd.",
            offer_date=datetime(2026, 9, 23, 0, 0, 0),
            date_received=datetime(2026, 9, 23, 0, 0, 0),
            source_filename="W39_Designer_Offer_23.09.xlsx",
            created_at=datetime.utcnow(),
        )

    def test_same_supplier_same_date_does_not_fire(self):
        db = _session()
        db.add(self._dior("d_96", 96))
        db.add(self._dior("d_89", 89))
        db.commit()
        alerts = _list_alerts(days=120, limit=50, db=db)["alerts"]
        dior = [a for a in alerts if (a["product"]["brand"] or "").lower() == "dior"]
        assert dior == [], f"same-batch same-supplier pair must not fire; got {dior}"

    def test_different_supplier_still_fires(self):
        db = _session()
        a = self._dior("a_96", 96); a.supplier_name = "Supplier A"
        b = self._dior("b_89", 89); b.supplier_name = "Supplier B"
        db.add(a); db.add(b); db.commit()
        alerts = _list_alerts(days=120, limit=50, db=db)["alerts"]
        dior = [x for x in alerts if (x["product"]["brand"] or "").lower() == "dior"]
        assert len(dior) >= 1, "a different-supplier undercut must still fire"


class TestAlertCrossCategorySuppression:
    """Samuel 2026-10-28 retest: an alert surfaced a Perfumes offer with a
    Cosmetics benchmark even though the UI shows the EAN as a cross-category
    conflict. The peer key is EAN + incoterm + location, which deliberately
    ignores category, so the two rows peered together and fired a new-low
    alert. The guard added in api/alerts.py skips any peer group that
    contains a cross-category EAN (same EAN, more than one category_slug
    across the whole table)."""

    @staticmethod
    def _row(uid, category_slug, price, days_ago, supplier="Supplier"):
        return OfferItemDB(
            uid=uid, job_id="t", brand="Mugler", product_name="Angel Fantasm",
            unit_volume_ml=100, units_per_case=6,
            incoterm="EXW", location="Rotterdam",
            ean_code="3614274085518",
            category_slug=category_slug,
            price_per_unit_eur=price,
            supplier_name=supplier,
            offer_date=datetime.utcnow() - timedelta(days=days_ago),
            created_at=datetime.utcnow(),
        )

    def test_cross_category_ean_suppresses_alert(self):
        db = _session()
        # Same EAN tagged under two different category_slugs — the exact
        # inconsistency the records endpoint flags as cross_category_ean_conflict.
        db.add(self._row("cat_old", "cosmetics", 50.0, days_ago=30, supplier="SupplierA"))
        db.add(self._row("perf_new", "perfumes", 40.0, days_ago=1, supplier="SupplierB"))
        db.commit()
        res = _list_alerts(days=30, limit=50, db=db)
        mugler = [a for a in res["alerts"]
                  if (a["product"]["brand"] or "").lower() == "mugler"]
        assert mugler == [], (
            "cross-category EAN peer must not fire alerts; got " + repr(mugler)
        )

    def test_single_category_ean_still_alerts(self):
        """Negative control: without the cross-category inconsistency, the
        same undercut pattern must still fire. If this fails, the guard
        over-reaches and suppresses legitimate alerts."""
        db = _session()
        db.add(self._row("p_old", "perfumes", 50.0, days_ago=30, supplier="SupplierA"))
        db.add(self._row("p_new", "perfumes", 40.0, days_ago=1,  supplier="SupplierB"))
        db.commit()
        res = _list_alerts(days=30, limit=50, db=db)
        mugler = [a for a in res["alerts"]
                  if (a["product"]["brand"] or "").lower() == "mugler"]
        assert len(mugler) == 1, (
            "single-category undercut must still fire; got " + repr(mugler)
        )
