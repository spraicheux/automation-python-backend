"""recon131 (Samuel 2026-12-16) — alert eligibility consistency with Best Prices.

Samuel's independent recon129 testing found two inconsistencies between Best
Prices and Alerts:

  1. Competitive alerts fired between two NAMES of the same supplier (BLS vs
     "Balkan Luxury Supply Ltd."). Best Prices folds known aliases to one
     identity; Alerts compared raw names.
  2. A per-bottle price mis-divided as a case price (the Clase Azul €20.17 class)
     was excluded from Best Prices by the basis guard, but could still ANNOUNCE
     or anchor an alert because Alerts never applied that guard.

Both rules now live in core/eligibility.py and are imported by api/records.py AND
api/alerts.py, so the SAME definition decides supplier identity and price-basis
eligibility on every surface. These tests run the real `list_alerts` against an
in-memory SQLite DB (no network, no production).
"""
import os
import sys
import json
import pathlib
from datetime import datetime, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "x")

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from core.database import Base  # noqa: E402
from models.offer_item import OfferItemDB  # noqa: E402
from models.source_file import SourceFileDB  # noqa: E402 (registers FK target table)
from api.alerts import list_alerts  # noqa: E402

_ = SourceFileDB


def _session():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _row(db, uid, supplier, price_eur, days_ago, *, upc=6, flags=None, commit=True):
    """One spirits offer. flags -> error_flags JSON string (list of strings)."""
    db.add(OfferItemDB(
        uid=uid, job_id="t", brand="Clase Azul", product_name="Reposado",
        unit_volume_ml=700, units_per_case=upc, incoterm="EXW", location="Rotterdam",
        price_per_unit_eur=price_eur, price_per_unit=price_eur, currency="EUR",
        supplier_name=supplier,
        error_flags=json.dumps(flags) if flags else None,
        offer_date=datetime.utcnow() - timedelta(days=days_ago),
        created_at=datetime.utcnow(),
    ))
    if commit:
        db.commit()


_DERIVED = "price_per_unit calculated from price_per_case / units_per_case"


class TestSameSupplierAliasNoFalseAlert:
    """Fix 1: an alias of an existing supplier is not a NEW competitive supplier."""

    def test_alias_within_5pct_does_not_fire_competitive(self):
        db = _session()
        # Prior best from "BLS"; a newer, slightly-higher (within 5%, not a new
        # low) offer from the SAME house under its full name. Raw-name logic would
        # call this a brand-new competitive supplier; canonicalisation must not.
        _row(db, "prior_bls", "BLS", 100.0, days_ago=10)
        _row(db, "latest_balkan", "Balkan Luxury Supply Ltd.", 101.0, days_ago=1)
        res = list_alerts(days=60, limit=50, db=db)
        assert res["count"] == 0, (
            "an alias of an existing supplier must not fire a competitive alert; "
            f"got {res['alerts']}"
        )

    def test_genuinely_new_supplier_still_fires(self):
        # Negative control: a REAL different supplier within 5% still fires, so
        # the alias fold is what suppressed the case above (not an over-reach).
        db = _session()
        _row(db, "prior_bls", "BLS", 100.0, days_ago=10)
        _row(db, "latest_other", "Totally Different Trading", 101.0, days_ago=1)
        res = list_alerts(days=60, limit=50, db=db)
        assert any(a["type"] == "competitive_supplier" for a in res["alerts"]), (
            "a genuinely new competitive supplier must still fire; "
            f"got {res['alerts']}"
        )


class TestBasisErrorExcludedFromAlerts:
    """Fix 2: a mis-divided per-bottle price (basis error) cannot drive an alert."""

    def test_basis_error_latest_does_not_announce_false_new_low(self):
        db = _session()
        # Prior real price €128/bottle. Latest "€20.17" is a per-bottle price
        # mis-divided from a case price (DERIVED flag, upc=6, ~1/6 of €128): it
        # must NOT announce a new best — exactly as Best Prices excludes it.
        _row(db, "prior_real", "Supplier A", 128.0, days_ago=10)
        _row(db, "latest_bad", "Supplier B", 20.17, days_ago=1, flags=[_DERIVED])
        res = list_alerts(days=60, limit=50, db=db)
        assert res["count"] == 0, (
            "a basis-error (mis-divided) low must not fire a new-best alert; "
            f"got {res['alerts']}"
        )

    def test_real_low_still_fires(self):
        # Negative control: a genuine undercut (no basis error) still fires.
        db = _session()
        _row(db, "prior_real", "Supplier A", 128.0, days_ago=10)
        _row(db, "latest_real", "Supplier B", 118.0, days_ago=1)
        res = list_alerts(days=60, limit=50, db=db)
        assert any(a["type"] == "new_best_price" for a in res["alerts"]), (
            "a genuine new low must still fire; " f"got {res['alerts']}"
        )

    def test_basis_error_prior_does_not_anchor(self):
        db = _session()
        # A basis-error €20.17 prior must not become the "previous best" that a
        # real €118 offer is measured against (it would wrongly look like a +485%
        # rise instead of a genuine new low vs the real €128 peer).
        _row(db, "prior_real", "Supplier A", 128.0, days_ago=12)
        _row(db, "prior_bad", "Supplier B", 20.17, days_ago=8, flags=[_DERIVED])
        _row(db, "latest_real", "Supplier C", 118.0, days_ago=1)
        res = list_alerts(days=60, limit=50, db=db)
        fired = [a for a in res["alerts"] if a["current"]["uid"] == "latest_real"]
        assert fired, f"a real new low should fire; got {res['alerts']}"
        # previous_best must be the real €128 peer, never the €20.17 basis error.
        assert fired[0]["previous_best"]["uid"] == "prior_real", fired[0]["previous_best"]


class TestRulesAreCentralised:
    """Best Prices and Alerts must use the SAME rule objects (one source)."""

    def test_same_basis_guard_and_supplier_fold(self):
        import api.records as records
        import api.alerts as alerts
        import core.eligibility as elig
        assert records._basis_error_uids is elig.basis_error_uids
        assert alerts._basis_error_uids is elig.basis_error_uids
        assert records._canonical_supplier is elig.canonical_supplier
        # BLS folds to the Balkan identity on every surface.
        assert elig.supplier_key("BLS") == elig.supplier_key("Balkan Luxury Supply Ltd.")
