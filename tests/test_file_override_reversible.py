"""Regression tests for the file-level override (Samuel 2026-12-14 pt5 +
2026-12-16 pt5): a confirmed per-file correction must be

  1. IDEMPOTENT — applying the same correction twice changes nothing the
     second time (a per_bottle basis must not re-divide by the pack again), and
  2. REVERSIBLE — the original supplier price is snapshotted and can be
     restored exactly, and a second revert is a no-op.

Each test runs the real api.admin.file_override against an in-memory DB.
"""
import json
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.database import Base
import models.offer_item  # noqa: F401 — registers OfferItemDB on Base
from models.offer_item import OfferItemDB
from api.admin import file_override


def _db():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _assumed_case_row(uid="r1"):
    # A row imported as "Not Found" whose single price column was ASSUMED per
    # case and divided by the pack (Malibu 1 L from the ALCODIS list): the stored
    # per-bottle €1.47 is the mis-divided figure; the column value €8.80 is the
    # real per-bottle price.
    return OfferItemDB(
        uid=uid, job_id="J", source_file_id="F1",
        source_filename="Pricelist_Alcodis_11.2026.xlsx",
        brand="Malibu", product_name="Malibu", supplier_name="Not Found",
        units_per_case=6.0, price_per_case=8.80, price_per_unit=round(8.80 / 6, 4),
        currency="EUR", price_per_case_eur=8.80, price_per_unit_eur=round(8.80 / 6, 4),
        unit_volume_ml=1000.0, alcohol_percent=18.0, sub_category="Liqueur",
        needs_manual_review=True,
        error_flags=json.dumps([
            "price_per_unit calculated from price_per_case / units_per_case",
            "price ambiguous — assumed per case"]))


def test_per_bottle_override_is_idempotent():
    db = _db()
    db.add(_assumed_case_row()); db.commit()
    r1 = file_override(source_file_id="F1", set_basis="per_bottle", apply=True, db=db)
    row = db.get(OfferItemDB, "r1")
    assert r1["rows_touched"] == 1
    assert row.price_per_unit == 8.80 and row.price_per_case == 52.80  # €8.80 × 6
    assert not row.needs_manual_review
    # Second identical apply: the derivation marker is gone, so nothing re-divides.
    r2 = file_override(source_file_id="F1", set_basis="per_bottle", apply=True, db=db)
    row = db.get(OfferItemDB, "r1")
    assert r2["rows_touched"] == 0
    assert row.price_per_unit == 8.80 and row.price_per_case == 52.80


def test_override_is_reversible_and_preserves_original_price():
    db = _db()
    db.add(_assumed_case_row()); db.commit()
    file_override(source_file_id="F1", set_supplier="ALCODIS Valencia",
                  set_basis="per_bottle", apply=True, db=db)
    row = db.get(OfferItemDB, "r1")
    assert row.supplier_name == "ALCODIS Valencia" and row.price_per_unit == 8.80
    assert row.override_backup is not None          # original snapshotted

    rv = file_override(source_file_id="F1", revert=True, apply=True, db=db)
    row = db.get(OfferItemDB, "r1")
    assert rv["rows_restored"] == 1
    # original supplier price restored exactly
    assert row.supplier_name == "Not Found"
    assert row.price_per_unit == round(8.80 / 6, 4) and row.price_per_case == 8.80
    assert row.needs_manual_review is True
    assert row.override_backup is None              # snapshot cleared

    # A second revert finds no snapshot → no-op.
    rv2 = file_override(source_file_id="F1", revert=True, apply=True, db=db)
    assert rv2["rows_restored"] == 0


def test_revert_dry_run_writes_nothing():
    db = _db()
    db.add(_assumed_case_row()); db.commit()
    file_override(source_file_id="F1", set_basis="per_bottle", apply=True, db=db)
    # dry-run revert: reports what WOULD be restored, changes nothing
    rv = file_override(source_file_id="F1", revert=True, apply=False, db=db)
    row = db.get(OfferItemDB, "r1")
    assert rv["rows_restored"] == 1          # would restore 1
    assert row.price_per_unit == 8.80        # but not yet applied
    assert row.override_backup is not None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("\nall file-override regression tests passed")
