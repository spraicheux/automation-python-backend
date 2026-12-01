"""Regression tests for Samuel's recon86 round — two linked defects in the
commercial-decision surfaces, locked by driving the application's OWN endpoints
(get_best_prices / get_benchmarks / list_alerts) over an in-memory book:

  1. UNRESOLVED SELLER IS NOT QUOTABLE. A row whose supplier could not be
     identified ("Not Found") must never set a Best Price, count toward the
     2+-supplier comparison gate, or anchor a benchmark low / price alert. This
     is enforced at READ time, so it heals rows already stored before supplier
     resolution existed — no reprocessing. (Moor: the NW_obN.txt "Not Found" €12
     row was the only unflagged row and so became the live best price.)

  2. CROSS-SUPPLIER MERGE BY NORMALISED IDENTITY. Best Prices used to gate
     "2+ suppliers" in SQL on the RAW product name + brand + free-form category,
     so two suppliers who spelled one product differently never met. It now
     gates on the normalised sku_identity roll-up (the same identity benchmarks
     use), so Ashmere 'Rowan' / 'Ferry Whisky 700 ml 46%' (category NULL) and
     Northwick 'Rowan Ferry' / 'Whisky' (category 'Spirits') reconcile and show
     BOTH suppliers under each delivery leg.

Products/wording here are distinct from the live test files.
"""
import asyncio
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from models.offer_item import Base, OfferItemDB
import models.source_file, models.price_event, models.raw_blob  # noqa: F401  (resolve FKs)
from api.records import get_best_prices, get_benchmarks
from api.alerts import list_alerts

_OFFER_DATE = datetime(2026, 11, 26)


def _book(rows):
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    s = sessionmaker(bind=eng)()
    for i, kw in enumerate(rows, 1):
        d = dict(uid=f"u{i:03d}", job_id="jobtest", currency="EUR",
                 offer_date=_OFFER_DATE, created_at=datetime.utcnow(),
                 needs_manual_review=False, valid_until="2026-12-31")
        d.update(kw)
        d.setdefault("price_per_unit", d.get("price_per_unit_eur"))
        s.add(OfferItemDB(**d))
    s.commit()
    return s


def _bp(s):
    return asyncio.run(get_best_prices(skip=0, limit=50, search=None, category=None,
                                       sub_category=None, category_slug=None, db=s))


# A product one supplier spells with size/ABV in the name and the other splits
# brand/name differently, with the free-form category null on one side.
_HARBOR = dict(category_slug="wines_spirits", unit_volume_ml=330,
               units_per_case=24, alcohol_percent=4.5)


def test_two_suppliers_merge_despite_name_and_brand_split():
    s = _book([
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=8.0, **_HARBOR),
        dict(supplier_name="Fen Drinks BV", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="EXW", location="Breda", price_per_unit_eur=7.0, **_HARBOR),
    ])
    groups = _bp(s)["groups"]
    assert len(groups) == 1, "the two spellings must roll up into ONE comparable group"
    g = groups[0]
    assert g["supplier_count"] == 2
    peer = g["peers"][0]
    sellers = {o["supplier_name"] for o in peer["offers"]}
    assert sellers == {"Dockside BV", "Fen Drinks BV"}, f"both suppliers expected, got {sellers}"
    assert peer["best_supplier"] == "Fen Drinks BV" and abs(peer["best_price_eur"] - 7.0) < 1e-6


def test_two_delivery_legs_each_show_both_suppliers():
    s = _book([
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=8.0, **_HARBOR),
        dict(supplier_name="Fen Drinks BV", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="EXW", location="Breda", price_per_unit_eur=7.0, **_HARBOR),
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="DAP", location="Lille", price_per_unit_eur=9.0, **_HARBOR),
        dict(supplier_name="Fen Drinks BV", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="DAP", location="Lille", price_per_unit_eur=8.5, **_HARBOR),
    ])
    g = _bp(s)["groups"][0]
    by_leg = {(p["incoterm"], p["location"]): p for p in g["peers"]}
    assert set(by_leg) == {("EXW", "Breda"), ("DAP", "Lille")}
    for leg, peer in by_leg.items():
        sellers = {o["supplier_name"] for o in peer["offers"]}
        assert sellers == {"Dockside BV", "Fen Drinks BV"}, f"{leg}: both suppliers expected"


def test_unresolved_seller_never_becomes_best():
    # Two real sellers + a stray 'Not Found' row at the lowest price: the best
    # must be the cheapest IDENTIFIED seller, never 'Not Found'.
    s = _book([
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=8.0, **_HARBOR),
        dict(supplier_name="Fen Drinks BV", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="EXW", location="Breda", price_per_unit_eur=7.5, **_HARBOR),
        dict(supplier_name="Not Found", brand="Harbor", product_name="Anchor Pilsner",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=6.0, **_HARBOR),
    ])
    g = _bp(s)["groups"][0]
    peer = g["peers"][0]
    assert peer["best_supplier"] == "Fen Drinks BV"
    assert abs(peer["best_price_eur"] - 7.5) < 1e-6, "the €6 'Not Found' row must not be best"
    assert g["supplier_count"] == 2, "'Not Found' must not inflate the supplier count"


def test_single_real_supplier_drops_out():
    # One real seller + one 'Not Found' row is NOT a two-supplier comparison.
    s = _book([
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=8.0, **_HARBOR),
        dict(supplier_name="Not Found", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="EXW", location="Breda", price_per_unit_eur=6.0, **_HARBOR),
    ])
    assert _bp(s)["groups"] == [], "a lone real supplier must not appear in Best Prices"


def test_benchmark_excludes_unresolved_and_review():
    # Low/avg/samples must rest only on identified, non-review rows.
    s = _book([
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=8.0, **_HARBOR),
        dict(supplier_name="Fen Drinks BV", brand="Harbor Anchor", product_name="Pilsner",
             category="Beer", incoterm="EXW", location="Breda", price_per_unit_eur=9.0,
             needs_manual_review=True, **_HARBOR),
        dict(supplier_name="Not Found", brand="Harbor", product_name="Anchor Pilsner",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=6.0, **_HARBOR),
    ])
    bm = get_benchmarks(window="ALL", as_of=None, db=s)
    bm = asyncio.run(bm) if asyncio.iscoroutine(bm) else bm
    peers = bm["peers"] if isinstance(bm, dict) and "peers" in bm else bm
    harbor = [v for k, v in peers.items() if "harbor" in k]
    assert harbor, "a Harbor peer should exist"
    for v in harbor:
        assert abs(v["low_eur"] - 8.0) < 1e-6, f"low must be the €8 identified row, got €{v['low_eur']}"
        assert v["samples"] == 1, f"only the one identified non-review row counts, got {v['samples']}"


def test_alert_never_anchors_on_unresolved_seller():
    s = _book([
        dict(supplier_name="Not Found", brand="Harbor", product_name="Anchor Pilsner",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=10.0,
             offer_date=datetime(2026, 11, 20), **_HARBOR),
        dict(supplier_name="Dockside BV", brand="Harbor", product_name="Anchor Pilsner 330 ml 4.5%",
             category=None, incoterm="EXW", location="Breda", price_per_unit_eur=6.0,
             offer_date=datetime(2026, 11, 26), **_HARBOR),
    ])
    al = list_alerts(days=60, limit=100, db=s)
    al_list = al.get("alerts") if isinstance(al, dict) else al
    for a in (al_list or []):
        assert (a.get("current", {}) or {}).get("supplier") not in (None, "Not Found")
        assert (a.get("previous_best", {}) or {}).get("supplier") not in (None, "Not Found")
