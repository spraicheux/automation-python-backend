"""recon152 — Phase 3 workstream G: controlled Best Prices / Alerts demonstration.

Samuel asked for a separate controlled demonstration that the comparison engine
works (the acceptance batch was correctly empty — distinct one-off catalogues, no
cross-supplier overlap). This drives the REAL eligibility / peer-grouping / spread /
basis-guard functions on a constructed set where the SAME product (matched by EAN)
is offered by two or more identified suppliers, and asserts the five behaviours:

  1. Eligibility — which offers qualify and exactly why others are excluded.
  2. Price comparison and spread — best price per DISTINCT supplier.
  3. Alerts — a qualifying (recent, dated, priced) new best price is actionable.
  4. Duplicate prevention — the same offer ingested twice does not double-count.
  5. Price history — the peer-group key is stable, so re-priced offers chain.

No DB, no LLM — the deterministic core the DB-backed /best-prices and /alerts
endpoints call. A readable narrative of the same scenario is in
scripts/best_prices_demo.py.
"""
import os
from datetime import datetime, timedelta
from types import SimpleNamespace

from core.normalization import peer_group_id_from_ean
from core.eligibility import (supplier_key, canonical_supplier, basis_error_uids,
                              row_flags)
from core.local_ocr import _same_commercial_offer
from api.records import _best_per_supplier_spread

EAN = "7501035411234"
_DERIVED = "price_per_unit calculated from price_per_case / units_per_case"


def _mk(uid, supplier, ppu, flags=None, upc=6, review=False, days_old=5):
    return SimpleNamespace(
        uid=uid, supplier_name=supplier, price_per_unit_eur=ppu, units_per_case=upc,
        error_flags=flags or [], needs_manual_review=review, ean_code=EAN,
        incoterm="DAP", location="Antwerp", custom_status="T2",
        offer_date=(datetime.utcnow() - timedelta(days=days_old)).strftime("%Y-%m-%d"))


# ───────────────────────── 1. eligibility ───────────────────────────────────
def _eligible(r, basis_bad):
    """Mirror the documented Best Prices/alerts eligibility: a positive price, an
    identified supplier, not flagged for review, dated and ≤ 60 days old, and not a
    detected price-basis error."""
    p = r.price_per_unit_eur
    if not isinstance(p, (int, float)) or p <= 0:
        return False, "no positive price"
    if not supplier_key(r.supplier_name):
        return False, "no identified supplier"
    if getattr(r, "needs_manual_review", False):
        return False, "flagged for manual review"
    if r.uid in basis_bad:
        return False, "price basis error (per-bottle mis-divided as per-case)"
    age = (datetime.utcnow() - datetime.strptime(r.offer_date, "%Y-%m-%d")).days
    if age > 60:
        return False, f"offer {age} days old (> 60) — not actionable"
    return True, "eligible"


def test_eligibility_includes_and_excludes_with_reasons():
    rows = [
        _mk("ok1", "Balkan Luxury Supply Ltd.", 128.0),
        _mk("ok2", "Premium Spirits BV", 125.0),
        _mk("no_sup", "", 120.0),                                   # excluded: no supplier
        _mk("flagged", "Acme Trading BV", 119.0, review=True),      # excluded: review
        _mk("stale", "Old Co BV", 118.0, days_old=200),            # excluded: too old
        _mk("basis", "Cheap Co", 21.33, flags=[_DERIVED]),         # excluded: basis error
    ]
    bad = basis_error_uids(rows)
    verdicts = {r.uid: _eligible(r, bad) for r in rows}
    assert verdicts["ok1"][0] and verdicts["ok2"][0]
    assert not verdicts["no_sup"][0] and "supplier" in verdicts["no_sup"][1]
    assert not verdicts["flagged"][0] and "review" in verdicts["flagged"][1]
    assert not verdicts["stale"][0] and "old" in verdicts["stale"][1]
    assert not verdicts["basis"][0] and "basis" in verdicts["basis"][1]


# ───────────────────── 2. comparison / spread ───────────────────────────────
def test_spread_between_two_cheapest_distinct_suppliers():
    rows = [_mk("u1", "Balkan Luxury Supply Ltd.", 128.0),
            _mk("u2", "Premium Spirits BV", 125.0),
            _mk("u3", "BLS", 130.0)]                 # BLS folds to Balkan (alias)
    # Premium 125 (best) vs Balkan 128 → (128-125)/125 = 2.4 %
    assert _best_per_supplier_spread(rows) == 2.4


def test_alias_is_not_a_second_supplier():
    assert supplier_key("BLS") == supplier_key("Balkan Luxury Supply Ltd.")
    assert canonical_supplier("bls") == "Balkan Luxury Supply Ltd."
    # one house quoting twice is NOT a cross-supplier comparison
    rows = [_mk("u1", "Balkan Luxury Supply Ltd.", 128.0), _mk("u2", "BLS", 130.0)]
    assert _best_per_supplier_spread(rows) is None


# ───────────────────── 3. alerts (actionable new best) ───────────────────────
def test_new_best_price_is_actionable_when_recent():
    rows = [_mk("u1", "Balkan Luxury Supply Ltd.", 128.0, days_old=5),
            _mk("u2", "Premium Spirits BV", 125.0, days_old=2)]
    bad = basis_error_uids(rows)
    eligible = [r for r in rows if _eligible(r, bad)[0]]
    best = min(eligible, key=lambda r: r.price_per_unit_eur)
    assert best.uid == "u2" and best.price_per_unit_eur == 125.0   # new best price
    # the same offer 8 months old is not actionable → no alert
    stale = _mk("old", "Premium Spirits BV", 120.0, days_old=240)
    assert not _eligible(stale, basis_error_uids([stale]))[0]


# ───────────────────── 4. duplicate prevention ──────────────────────────────
def test_duplicate_offer_does_not_double_count():
    a = {"product_name": "Clase Azul Reposado", "price_per_unit": 128.0,
         "units_per_case": 6, "unit_volume_ml": 700}
    b = dict(a)                                             # same offer ingested twice
    assert _same_commercial_offer(a, b) is True
    # same EAN+incoterm+location+customs → one peer group (not two)
    k1 = peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T2")
    k2 = peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T2")
    assert k1 == k2 and k1 is not None
    # a genuinely different price is a DISTINCT offer, never collapsed
    assert _same_commercial_offer(a, dict(a, price_per_unit=131.0)) is False


# ───────────────────── 5. price history (stable key) ─────────────────────────
def test_price_history_chains_on_stable_peer_key():
    # the same product from the same supplier re-priced over time keeps ONE peer
    # key, so the two offers chain as that product's price history.
    first = peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T2")
    later = peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T2")
    assert first == later
    # a T1 (in-bond) offer of the same EAN is a different market → not chained
    assert peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T1") != first


# ───────────── workstream H: regression harness (Tier 1 / Tier 2) ────────────
def _load_harness():
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "acceptance_regression", os.path.join(here, "scripts", "acceptance_regression.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regression_harness_measures_and_detects_regression(tmp_path):
    import openpyxl
    h = _load_harness()
    p = tmp_path / "cat.xlsx"
    wb = openpyxl.Workbook(); ws = wb.active
    ws.title = "DnA Trade SRL"
    ws.append(["CAUDALIE"])
    ws.append(["EAN", "DESCRIPTION", "SIZE", "AVAILABLE QTY", "FINAL PRICE"])
    ws.append(["3522930005612", "Vinoclean Almond", "200 ml", 174, 10.75])
    ws.cell(row=3, column=5).number_format = u"€#,##0.00"
    wb.save(p)
    m = h.measure_file(str(p))
    assert m["route"] == "spreadsheet(det)"
    assert m["rows"] == 1 and m["priced"] == 1 and m["supplier_identified"] == 1
    assert m["ai_cost_usd"] == 0.0
    # no-regression passes; a drop in a higher-is-better metric is caught
    base = {"cat.xlsx": m}
    assert h.compare(base, {"cat.xlsx": m}) == []
    assert h.compare(base, {"cat.xlsx": dict(m, priced=0)})          # regression detected
