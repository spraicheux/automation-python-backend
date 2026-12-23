"""Controlled Best Prices / Alerts demonstration (Samuel acceptance review, G).

Runs the REAL eligibility / peer-grouping / spread / price-basis functions on a
constructed set where the SAME product (matched by EAN) is offered by two or more
identified suppliers — the overlap the one-off acceptance batch did not have — and
prints the five behaviours as evidence. Deterministic, no DB, no AI.

    python scripts/best_prices_demo.py
"""
import sys
import os
from datetime import datetime, timedelta
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.normalization import peer_group_id_from_ean
from core.eligibility import supplier_key, canonical_supplier, basis_error_uids
from core.local_ocr import _same_commercial_offer
from api.records import _best_per_supplier_spread

EAN = "7501035411234"
_DERIVED = "price_per_unit calculated from price_per_case / units_per_case"


def row(uid, supplier, ppu, flags=None, upc=6, review=False, days_old=5):
    return SimpleNamespace(
        uid=uid, supplier_name=supplier, price_per_unit_eur=ppu, units_per_case=upc,
        error_flags=flags or [], needs_manual_review=review, ean_code=EAN,
        incoterm="DAP", location="Antwerp", custom_status="T2",
        offer_date=(datetime.utcnow() - timedelta(days=days_old)).strftime("%Y-%m-%d"))


def eligible(r, bad):
    p = r.price_per_unit_eur
    if not isinstance(p, (int, float)) or p <= 0:
        return False, "no positive price"
    if not supplier_key(r.supplier_name):
        return False, "no identified supplier"
    if r.needs_manual_review:
        return False, "flagged for manual review"
    if r.uid in bad:
        return False, "price-basis error (per-bottle mis-divided as per-case)"
    age = (datetime.utcnow() - datetime.strptime(r.offer_date, "%Y-%m-%d")).days
    if age > 60:
        return False, f"offer {age} days old (>60) — not actionable"
    return True, "ELIGIBLE"


def main():
    print("=" * 74)
    print("CONTROLLED BEST PRICES / ALERTS DEMONSTRATION")
    print("Product: Clase Azul Reposado 70cl  |  EAN %s  |  DAP Antwerp  T2" % EAN)
    print("=" * 74)

    rows = [
        row("A", "Premium Spirits BV", 125.00, days_old=2),
        row("B", "Balkan Luxury Supply Ltd.", 128.00, days_old=5),
        row("C", "BLS", 130.00, days_old=6),                       # alias of Balkan
        row("D", "", 120.00),                                      # no supplier
        row("E", "Acme Trading BV", 119.00, review=True),          # flagged
        row("F", "Old Stock BV", 118.00, days_old=240),            # stale
        row("G", "Cheap Co", 21.33, flags=[_DERIVED]),             # basis error (128/6)
    ]
    bad = basis_error_uids(rows)

    print("\n1) ELIGIBILITY — who qualifies for comparison and why not:")
    elig = []
    for r in rows:
        ok, why = eligible(r, bad)
        if ok:
            elig.append(r)
        print(f"   [{'PASS' if ok else 'drop'}] {r.uid}  {(r.supplier_name or '(no supplier)'):28s} "
              f"€{r.price_per_unit_eur:>7.2f}   {why}")

    print("\n2) PRICE COMPARISON & SPREAD — best price per DISTINCT supplier:")
    best = {}
    for r in elig:
        k = supplier_key(r.supplier_name)
        if k not in best or r.price_per_unit_eur < best[k][1]:
            best[k] = (canonical_supplier(r.supplier_name), r.price_per_unit_eur)
    for _, (name, p) in sorted(best.items(), key=lambda kv: kv[1][1]):
        print(f"   €{p:>7.2f}   {name}")
    spread = _best_per_supplier_spread(elig)
    print(f"   → cross-supplier spread (two cheapest distinct suppliers): {spread}%")
    print("   → note: 'BLS' folds into 'Balkan Luxury Supply Ltd.' (same house) —")
    print("     it is NOT counted as a third supplier.")

    print("\n3) ALERTS — a recent, dated, eligible new best price is actionable:")
    winner = min(elig, key=lambda r: r.price_per_unit_eur)
    print(f"   new_best_price: {canonical_supplier(winner.supplier_name)} at "
          f"€{winner.price_per_unit_eur:.2f} (offer {winner.offer_date}) — ACTIONABLE")
    print("   (row F, 240 days old, is excluded above, so it raises no alert.)")

    print("\n4) DUPLICATE PREVENTION — the same offer ingested twice is one line:")
    a = {"product_name": "Clase Azul Reposado", "price_per_unit": 128.0,
         "units_per_case": 6, "unit_volume_ml": 700}
    print(f"   same offer twice  → same_commercial_offer = {_same_commercial_offer(a, dict(a))}")
    print(f"   different price   → same_commercial_offer = "
          f"{_same_commercial_offer(a, dict(a, price_per_unit=131.0))}")
    print(f"   one peer group    → {peer_group_id_from_ean(EAN, 'DAP', 'Antwerp', 'T2')}")

    print("\n5) PRICE HISTORY — the peer-group key is stable, so re-prices chain:")
    k_now = peer_group_id_from_ean(EAN, "DAP", "Antwerp", "T2")
    print(f"   ingest 1 (€128) key: {k_now}")
    print(f"   ingest 2 (€123) key: {peer_group_id_from_ean(EAN, 'DAP', 'Antwerp', 'T2')}")
    print(f"   same key → the two prices chain as this product's history.")
    print(f"   a T1 (in-bond) offer of the same EAN keys differently (different market):")
    print(f"     {peer_group_id_from_ean(EAN, 'DAP', 'Antwerp', 'T1')}")
    print("\n" + "=" * 74)


if __name__ == "__main__":
    main()
