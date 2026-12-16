"""core/eligibility.py — commercial-eligibility rules shared across the app.

Samuel recon131 (2026-12-16): "Centralisation of commercial validation rules."
Until now the supplier-identity fold and the price-basis guard lived only inside
api/records.py (Best Prices). api/alerts.py therefore compared RAW supplier names
and skipped the basis guard, which produced exactly the two inconsistencies
Samuel reported from his recon129 testing:

  • a BLS-vs-"Balkan Luxury Supply Ltd." pairing fired a false "new competitive
    supplier" alert even though Best Prices treats them as one house; and
  • a per-bottle price mis-divided as a case price (the Clase Azul €20.17 class)
    was excluded from Best Prices but could still anchor or announce an alert.

Best Prices, Alerts and benchmarks now import the SAME functions from here, so a
single definition decides supplier identity and price-basis eligibility
everywhere. Adding a new rule in one place updates every surface at once.
"""
import json as _json

# ── Supplier identity ────────────────────────────────────────────────────────
# One seller quoting under two names inflated the "cross-supplier" comparison —
# "BLS" and "Balkan Luxury Supply Ltd." are the same house (53 of BLS's 54 EANs
# are also Balkan's). We collapse KNOWN aliases to one canonical identity for the
# supplier COUNT (the 2+-supplier comparison gate), the displayed best_supplier,
# and the alerts' same-supplier / new-supplier comparisons — without touching
# peer grouping or the stored rows. Only evidence-backed merges (shared EANs) are
# listed; name-only look-alikes (FBC Trades / FBC Trades India, Elixe Market /
# Elixemarket — no shared EANs) stay separate until Samuel confirms them.
SUPPLIER_ALIASES = {
    "bls": "Balkan Luxury Supply Ltd.",
    "balkan luxury supply ltd.": "Balkan Luxury Supply Ltd.",
    "balkan luxury supply ltd": "Balkan Luxury Supply Ltd.",
}


def canonical_supplier(name):
    """Fold a supplier label to its canonical identity for counting/display.
    Unknown names pass through unchanged (trimmed)."""
    s = (name or "").strip()
    return SUPPLIER_ALIASES.get(s.lower(), s)


def supplier_key(name):
    """Case-folded canonical key for deciding whether two supplier labels are the
    SAME identity. Empty string for a missing name (callers already special-case
    empty/unidentified suppliers)."""
    return canonical_supplier(name).strip().lower()


# ── Price-basis guard ────────────────────────────────────────────────────────
# recon126/127 (Samuel pt1): the extractor defaults an UNLABELLED price to
# per-case and derives a per-bottle price by dividing by the pack (error flag
# "price_per_unit calculated from price_per_case / units_per_case"). When the
# source figure was really a per-BOTTLE price mislabelled as a case price, that
# division understates the unit price by exactly the pack factor — Clase Azul
# Reposado quoted "€121" (a bottle price) became €121/6 = €20.17 and won the
# headline while the SAME SKU sat at ~€128 elsewhere. We detect this WITHOUT any
# fixed price threshold or bottle-size gate: a DERIVED per-unit that is ~1/pack
# of what the same SKU costs from OTHER suppliers is a basis error. It needs peer
# context, so callers pass a peer/SKU group of rows.
DERIVED_PRICE_FLAG = "calculated from price_per_case"


def row_flags(row) -> list:
    """error_flags is a JSON-string column; return it as a list of strings."""
    ef = getattr(row, "error_flags", None)
    if isinstance(ef, str):
        try:
            ef = _json.loads(ef)
        except (ValueError, TypeError):
            return []
    return [f for f in (ef or []) if isinstance(f, str)]


def basis_error_uids(pg_rows) -> set:
    """UIDs in one peer/SKU group whose DERIVED per-unit price is ~1/pack of the
    group consensus — a per-bottle price mis-divided as if per-case. Returns an
    empty set when there is no peer to compare against (len < 2)."""
    priced = [r for r in pg_rows
              if isinstance(getattr(r, "price_per_unit_eur", None), (int, float))
              and r.price_per_unit_eur > 0]
    if len(priced) < 2:
        return set()
    suspects = set()
    for r in priced:
        try:
            upc = float(r.units_per_case) if r.units_per_case is not None else None
        except (TypeError, ValueError):
            upc = None
        if not upc or upc <= 1:
            continue
        if not any(DERIVED_PRICE_FLAG in f for f in row_flags(r)):
            continue
        others = sorted(p.price_per_unit_eur for p in priced if p is not r)
        if not others:
            continue
        n = len(others)
        omed = (others[n // 2] if n % 2
                else (others[n // 2 - 1] + others[n // 2]) / 2.0)
        ratio = omed / r.price_per_unit_eur if r.price_per_unit_eur else 0
        # ratio ≈ pack size ⇒ this row's "case price" was really a bottle price.
        if abs(ratio - upc) <= max(0.5, upc * 0.15):
            suspects.add(r.uid)
    return suspects
