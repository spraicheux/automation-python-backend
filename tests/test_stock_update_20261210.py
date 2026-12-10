"""Samuel 2026-12-10 — a price-less, reference-less stock update must not leave
the earlier offer live. Two parts:

  1. vocabulary: "the remaining 30 cases are now sold" (and the "all gone /
     the rest have sold" family) now reads as UNAVAILABLE on every reader.
  2. cross-message matching: the update is linked back to the supplier's active
     offer. A confident single match is excluded as sold; anything less certain
     is held for review with its price WITHHELD — never left showing the old
     price.
"""
import pytest

from core import availability as av
from core.stock_update import (is_stock_down_update, product_hint, decide_match,
                                CONFIDENT, UNCERTAIN, NONE)


# ── Part 1: vocabulary ───────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [
    "The remaining 30 cases are now sold.",
    "30 cases now sold",
    "the rest have sold",
    "these are all gone",
    "the lot is now sold",
    "all gone",
])
def test_sold_out_phrasings_are_unavailable(text):
    assert av.classify_availability(text) == av.UNAVAILABLE
    assert is_stock_down_update(text) is True


@pytest.mark.parametrize("text", [
    "Kestrel Wharf Dry Gin 70cl 43%, retail sealed. EXW Rotterdam. 30 cases ready to sell, 6 bottles per case. EUR 17 per bottle.",
    "30 cases available at EUR 17",
    "30 cases sold at EUR 17 per case",
    "500 cases sold last month, 30 available now",
])
def test_active_offer_phrasings_are_not_flagged(text):
    assert av.classify_availability(text) != av.UNAVAILABLE
    assert is_stock_down_update(text) is False


# ── Part 2: cross-message matching ───────────────────────────────────────────
CANDS = [
    {"uid": "u-kestrel", "brand": "Kestrel Wharf", "product_name": "Dry Gin 70cl 43%",
     "quantity_case": 30, "quantity_bottles": None},
    {"uid": "u-bay", "brand": "Bay Lantern", "product_name": "Malt 70cl 46%",
     "quantity_case": 7, "quantity_bottles": None},
]


def test_named_update_matches_one_offer_confidently():
    """"the remaining 30 cases of Kestrel Wharf Dry Gin are now sold" → the one
    Kestrel offer, confidently → excluded as sold."""
    hint = product_hint("The remaining 30 cases of Kestrel Wharf Dry Gin are now sold.")
    decision, matched = decide_match(hint, CANDS)
    assert decision == CONFIDENT
    assert [m["uid"] for m in matched] == ["u-kestrel"]


def test_bare_quantity_only_update_is_uncertain_and_withholds():
    """Samuel's exact case: "The remaining 30 cases are now sold." — no product
    named. Quantity (30 cases) matches exactly one offer, but quantity alone can
    coincide, so it is UNCERTAIN → held for review, price withheld (never a
    confident auto-exclude on quantity alone)."""
    hint = product_hint("The remaining 30 cases are now sold.")
    decision, matched = decide_match(hint, CANDS)
    assert decision == UNCERTAIN
    assert [m["uid"] for m in matched] == ["u-kestrel"]


def test_ambiguous_quantity_flags_all_candidates():
    """Two active offers of 30 cases, no product named → both held for review."""
    cands = CANDS + [{"uid": "u-other", "brand": "Copper Inlet",
                      "product_name": "Whisky 70cl 45%", "quantity_case": 30,
                      "quantity_bottles": None}]
    hint = product_hint("The remaining 30 cases are now sold.")
    decision, matched = decide_match(hint, cands)
    assert decision == UNCERTAIN
    assert {m["uid"] for m in matched} == {"u-kestrel", "u-other"}


def test_no_plausible_match_returns_none():
    """A product we don't carry from this supplier → nothing withheld, surfaced
    for review instead."""
    hint = product_hint("The 12 cases of Highland Peat Whisky are all gone.")
    decision, matched = decide_match(hint, CANDS)
    assert decision == NONE
    assert matched == []
