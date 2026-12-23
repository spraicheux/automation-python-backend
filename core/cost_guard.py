"""core/cost_guard.py — AI spend guardrail (Samuel acceptance review, workstream F).

Samuel's §5: "a single unrecognised spreadsheet should never be able to consume the
budget silently." One file (PRICELISTOFFERS) cost USD 8.53 on the AI path before the
test's manual cap stopped it. This productises two controls:

  * PRE-FLIGHT estimate — before any AI fallback runs on a document, estimate its
    cost from the number of AI batches and SURFACE it. If the estimate exceeds the
    per-document cap, the AI fallback is skipped and the document is flagged for a
    manual decision instead of spending.
  * IN-FLIGHT hard cap — a backstop at the single metering choke point
    (openai_client._metered_chat_create): once a document's accumulated AI cost
    reaches the cap, the next call is refused (AICostCapExceeded) so spend can never
    run past the cap.

The cap is OFF by default (AI_SPEND_CAP_USD unset/0) so existing behaviour is
unchanged; set AI_SPEND_CAP_USD to enforce it (e.g. 1.00 per document).
"""
from __future__ import annotations

import os
from typing import Tuple


class AICostCapExceeded(Exception):
    """Raised by the metering wrapper when a document's AI spend reaches the cap."""

    def __init__(self, spent: float, cap: float):
        self.spent = spent
        self.cap = cap
        super().__init__(f"AI spend cap reached: ${spent:.2f} ≥ ${cap:.2f} — "
                         f"AI fallback halted for this document")


def cap_usd() -> float:
    """The per-document AI spend cap in USD (0 / unset = no cap)."""
    try:
        return float(os.getenv("AI_SPEND_CAP_USD", "0") or 0)
    except (TypeError, ValueError):
        return 0.0


# Conservative per-batch token estimate for gpt-4o (overestimates slightly so the
# pre-flight figure is an upper bound, not an optimistic one). Tunable by env.
_EST_IN_TOKENS = int(os.getenv("AI_EST_IN_TOKENS_PER_BATCH", "2200") or 2200)
_EST_OUT_TOKENS = int(os.getenv("AI_EST_OUT_TOKENS_PER_BATCH", "1900") or 1900)


def estimate_usd(n_batches: int, model: str = "gpt-4o") -> float:
    """Upper-bound AI cost estimate for a document, from its number of AI batches."""
    from core.openai_client import _PRICE_PER_M
    pin, pout = _PRICE_PER_M.get(model, _PRICE_PER_M["gpt-4o"])
    per_batch = _EST_IN_TOKENS / 1_000_000 * pin + _EST_OUT_TOKENS / 1_000_000 * pout
    return round(max(0, int(n_batches)) * per_batch, 4)


def preflight(n_batches: int, model: str = "gpt-4o") -> Tuple[bool, float, float, str]:
    """Return (allowed, estimate_usd, cap_usd, reason). allowed=False means the AI
    fallback must be skipped for this document (its estimate exceeds the cap)."""
    cap = cap_usd()
    est = estimate_usd(n_batches, model)
    if cap <= 0:
        return True, est, 0.0, f"no AI spend cap configured (est ${est:.2f})"
    if est > cap:
        return False, est, cap, (f"pre-flight estimate ${est:.2f} exceeds the "
                                 f"${cap:.2f} per-document AI cap")
    return True, est, cap, f"within the ${cap:.2f} cap (est ${est:.2f})"
