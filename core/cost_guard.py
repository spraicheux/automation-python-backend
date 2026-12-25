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
import threading
from typing import Optional, Tuple

# Operator must set this truthy to authorise ANY paid AI fallback. Default off.
AUTH_ENV = "AI_FALLBACK_AUTHORISED"
# Process-wide (cross-document) AI budget in USD. 0 / unset = no process cap.
GLOBAL_CAP_ENV = "AI_SPEND_CAP_TOTAL_USD"
_TRUTHY = {"1", "true", "yes", "on", "y"}


class AICostCapExceeded(Exception):
    """Raised by the metering wrapper when a document's AI spend reaches the cap."""

    def __init__(self, spent: float, cap: float):
        self.spent = spent
        self.cap = cap
        super().__init__(f"AI spend cap reached: ${spent:.2f} ≥ ${cap:.2f} — "
                         f"AI fallback halted for this document")


class AIFallbackNotAuthorised(Exception):
    """Raised when the paid AI fallback is attempted without authorisation."""

    def __init__(self):
        super().__init__(
            f"paid AI fallback is NOT authorised (set {AUTH_ENV}=1 to authorise) — "
            f"no AI spend incurred")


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


# ── Authorisation gate ───────────────────────────────────────────────────────
# Samuel review-2 §5: the per-document cap was OFF by default, so an operator who
# forgot to set it had NO protection. The real safe default is that the PAID AI
# fallback is refused unless an operator explicitly authorises it — the
# deterministic structured ($0) and local-OCR ($0) paths are never gated, only
# the paid LLM fallback. Authorisation is per-process (an env flag an operator
# sets), never inferred from a document or caller.
def fallback_authorised() -> bool:
    """True only when an operator has explicitly authorised the paid AI fallback
    via AI_FALLBACK_AUTHORISED. Default: NOT authorised."""
    return str(os.getenv(AUTH_ENV, "")).strip().lower() in _TRUTHY


# ── Process-wide (cross-document) spend accounting ───────────────────────────
# A per-document cap cannot stop N documents processed SIMULTANEOUSLY from
# collectively overspending — each stays under its own cap while the total runs
# away. This shared accumulator bounds the TOTAL across every concurrent
# document. It is thread-safe for the common single-process worker and, when
# Redis is available, uses an atomic counter so separate worker PROCESSES share
# one budget too (Samuel review-2 §5, "simultaneous processing").
_lock = threading.Lock()
_global_spent_usd = 0.0        # ACTUAL cost recorded by finished calls (telemetry)
_global_reserved_usd = 0.0     # estimate RESERVED at admission (the cap mechanism)
_SPENT_KEY = "aicost:global_spent_usd"
_RESERVED_KEY = "aicost:global_reserved_usd"


def global_cap_usd() -> float:
    """Process-wide AI budget in USD (0 / unset = no process cap)."""
    try:
        return float(os.getenv(GLOBAL_CAP_ENV, "0") or 0)
    except (TypeError, ValueError):
        return 0.0


def _redis():
    try:
        from core.redis_client import redis_manager
        if redis_manager.use_redis and redis_manager.client:
            return redis_manager.client
    except Exception:
        return None
    return None


def global_spent_usd() -> float:
    """ACTUAL AI spend recorded across all concurrent documents this run."""
    r = _redis()
    if r is not None:
        try:
            v = r.get(_SPENT_KEY)
            return float(v) if v else 0.0
        except Exception:
            pass
    with _lock:
        return _global_spent_usd


def global_reserved_usd() -> float:
    """Budget currently RESERVED by admitted documents (sum of their estimates)."""
    r = _redis()
    if r is not None:
        try:
            v = r.get(_RESERVED_KEY)
            return float(v) if v else 0.0
        except Exception:
            pass
    with _lock:
        return _global_reserved_usd


def note_spend(usd: float) -> float:
    """Add an incurred AI cost to the process-wide ACTUAL total; return the new
    total. Atomic across processes when Redis is present, thread-safe otherwise.
    This is telemetry — admission is governed by try_reserve()."""
    amt = float(usd or 0.0)
    if amt <= 0:
        return global_spent_usd()
    r = _redis()
    if r is not None:
        try:
            return float(r.incrbyfloat(_SPENT_KEY, amt))
        except Exception:
            pass
    global _global_spent_usd
    with _lock:
        _global_spent_usd += amt
        return _global_spent_usd


def try_reserve(est_usd: float) -> bool:
    """ADMISSION CONTROL for simultaneous processing. Atomically reserve
    `est_usd` from the process-wide budget. Returns True when the reservation
    fits (and the budget is now consumed by it), False when it would exceed the
    cap (reserving nothing). With no process cap set, always True. Being atomic
    (Redis INCRBYFLOAT, else a process lock) this is what makes N concurrent
    documents collectively unable to over-admit, whatever the interleaving."""
    cap = global_cap_usd()
    est = max(0.0, float(est_usd or 0.0))
    if cap <= 0:
        return True
    r = _redis()
    if r is not None:
        try:
            new = float(r.incrbyfloat(_RESERVED_KEY, est))
            if new <= cap + 1e-9:
                return True
            r.incrbyfloat(_RESERVED_KEY, -est)   # roll back — did not fit
            return False
        except Exception:
            pass
    global _global_reserved_usd
    with _lock:
        if _global_reserved_usd + est <= cap + 1e-9:
            _global_reserved_usd += est
            return True
        return False


def reset_global_spend() -> None:
    """Clear the process-wide totals (start of a new run / test isolation)."""
    global _global_spent_usd, _global_reserved_usd
    with _lock:
        _global_spent_usd = 0.0
        _global_reserved_usd = 0.0
    r = _redis()
    if r is not None:
        try:
            r.delete(_SPENT_KEY, _RESERVED_KEY)
        except Exception:
            pass


def global_remaining_usd() -> Optional[float]:
    """USD left in the process-wide budget (cap − reserved), or None when no
    process cap is set."""
    cap = global_cap_usd()
    if cap <= 0:
        return None
    return max(0.0, cap - global_reserved_usd())


# ── The pipeline decision gate ───────────────────────────────────────────────
def authorise_fallback(n_batches: int,
                       model: str = "gpt-4o") -> Tuple[bool, float, str]:
    """Safe-by-default decision for whether a document may use the PAID AI
    fallback. Returns (allowed, estimate_usd, reason). allowed=False means skip
    the AI fallback and flag the document — NO spend is incurred. Checks, in
    order:
      1. AUTHORISATION  — refused unless AI_FALLBACK_AUTHORISED is set;
      2. per-document cap — the estimate must be within AI_SPEND_CAP_USD
         (0 = no per-document cap);
      3. process-wide budget — ATOMICALLY reserve the estimate from
         AI_SPEND_CAP_TOTAL_USD so simultaneous documents cannot collectively
         over-admit (0 = no process cap).
    When allowed, the estimate is reserved against the process-wide budget."""
    est = estimate_usd(n_batches, model)
    if not fallback_authorised():
        return False, est, (f"paid AI fallback not authorised (set {AUTH_ENV}=1); "
                            f"est ${est:.2f} not spent")
    cap = cap_usd()
    if cap > 0 and est > cap:
        return False, est, (f"pre-flight estimate ${est:.2f} exceeds the ${cap:.2f} "
                            f"per-document AI cap")
    if not try_reserve(est):
        gcap = global_cap_usd()
        return False, est, (f"pre-flight estimate ${est:.2f} exceeds the ${gcap:.2f} "
                            f"process-wide AI budget (already reserved "
                            f"${global_reserved_usd():.2f}) — simultaneous processing "
                            f"would overspend")
    return True, est, (f"authorised; est ${est:.2f} reserved within the per-document "
                       f"cap (${cap:.2f}) and the process-wide budget")
