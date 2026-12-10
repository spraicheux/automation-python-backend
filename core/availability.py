"""Shared availability vocabulary + 3-state classifier (Samuel 2026-12-07).

A single source of truth for "is this line sellable?" so EVERY reader — the
deterministic Excel path (core/xlsx_structured.py) and the text / LLM-fallback
path (core/offer_reconcile.py) — flags the same wording the same way (the
Excel-parity rule). Samuel asked that availability detection work across the
full range of real-world phrasings ("fully allocated", "already committed",
"on hold", "no free stock", …) AND that the system distinguish three states:

  • UNAVAILABLE              — no sellable stock for a new order. Reserved in
                               full / sold out / fully allocated / already
                               committed / on hold / no free stock. The row is
                               excluded from active comparisons, its quantity
                               cleared, its price retained for reference.
  • PARTIAL                  — only PART of the lot is free ("partially
                               reserved", "40 of 95 cases sold", "balance of 12
                               available"). Kept visible, flagged for review;
                               the available figure (when stated) is surfaced in
                               the note. We never invent the free quantity.
  • SUBJECT_TO_CONFIRMATION  — availability is genuinely not yet firm for THIS
                               line ("availability subject to confirmation",
                               "stock TBC", "please confirm availability").
                               Kept with its price/quantity, flagged, excluded
                               from active comparison until confirmed.

Deliberately NOT treated as subject-to-confirmation: the standing boilerplate
"subject to unsold", "subject to prior sale", "subject to availability". Those
are the normal "offer stands while stock lasts" caveat present on almost every
circular (e.g. Northbridge NQ1201's header "Subject to unsold"); flagging every
row for them would bury the real signals. Only wording that ties *confirmation*
to the stock/availability of the line fires SUBJECT_TO_CONFIRMATION.

Precedence when a line matches more than one family: UNAVAILABLE > PARTIAL >
SUBJECT_TO_CONFIRMATION (a sold-out line that also says "confirm availability"
is simply unavailable).
"""
from __future__ import annotations

import re
from typing import Optional

UNAVAILABLE = "unavailable"
PARTIAL = "partial"
SUBJECT_TO_CONFIRMATION = "subject_to_confirmation"

# Units that can carry a "N <unit> sold / available" count.
_UNIT = r"(?:cases?|cs|bottles?|btls?|units?|pcs|pieces?|bars?|sets?|cartons?)"

# ── UNAVAILABLE — no sellable stock. Superset of the two historical detectors
# (offer_reconcile._NO_STOCK_RE + the xlsx inline regex) UNION the new synonyms
# Samuel asked for, so neither path can regress and both gain full coverage. ──
UNAVAILABLE_RE = re.compile(
    # reserved
    r"reserved\s+in\s+full|fully\s+reserved|reserved\b[^.]*\bno\s+stock"
    r"|reserved\s+for\s+another|entire\s+parcel\s+reserved"
    # allocated / committed / promised (Samuel 2026-12-07: "fully allocated",
    # "already committed")
    r"|fully\s+allocated|allocated\s+in\s+full|already\s+allocated"
    r"|allocated\s+to\s+(?:another|a\s+customer|a\s+buyer)"
    r"|fully\s+committed|already\s+committed|committed\s+in\s+full"
    r"|committed\s+to\s+(?:another|a\s+customer|a\s+buyer)"
    # all N <unit> committed / reserved / allocated / spoken for (Samuel
    # 2026-12-09 FB1207 W02 "54 cs … every case is on a confirmed load").
    r"|all\s+\d[\d,]*\s+" + _UNIT + r"\s+(?:are\s+)?(?:committed|reserved|allocated|spoken\s+for)"
    # entire lot / parcel under an earlier or prior sale; dispatch holds
    # shipping instructions for the whole lot (HL1207 E04).
    r"|(?:entire|whole)\s+lot\s+(?:is\s+)?under\s+an?\s+(?:earlier|prior|existing|previous)\s+sale"
    r"|under\s+an?\s+(?:earlier|prior|existing|previous)\s+sale"
    r"|shipping\s+instructions\s+for\s+the\s+(?:entire|whole)\s+lot"
    # on a confirmed load for another/earlier buyer; nothing can be booked
    # (FB1207 W02).
    r"|on\s+a\s+confirmed\s+load|confirmed\s+load\s+for\s+an?(?:other|\s+earlier)"
    r"|nothing\s+can\s+be\s+booked|can(?:no|')?t\s+be\s+booked|cannot\s+be\s+booked"
    # allocation / lot / parcel subsequently withdrawn by the seller (HL1207 E08).
    r"|(?:allocation|lot|parcel|stock|balance)\s+(?:subsequently\s+|since\s+)?withdrawn"
    r"|withdrawn\s+by\s+(?:the\s+)?(?:seller|supplier)|subsequently\s+withdrawn"
    r"|earmarked|spoken\s+for|pre[-\s]?sold"
    # on hold / held
    r"|\bon\s+hold\b|held\s+for\s+(?:another|a\s+customer|a\s+buyer)|being\s+held"
    # no stock / no free stock
    r"|no\s+stock\s+(?:available|left|remaining|offered)(?:\s+for\s+new\s+orders)?"
    r"|no\s+free\s+stock|none\s+(?:are\s+)?free|not\s+for\s+sale"
    r"|unavailable\s+for\s+(?:sale|new\s+orders)|not\s+available\s+for\s+new\s+orders"
    r"|nothing\s+(?:left|available)\s+to\s+(?:offer|sell)|\bnothing\s+available\b"
    r"|\b0\s+available\b|\bzero\s+available\b"
    # sold out
    r"|sold\s*out|all\s+sold\b|all\s+\d[\d,]*\s+" + _UNIT + r"\s+sold"
    r"|out\s+of\s+stock|no\s+longer\s+available|discontinued"
    # "now sold" / "the remaining|rest|last … (are/have) (now) sold" / "all
    # gone|taken" (Samuel 2026-12-10 FB1207 follow-up: "The remaining 30 cases
    # are now sold."). Anchored so a price phrasing ("sold at EUR 17") and a
    # historical aside ("500 cases sold last month, 30 available now") don't fire.
    r"|\bnow\s+sold\b"
    r"|(?:remaining|rest|others?|balance|last|final)\b[^.\n]{0,30}?\b(?:are|is|have|has|been)\b[^.\n]{0,12}?\bsold\b(?!\s+(?:at|for|@|to\s+you))"
    r"|all\s+(?:now\s+)?(?:gone|taken|been\s+sold)\b"
    r"|(?:these|they|the\s+lot|that\s+lot|the\s+rest)\s+(?:are|is|have|has)\s+(?:all\s+|now\s+)?(?:gone|sold|taken)\b"
    # closed parcel / accounts-only placeholder
    r"|closed\s+parcel|parcel\s+closed|closed\b[^.]*\bno\s+balance|\bno\s+balance\b"
    r"|retained\s+for\s+accounts|for\s+accounts\s+only",
    re.IGNORECASE,
)

# ── PARTIAL — some stock free, not all. Needs an EXPLICIT partial signal; a
# plain "71 cases" available quantity is NOT partial. ───────────────────────
PARTIAL_RE = re.compile(
    r"partial(?:ly)?\s+(?:reserved|allocated|committed|available|sold)"
    r"|part\s+(?:reserved|sold|allocated)"
    r"|\d[\d,]*\s+of\s+\d[\d,]*\s+" + _UNIT +
    r"\s+(?:reserved|sold|allocated|committed|available|free|remaining)"
    r"|balance\s+(?:of\s+)?\d[\d,]*\s+" + _UNIT + r"\s+(?:available|free|remaining)"
    r"|limited\s+(?:availability|stock)"
    # part of the lot invoiced/sold to another buyer, the remainder free
    # (HL1207 E03: "84 invoiced to another buyer; the other 16 are free to book").
    r"|\d[\d,]*\s+invoiced\s+to\s+(?:another|a)\b"
    r"|the\s+other\s+\d[\d,]*\s+(?:" + _UNIT + r"\s+)?(?:are\s+|is\s+)?free"
    r"|\d[\d,]*\s+free\s+to\s+book"
    # only the front N <unit> can be sold; the rest await another customer
    # (FB1207 W04: "Only the front 7 cases can be sold; the rest are awaiting …").
    r"|only\s+(?:the\s+)?(?:front\s+)?\d[\d,]*\s+" + _UNIT + r"\s+can\s+be\s+sold"
    r"|(?:the\s+)?rest\s+(?:are\s+|is\s+)?awaiting",
    re.IGNORECASE,
)

# ── SUBJECT TO CONFIRMATION — availability genuinely not yet firm. Tied to the
# stock/availability of the line; excludes the "subject to unsold / prior sale /
# availability" boilerplate on purpose. ────────────────────────────────────
SUBJECT_TO_CONFIRMATION_RE = re.compile(
    r"availability\s+(?:is\s+)?subject\s+to\s+confirmation"
    r"|stock\s+(?:is\s+)?subject\s+to\s+confirmation"
    r"|availability\s+(?:to\s+be\s+confirmed|tbc|t\.b\.c\.?|unconfirmed"
    r"|not\s+yet\s+confirmed|pending(?:\s+confirmation)?)"
    r"|stock\s+(?:to\s+be\s+confirmed|tbc|unconfirmed|not\s+yet\s+confirmed"
    r"|pending\s+confirmation)"
    r"|pending\s+stock\s+confirmation"
    r"|(?:please\s+)?(?:re[-\s]?)?confirm\s+(?:stock\s+)?availability"
    r"|availability\s+on\s+request"
    # release conditional on another buyer declining — the whole lot is only
    # a maybe (HL1207 E05: "pencilled in; release them only if the other buyer
    # steps away"). Held pending confirmation, not a firm offer.
    r"|release\s+(?:them\s+|it\s+)?only\s+if"
    r"|only\s+if\s+(?:the\s+)?(?:other\s+)?buyer\s+(?:steps\s+away|declines|drops|passes)"
    r"|pencilled\s+in",
    re.IGNORECASE,
)

# Explicit free/available figure ("12 cases still available", "balance of 7
# bottles free") — surfaced in the PARTIAL note. We never guess it.
_AVAIL_QTY_RE = re.compile(
    r"(?:balance\s+of\s+)?(\d[\d,]*)\s+" + _UNIT +
    r"\s+(?:are\s+|still\s+|now\s+|only\s+|currently\s+)*"
    r"(?:available|free|remaining|unsold)",
    re.IGNORECASE,
)


def classify_availability(text: Optional[str]) -> Optional[str]:
    """Return UNAVAILABLE / PARTIAL / SUBJECT_TO_CONFIRMATION / None for a single
    source line (or small window of text). Precedence: unavailable > partial >
    subject-to-confirmation."""
    if not text:
        return None
    if UNAVAILABLE_RE.search(text):
        return UNAVAILABLE
    if PARTIAL_RE.search(text):
        return PARTIAL
    if SUBJECT_TO_CONFIRMATION_RE.search(text):
        return SUBJECT_TO_CONFIRMATION
    return None


# Looser free-figure patterns WITHOUT an adjacent unit (Samuel 2026-12-09):
#   "the other 16 are free to book"  ·  "16 free to book"  ·  "16 of 100 free"
# Used only to enrich the PARTIAL review note / surface the free count — never to
# auto-retain in active comparison (that still needs a stated unit, below).
_AVAIL_FREE_LOOSE_RE = re.compile(
    r"the\s+other\s+(\d[\d,]*)\s+(?:" + _UNIT + r"\s+)?(?:are\s+|is\s+)?free"
    r"|(\d[\d,]*)\s+free\s+to\s+book"
    r"|only\s+(?:the\s+)?(?:front\s+)?(\d[\d,]*)\s+" + _UNIT + r"\s+can\s+be\s+sold"
    r"|(\d[\d,]*)\s+of\s+\d[\d,]*\s+(?:" + _UNIT + r"\s+)?(?:are\s+|is\s+)?"
    r"(?:free|available|remaining)",
    re.IGNORECASE,
)


def available_quantity_from_text(text: Optional[str]) -> Optional[int]:
    """The explicitly-stated free/available count on a partial line, else None.
    Used to enrich the review note, and (Samuel 2026-12-08) — when the count is
    explicit AND its unit is stated — to retain the free quantity in active
    comparison via available_quantity_and_field()."""
    if not text:
        return None
    m = _AVAIL_QTY_RE.search(text)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except (TypeError, ValueError):
            return None
    # Looser, unit-less phrasings (the other N free / N free to book / N of M free).
    m = _AVAIL_FREE_LOOSE_RE.search(text)
    if m:
        for g in m.groups():
            if g:
                try:
                    return int(g.replace(",", ""))
                except (TypeError, ValueError):
                    return None
    return None


# Same as _AVAIL_QTY_RE but captures the UNIT, so a retained partial quantity
# (Samuel 2026-12-08) lands in the correct structured field instead of being
# guessed. Units are the _UNIT set; map bottles → quantity_bottles, everything
# else (cases/cs/units/pcs/pieces/bars/sets/cartons) → quantity_case as a plain
# count. _UNIT carries no pallet alternative, so there is no pallet case here.
_AVAIL_QTY_UNIT_RE = re.compile(
    r"(?:balance\s+of\s+)?(\d[\d,]*)\s+"
    r"(cases?|cs|bottles?|btls?|units?|pcs|pieces?|bars?|sets?|cartons?)"
    r"\s+(?:are\s+|still\s+|now\s+|only\s+|currently\s+)*"
    r"(?:available|free|remaining|unsold)",
    re.IGNORECASE,
)

# "Only the front 7 cases can be sold" — a unit-bearing SELLABLE figure (the free
# part of a partial lot, FB1207 W04 2026-12-09). Same (count, unit) contract.
_AVAIL_SELLABLE_UNIT_RE = re.compile(
    r"only\s+(?:the\s+)?(?:front\s+)?(\d[\d,]*)\s+"
    r"(cases?|cs|bottles?|btls?|units?|pcs|pieces?|bars?|sets?|cartons?)"
    r"\s+can\s+be\s+sold",
    re.IGNORECASE,
)


def available_quantity_and_field(text: Optional[str]):
    """(count:int, field:str, unit:str) for an EXPLICIT, UNIT-BEARING free figure
    on a partial line, else None. `field` is the structured quantity column the
    count belongs in; `unit` is a canonical display unit. Only fires when both
    the number and its unit are stated unambiguously — that is the gate for
    retaining a partial quantity in active comparison (Samuel 2026-12-08). An
    ambiguous or unit-less partial ("partially reserved", "40 of 95 sold")
    returns None and stays review-gated."""
    if not text:
        return None
    m = _AVAIL_QTY_UNIT_RE.search(text) or _AVAIL_SELLABLE_UNIT_RE.search(text)
    if not m:
        return None
    try:
        n = int(m.group(1).replace(",", ""))
    except (TypeError, ValueError):
        return None
    u = m.group(2).lower()
    if u in ("bottle", "bottles", "btl", "btls"):
        return n, "quantity_bottles", "bottles"
    if u in ("case", "cases", "cs"):
        return n, "quantity_case", "cases"
    if u in ("carton", "cartons"):
        return n, "quantity_case", "cartons"
    if u in ("set", "sets"):
        return n, "quantity_case", "sets"
    if u in ("bar", "bars"):
        return n, "quantity_case", "bars"
    # units / unit / pcs / piece / pieces → a plain piece count
    return n, "quantity_case", "pieces"
