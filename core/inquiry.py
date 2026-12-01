"""core/inquiry.py

Deterministic buy-side inquiry / RFQ detector.

Some inbound messages are not supplier OFFERS at all — they are *demand*: a buyer
asking "do you have any offer for X?", "we are looking for a full load of Y",
"please quote Z". These carry no sell-side price list, so running them through
offer extraction yields either a phantom row that gets dropped at save (tripping
the fail-loud "0 persisted" guard in workers/processor.py) or a bare 0-product
"DONE". Both are wrong: there is nothing to sell in the message, and the LLM call
is wasted.

This module classifies such messages up front, deterministically (no LLM, no
credit), so the intake paths can label them status="request" and skip extraction
entirely. The rule is intentionally conservative — a message is only a request
when it shows a clear BUY intent AND carries NO price/offer signal; anything with
a price is treated as a normal offer and left to the extractor.

Used by:
  * core/email_poll.py        — text-only email branch
  * api/whatsapp.py           — _plan_message text branch
  * workers/processor.py      — backstop at the fail-loud guard
"""
from __future__ import annotations

import re
from typing import Dict, Optional

# ── BUY intent: the message is asking to purchase / requesting a quote ──────────
_BUY = re.compile(r"""(?ix)
    \b(
        looking \s+ (?: to \s+ buy | for )                         |
        (?: we | i | we're | we \s+ are | i'm | i \s+ am ) \s+ looking |
        do \s+ you \s+ (?: have | sell | stock | carry )
            \s+ (?: any \s+ | an \s+ )? (?: offer | stock | availability | price ) |
        (?: any | an ) \s+ offer \s+ (?: for | on | of )           |
        can \s+ you \s+ (?: offer | quote | supply | provide | source ) |
        could \s+ you \s+ (?: offer | quote | supply )            |
        (?: please | kindly ) \s+ (?: quote | offer )             |
        (?: we | i ) \s+ (?: need | require |
            want \s+ to \s+ (?: buy | purchase ) |
            would \s+ like \s+ to \s+ (?: buy | purchase ) )      |
        request \s+ for \s+ quotation                             |
        \b r f q \b                                               |
        \b w t b \b                                               |
        in \s+ search \s+ of                                      |
        searching \s+ for                                         |
        interested \s+ (?: in | to ) \s+ (?: buy | buying | purchas ) |
        we \s+ are \s+ buyers                                     |
        (?: any | looking \s+ for \s+ (?:a\s+)? ) \s* (?: full \s+ )? load \s+ (?: for | of ) |
        any \s+ (?: stock | availability ) \s+ (?: of | for )
    )
""", re.VERBOSE)

# ── Price / offer signal: if present the message is almost certainly an OFFER ───
# A currency symbol or ISO code next to a number, an "@ 12.50", or an explicit
# "price ... 12". Pack specs like "6x70cl" or "3 yo" are NOT prices.
_PRICE = re.compile(r"""(?ix)
    [€$£]\s?\d                                               |
    \d\s?[€$£]                                               |
    \b(?:eur|usd|gbp|chf|aud|cad|hkd|sgd|jpy|dkk|sek|nok|pln|czk)\b \s? [:=]? \s? \d |
    \d(?:[.,]\d+)?\s?(?:eur|usd|gbp|chf|€|\$|£)\b            |
    \bprice[sd]?\b[^\n]{0,15}\d                              |
    @\s?\d
""", re.VERBOSE)

# Explicit sell-side phrasing — overrides even a question ("do you need X? we offer it")
_OFFER_PHRASE = re.compile(r"""(?ix)
    \b(
        we \s+ (?: offer | are \s+ offering | can \s+ offer | have \s+ (?: the \s+ following | available | in \s+ stock ) ) |
        our \s+ (?: offer | stock | price \s+ list )  |
        stock \s+ list                               |
        in \s+ stock \s*[:\-]                         |
        available \s+ at                             |
        best \s+ price \s+ (?: is | : )
    )\b
""", re.VERBOSE)

# Pull out what the buyer wants, for a human-readable dashboard label.
_WANTED = re.compile(r"""(?ix)
    (?: looking \s+ for | in \s+ search \s+ of | searching \s+ for |
        we \s+ need | we \s+ require | (?:any\s+)?offer \s+ for | load \s+ for )
    \s+ (.+)
""", re.VERBOSE)


# ── Strong, unambiguous BUY phrasing that fires even WITH a price on the line ──
# For an enquiry embedded in a multi-line offer / multi-tab workbook, the whole
# message carries a price, so classify_inquiry (which bails on any price) can't
# see it. These phrases are buy-side beyond doubt — a target/budget price does not
# make them a sell offer (Samuel 2026-11-24: Northbank "a customer wants 90 cases
# … at around EUR 39/case. Can you source that vintage?"; Alder A07 "Wanted: 50
# kegs … Buying enquiry only. Can anyone supply?").
_STRONG_BUY = re.compile(r"""(?ix)
    \b(
        buying \s+ (?: enquiry | inquiry )                        |
        buy \s+ (?: enquiry | inquiry | request )                 |
        purchase \s+ (?: enquiry | inquiry | request )            |
        # "We do not have this stock" / "we don't stock it" — a line that
        # explicitly says the sender is NOT the seller is a buy request, not an
        # offer (Samuel 2026-11-25: North Fen W13 / Estuary D15 Firth Oak Whisky,
        # "BUY REQUEST … we do not have this stock").
        we \s+ (?: do \s+ not | don't | dont ) \s+ (?: have | stock | carry )
            \s+ (?: this | the | that | it | any | such ) |
        we \s+ (?: do \s+ not | don't | dont ) \s+ stock \s+ (?: this | it | that ) |
        # "Buying for a customer. Target only; please offer." — a line sourcing for
        # a customer at a target price is a buy request, not a sell offer (Samuel
        # 2026-11-25: Grey Inlet 00704 Gannet, stored as a green sellable row).
        buying \s+ for \s+ (?: a \s+ )? (?: customer | client | buyer | end \s+ user ) |
        target \s+ only |
        please \s+ (?: offer | quote | advise \s+ (?: your | best ) ) |
        can \s+ anyone \s+ (?: supply | source | offer | help )   |
        can \s+ (?: you | we ) \s+ source                         |
        could \s+ you \s+ source                                  |
        (?: a \s+ )? (?: customer | client | buyer ) \s+
            (?: wants? | needs? | is \s+ looking | seeks?
                # "customer requires 90 cases of X" is a buy request, but "customer
                # requires wrapped packs / sealed cartons / loose bottles" is a
                # PACKAGING stipulation on a sell offer, not a buy line (Samuel
                # 2026-12-01: Northbridge W02 "Customer requires wrapped packs").
                | requires? \b (?! \s+ (?: wrapped | unwrapped | loose | individual
                                       | \w* packs? | packaging | packed | labell?ed
                                       | cartoned | sealed | boxed ) \b ) ) |
        (?: looking | wishing | wanting ) \s+ to \s+ buy          |
        (?: we | i ) \s+ (?: want | wish | need ) \s+ to \s+ (?: buy | purchase | source ) |
        wanted \s*:                                               |
        \b w t b \b                                               |
        \b r f q \b                                               |
        request \s+ for \s+ (?: quotation | quote )
    )
""", re.VERBOSE)


def is_strong_buy_line(text: Optional[str]) -> bool:
    """True when a single line/row is unambiguously a buy-side enquiry, even if it
    also quotes a (target) price. Used to keep an RFQ line inside a larger offer or
    workbook from being stored as a sellable row."""
    return bool(text) and bool(_STRONG_BUY.search(str(text)))


def _wanted(text: str) -> str:
    m = _WANTED.search(text)
    if not m:
        return ""
    frag = re.split(r"[?\n]", m.group(1))[0]
    frag = re.sub(r"\s+", " ", frag).strip(" .,-–")
    return frag[:90]


def classify_inquiry(text: Optional[str]) -> Optional[Dict[str, str]]:
    """Return {"reason": "..."} when `text` is a buy-side inquiry / RFQ with no
    offer content, else None. Conservative: requires BUY intent and NO price or
    sell-side signal, so a genuine offer is never misread as a request."""
    t = (text or "").strip()
    if len(t) < 12:
        return None
    if not _BUY.search(t):
        return None
    if _PRICE.search(t):
        return None
    if _OFFER_PHRASE.search(t):
        return None
    w = _wanted(t)
    reason = f"Buy inquiry (RFQ) — wants: {w}" if w else "Buy inquiry (RFQ) — no sell-side offer"
    return {"reason": reason, "wanted": w}


def is_buy_inquiry(text: Optional[str]) -> bool:
    return classify_inquiry(text) is not None
