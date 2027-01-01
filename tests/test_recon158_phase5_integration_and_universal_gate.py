"""recon158 — deterministic PDF reader wired as the PRIMARY application path, and
a universal safe-default AI gate (Samuel review-3, points 1 & 4).

Point 1: the corrected PDF-text readers existed but extract_from_file() only
reached them for image tables; text-layer offer PDFs (Akay, Week 51, Inventory)
fell to AI and a styled table (Whisky) fell to OCR garbage. The fix routes the
deterministic reader first, on PyMuPDF text, with a guard that never emits a
field label ("Leadtime: On Stock") as a priced offer.

Point 4: every extraction route funnels through client.chat.completions.create,
monkeypatched to _metered_chat_create. The safe-default authorisation check now
lives there, so NO paid AI call on ANY route (spreadsheet, PDF, email, WhatsApp)
reaches the external API unless AI_FALLBACK_AUTHORISED=1.
"""
import asyncio
import pytest

from core.local_ocr import is_real_text_offer


# ── Point 1: the garbage guard ──
def test_guard_accepts_real_offer():
    assert is_real_text_offer({"product_name": "Aberfeldy 12yo", "price_per_unit": 18.9})
    assert is_real_text_offer({"product_name": "Johnnie Walker Black", "price_per_case": 167.0})


def test_guard_accepts_short_real_brand_jandb():
    # "J&B" has no two CONSECUTIVE letters but is a real product (regression:
    # an over-strict guard dropped it, turning Whisky's 20 offers into 19).
    assert is_real_text_offer({"product_name": "J&B", "price_per_unit": 7.65})


def test_guard_rejects_field_label_as_offer():
    assert not is_real_text_offer({"product_name": "Leadtime: On Stock", "price_per_unit": 360.0})
    assert not is_real_text_offer({"product_name": "Available", "price_per_unit": 5000.0})
    assert not is_real_text_offer({"product_name": "On Stock", "price_per_unit": 100.0})
    assert not is_real_text_offer({"product_name": "Exworks Loendersloot", "price_per_unit": 12.0})


def test_guard_rejects_no_price_or_no_letters():
    assert not is_real_text_offer({"product_name": "Aberfeldy 12yo"})            # no price
    assert not is_real_text_offer({"product_name": "360", "price_per_unit": 360.0})  # no letters
    assert not is_real_text_offer({"product_name": "Aberfeldy", "price_per_unit": 0})  # zero price


# ── Point 4: the universal safe-default AI gate at the choke point ──
def test_metered_create_blocks_when_unauthorised(monkeypatch):
    from core import openai_client as oc
    from core.cost_guard import AIFallbackNotAuthorised
    monkeypatch.delenv("AI_FALLBACK_AUTHORISED", raising=False)
    with pytest.raises(AIFallbackNotAuthorised):
        asyncio.run(oc._metered_chat_create(model="gpt-4o", messages=[]))


def test_auth_gate_precedes_cap(monkeypatch):
    # Unauthorised + a cap that is already exceeded → the AUTH gate fires first
    # (nothing reaches the API), so we get AIFallbackNotAuthorised, not the cap error.
    from core import openai_client as oc
    from core.cost_guard import AIFallbackNotAuthorised
    monkeypatch.delenv("AI_FALLBACK_AUTHORISED", raising=False)
    monkeypatch.setenv("AI_SPEND_CAP_USD", "0.01")
    with pytest.raises(AIFallbackNotAuthorised):
        asyncio.run(oc._metered_chat_create(model="gpt-4o", messages=[]))


def test_metered_create_passes_through_when_authorised(monkeypatch):
    from unittest.mock import AsyncMock
    from core import openai_client as oc
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    monkeypatch.delenv("AI_SPEND_CAP_USD", raising=False)

    class _Usage:
        prompt_tokens = 1
        completion_tokens = 1

    class _Resp:
        usage = _Usage()

    monkeypatch.setattr(oc, "_orig_chat_create", AsyncMock(return_value=_Resp()))
    out = asyncio.run(oc._metered_chat_create(model="gpt-4o", messages=[]))
    assert out is not None
    assert isinstance(out, _Resp)
