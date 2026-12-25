"""scripts/cost_cap_demo.py — AI cost-cap demonstration (Samuel review-2 §5).

Runnable proof that the paid-AI guardrail is safe by default and bounds spend,
WITHOUT making any OpenAI request ($0). Run from the repo root:

    python scripts/cost_cap_demo.py

Scenarios:
  A. SAFE DEFAULT — nothing configured → the paid AI fallback is refused;
  B. PER-DOCUMENT CAP — an oversized document is refused before any call;
  C. SIMULTANEOUS PROCESSING — N documents started at once cannot collectively
     over-admit the process-wide budget (atomic admission control);
  D. IN-FLIGHT BACKSTOP — once a document's cost hits the cap, the next call at
     the metering choke point is refused.
"""
import asyncio
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
for _k in ("AI_FALLBACK_AUTHORISED", "AI_SPEND_CAP_USD", "AI_SPEND_CAP_TOTAL_USD"):
    os.environ.pop(_k, None)
os.environ.setdefault("OPENAI_API_KEY", "x")  # import only; no call is made

from core import cost_guard as cg  # noqa: E402


def _hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    # A ───────────────────────────────────────────────────────────────────────
    _hr("A. SAFE DEFAULT — nothing configured")
    cg.reset_global_spend()
    ok, est, why = cg.authorise_fallback(20)
    print(f"fallback_authorised()={cg.fallback_authorised()}  "
          f"authorise_fallback(20) -> allowed={ok} est=${est:.2f}")
    print("  reason:", why)
    assert ok is False

    # B ───────────────────────────────────────────────────────────────────────
    _hr("B. PER-DOCUMENT CAP = $1.00 (authorised)")
    os.environ["AI_FALLBACK_AUTHORISED"] = "1"
    os.environ["AI_SPEND_CAP_USD"] = "1.00"
    cg.reset_global_spend()
    for n in (10, 60):
        ok, est, why = cg.authorise_fallback(n)
        print(f"  authorise_fallback({n:3d}) est=${est:5.2f} -> allowed={ok}")

    # C ───────────────────────────────────────────────────────────────────────
    _hr("C. SIMULTANEOUS PROCESSING — process-wide budget $2.00, no per-doc cap")
    os.environ.pop("AI_SPEND_CAP_USD", None)
    os.environ["AI_SPEND_CAP_TOTAL_USD"] = "2.00"
    cg.reset_global_spend()
    per_doc = cg.estimate_usd(20)
    N = 12
    with ThreadPoolExecutor(max_workers=N) as ex:
        admitted = sum(ex.map(lambda _: cg.authorise_fallback(20)[0], range(N)))
    print(f"  {N} documents at once, each est ${per_doc:.2f}, budget "
          f"${cg.global_cap_usd():.2f} -> admitted {admitted}, "
          f"reserved ${cg.global_reserved_usd():.2f}")
    assert cg.global_reserved_usd() <= cg.global_cap_usd() + 1e-9

    # D ───────────────────────────────────────────────────────────────────────
    _hr("D. IN-FLIGHT BACKSTOP — per-document cap $0.50 at the metering wrapper")
    os.environ["AI_SPEND_CAP_USD"] = "0.50"
    os.environ.pop("AI_SPEND_CAP_TOTAL_USD", None)
    from core import openai_client as oc
    from core.cost_guard import AICostCapExceeded

    class _U:
        def __init__(self, pt, ct):
            self.prompt_tokens, self.completion_tokens = pt, ct

    class _R:
        def __init__(self, u):
            self.usage = u

    async def _fake(*a, **k):
        await asyncio.sleep(0)
        return _R(_U(0, 10_000))      # $0.10/call (gpt-4o)
    oc._orig_chat_create = _fake

    async def _run():
        oc.usage_begin("demojob")
        made = 0
        try:
            for i in range(12):
                try:
                    await oc._metered_chat_create(model="gpt-4o", messages=[])
                    made += 1
                except AICostCapExceeded as e:
                    print(f"  call #{i + 1}: REFUSED — {e}")
                    break
            return made, oc._current_job_cost_usd()
        finally:
            oc.usage_finish("demojob")

    made, spent = asyncio.run(_run())
    print(f"  calls made {made}, document spend ${spent:.2f}, cap $0.50")
    print("\nNo OpenAI request was made; $0 real spend.")


if __name__ == "__main__":
    main()
