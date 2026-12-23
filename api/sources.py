import logging
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from core.database import get_db
from models.offer_item import OfferItemDB
from models.source_file import SourceFileDB
from sqlalchemy import func, or_


logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/openai-status")
async def openai_status(probe: bool = False):
    """Live OpenAI health for the dashboard: ok True/False/None, the last error
    (e.g. 'no credits remaining'), when it was last checked, and how many jobs
    are currently parked waiting for credits. OpenAI exposes no dollar balance
    via the API key, so this is a reliable OK / EXHAUSTED signal, not an amount.

    Probes OpenAI when the status is unknown or older than 5 min (or ?probe=true)
    so the chip reflects reality even when nothing is extracting. A probe is a
    1-token call when credits exist, and free (rejected) when they don't."""
    import time
    import calendar
    import asyncio
    from core.openai_health import get_openai_status, probe_openai
    st = get_openai_status()
    stale = st.get("ok") is None
    if not stale and st.get("checked_at"):
        try:
            t = calendar.timegm(time.strptime(st["checked_at"], "%Y-%m-%dT%H:%M:%SZ"))
            stale = (time.time() - t) > 300
        except Exception:
            stale = True
    if probe or stale:
        try:
            await asyncio.get_running_loop().run_in_executor(None, probe_openai)
            st = get_openai_status()
        except Exception:
            pass
    return st


@router.get("/intake-status")
async def intake_status(limit: int = 50, db: Session = Depends(get_db)):
    """Live intake feed (Redis-backed): every inbound email/WhatsApp message the
    instant it arrives, with status received/queued → processing → done | failed
    and the error on failure. Lets the dashboard show a file immediately while
    extraction is still running, and surfaces failed files.

    Each row is enriched with ``ai_cost_usd`` — the exact AI cost of that file
    (0.0 for a no-AI Excel read, null when it was never metered) — so the cost
    shows right on the import (Samuel point 6, 2026-12-08).

    Each row is also reconciled against the completeness self-check: a finished file
    that dropped source rows carries ``import_incomplete`` + the imported/expected
    counts, and its ``completion_status`` is "done_incomplete", never a bare "done"
    (Samuel 2026-12-24 RC-5 — a document that loses lines must not read completed)."""
    from core.intake_log import list_intakes
    from core import cost_ledger
    from core.completeness import honest_completion_status
    items = list_intakes(limit=limit)
    # Completeness per job, in one query (SourceFileDB owns import_incomplete).
    job_ids = [it.get("job_id") for it in items if it.get("job_id")]
    sf_by_job = {}
    if job_ids:
        for sf in (db.query(SourceFileDB)
                   .filter(SourceFileDB.job_id.in_(job_ids)).all()):
            sf_by_job[sf.job_id] = sf
    counts = {}
    for it in items:
        sf = sf_by_job.get(it.get("job_id"))
        incomplete = bool(getattr(sf, "import_incomplete", False)) if sf else False
        it["import_incomplete"] = incomplete
        if sf is not None:
            it["imported_row_count"] = getattr(sf, "imported_row_count", None)
            it["expected_row_count"] = getattr(sf, "expected_row_count", None)
        it["completion_status"] = honest_completion_status(it.get("status"), incomplete)
        counts[it["completion_status"]] = counts.get(it["completion_status"], 0) + 1
        try:
            it["ai_cost_usd"] = cost_ledger.file_cost(it.get("job_id"))
        except Exception:
            it["ai_cost_usd"] = None
    return {"total": len(items), "counts": counts, "intakes": items}


@router.get("/ai-cost")
async def ai_cost(month: str = "", files: int = 40):
    """AI-cost monitoring for the dashboard (Samuel point 6, 2026-12-08):

      - ``current`` : totals + per-supplier breakdown for ``month`` (YYYY-MM),
                      defaulting to the current UTC month;
      - ``months``  : every month with spend (for the month picker / trend);
      - ``totals``  : all-time totals;
      - ``recent``  : the most recent per-file cost records;
      - ``pricing`` : the USD-per-million-token rates used for the $ figure.

    Token counts are exact from the OpenAI API; the USD figure is the static
    rate card — the OpenAI invoice remains the authoritative bill."""
    from core import cost_ledger
    from core.openai_client import _PRICE_PER_M
    m = month.strip() or None
    return {
        "current": cost_ledger.month_summary(m),
        "months": cost_ledger.months(),
        "totals": cost_ledger.totals(),
        "recent": cost_ledger.recent_files(limit=max(1, min(files, 200))),
        "pricing_per_million_usd": _PRICE_PER_M,
        "note": ("Token counts are exact from OpenAI; the USD figure uses a "
                 "static rate card — reconcile against the OpenAI invoice for "
                 "the authoritative bill. Excel files read without AI show $0."),
    }


def _not_integration(q):
    """Exclude MCP integration containers (e.g. Akay) from the normal Source
    Files view so genuine email/WhatsApp/manual files stay unchanged. The
    integration data lives in its own dashboard section (/api/integrations)."""
    return q.filter(or_(SourceFileDB.source_channel != "mcp",
                        SourceFileDB.source_channel.is_(None)))


@router.get("/sources")
async def get_sources(
    skip: int = 0,
    limit: int = 50,
    include_integrations: bool = False,
    db: Session = Depends(get_db),
):
    base = db.query(SourceFileDB)
    if not include_integrations:
        base = _not_integration(base)
    total = base.count()

    sources = (
        base
        .order_by(SourceFileDB.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    if not sources:
        return {
            "total": total,
            "skip": skip,
            "limit": limit,
            "sources": []
        }

    source_ids = [s.id for s in sources]

    counts = (
        db.query(
            OfferItemDB.source_file_id,
            func.count(OfferItemDB.uid)
        )
        .filter(OfferItemDB.source_file_id.in_(source_ids))
        .group_by(OfferItemDB.source_file_id)
        .all()
    )

    count_map = {sid: count for sid, count in counts}

    result = []
    for source in sources:
        data = source.to_dict()
        data["product_count"] = count_map.get(source.id, 0)
        result.append(data)

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "sources": result
    }


@router.get("/integrations")
async def get_integrations(db: Session = Depends(get_db)):
    """Connected-integration summary for the dashboard's Integrations section.

    Aggregates offers ingested over the MCP channel (currently Akay Ireland Ltd),
    grouped by supplier, so each shows its source, offer count, category + currency
    breakdown, firm vs review-flagged, and the exact delete pattern. Genuine
    email/WhatsApp/manual data is never included here."""
    base = db.query(OfferItemDB).filter(OfferItemDB.source_channel == "mcp")
    total = base.count()
    if not total:
        return {"integrations": [], "total_offers": 0}

    def _counts(col):
        rows = (db.query(col, func.count(OfferItemDB.uid))
                  .filter(OfferItemDB.source_channel == "mcp")
                  .group_by(col).all())
        return [{"label": (k or "—"), "count": c}
                for k, c in sorted(rows, key=lambda x: -x[1])]

    suppliers = (db.query(OfferItemDB.supplier_name, func.count(OfferItemDB.uid))
                   .filter(OfferItemDB.source_channel == "mcp")
                   .group_by(OfferItemDB.supplier_name).all())

    integrations = []
    for supplier, scount in suppliers:
        sq = base.filter(OfferItemDB.supplier_name == supplier)
        flagged = sq.filter(OfferItemDB.needs_manual_review.is_(True)).count()
        first = (db.query(func.min(OfferItemDB.date_received))
                   .filter(OfferItemDB.source_channel == "mcp",
                           OfferItemDB.supplier_name == supplier).scalar())
        last = (db.query(func.max(OfferItemDB.date_received))
                  .filter(OfferItemDB.source_channel == "mcp",
                          OfferItemDB.supplier_name == supplier).scalar())
        cats = [{"label": (k or "—"), "count": c} for k, c in
                (db.query(OfferItemDB.category, func.count(OfferItemDB.uid))
                   .filter(OfferItemDB.source_channel == "mcp",
                           OfferItemDB.supplier_name == supplier)
                   .group_by(OfferItemDB.category).all())]
        cats.sort(key=lambda x: -x["count"])
        ccys = [{"label": (k or "—"), "count": c} for k, c in
                (db.query(OfferItemDB.currency, func.count(OfferItemDB.uid))
                   .filter(OfferItemDB.source_channel == "mcp",
                           OfferItemDB.supplier_name == supplier)
                   .group_by(OfferItemDB.currency).all())]
        ccys.sort(key=lambda x: -x["count"])
        integrations.append({
            "name": supplier or "MCP integration",
            "supplier": supplier,
            "source_channel": "mcp",
            "source": "mcp.akay.ie" if (supplier or "").lower().startswith("akay") else "mcp",
            "protocol": "Model Context Protocol (read-only feed)",
            "offers": scount,
            "firm": scount - flagged,
            "flagged": flagged,
            "categories": cats,
            "currencies": ccys,
            "first_pull": first.isoformat() if first else None,
            "last_pull": last.isoformat() if last else None,
            "delete_pattern": "akay-mcp:%" if (supplier or "").lower().startswith("akay") else None,
        })

    integrations.sort(key=lambda x: -x["offers"])
    return {"integrations": integrations, "total_offers": total}