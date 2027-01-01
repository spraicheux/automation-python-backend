"""Full-application-workflow acceptance runner (Samuel review-3 §5 & §6).

Runs every document in a folder through the REAL application path —
extract_from_file() → the production save path (save_offer_to_db) into an
isolated database → read back and classify — then writes a per-document summary
and a line-by-line export. No standalone readers are called directly; this is the
same entry point the worker uses.

Paid AI is DISABLED (AI_FALLBACK_AUTHORISED unset), so no external AI request is
made and the run costs $0; a document that cannot be read deterministically is
reported honestly as route "ai_needed (not authorised)" rather than processed.

Each extracted row is classified:
  • usable        — has a price AND an identified supplier AND is NOT review-gated
                    (i.e. would appear in Best Prices with no human intervention);
  • needs_review  — priced + supplier but flagged for human confirmation;
  • incomplete    — missing a price or a supplier;
  • rejected      — a non-offer the parser declined (placeholder / completeness row).

Usage:
  python scripts/acceptance_workflow_19.py --docs <dir> [--csv out.csv] [--md out.md]
"""
import argparse
import asyncio
import csv
import os
import sys
import uuid
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PLACEHOLDER_TYPES = {"cost_cap", "completeness_warning"}
# DateTime columns: production PostgreSQL casts an ISO string, but SQLite (used
# here for an isolated, dependency-free run) needs a real datetime/date or None.
# Coerce them so the demo persists on SQLite without changing the offer data.
_DATE_FIELDS = ("offer_date", "document_date", "date_received", "valid_until",
                "best_before_date", "fx_date")


def _coerce_dates(o):
    from datetime import datetime, date
    for k in _DATE_FIELDS:
        v = o.get(k)
        if v is None or isinstance(v, (datetime, date)):
            continue
        s = str(v).strip()
        parsed = None
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%d/%m/%Y", "%d.%m.%Y"):
            try:
                parsed = datetime.strptime(s[:19] if "T" in s else s, fmt)
                break
            except (ValueError, TypeError):
                continue
        o[k] = parsed          # unparseable ("Not Found") → None, as in production after cast
    return o


def _content_type(path):
    p = path.lower()
    if p.endswith((".xlsx", ".xlsm", ".xltx")):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if p.endswith(".pdf"):
        return "application/pdf"
    if p.endswith((".csv", ".tsv")):
        return "text/csv"
    return "application/octet-stream"


def _priced(o):
    for k in ("price_per_unit", "price_per_case", "price_per_unit_eur", "price_per_case_eur"):
        v = o.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return True
    return False


def _has_supplier(o):
    s = str(o.get("supplier_name") or "").strip().lower()
    return s not in ("", "not found", "unknown", "n/a", "na", "none", "-")


def _classify(o):
    if str(o.get("source_type") or "") in _PLACEHOLDER_TYPES or \
            str(o.get("product_name") or "").startswith("⚠"):
        return "rejected"
    priced, sup = _priced(o), _has_supplier(o)
    if not priced or not sup:
        return "incomplete"
    if o.get("needs_manual_review"):
        return "needs_review"
    return "usable"


async def run(docs_dir, csv_path, md_path):
    os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-not-used")
    os.environ.pop("AI_FALLBACK_AUTHORISED", None)                 # AI OFF
    os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(
        tempfile.gettempdir(), f"loxo_acc19_{uuid.uuid4().hex[:8]}.sqlite")

    from core.database import Base, get_engine, get_session_factory
    from models.offer_item import OfferItemDB
    from models.source_file import SourceFileDB  # noqa: F401
    from core.openai_client import extract_from_file
    from workers import processor
    Base.metadata.create_all(get_engine())

    files = sorted(f for f in os.listdir(docs_dir)
                   if not f.startswith(".") and os.path.isfile(os.path.join(docs_dir, f)))
    per_doc = []
    all_rows = []
    for fname in files:
        path = os.path.join(docs_dir, fname)
        job = "job_" + uuid.uuid4().hex[:8]
        method, cost = "error", 0.0
        try:
            res = await extract_from_file(path, _content_type(path))
            products = res.get("products", []) or []
            method = res.get("extraction_method") or (
                "ai_needed (not authorised)"
                if any(str(p.get("source_type")) == "cost_cap" for p in products)
                else "none")
            cost = float(res.get("_ai_cost_usd") or 0.0)
        except Exception as e:
            products = []
            method = f"error: {type(e).__name__}"
        # persist through the production save path
        for o in products:
            o["source_filename"] = fname
            o["uid"] = "uid_" + uuid.uuid4().hex   # identity key (unique per row)
            _coerce_dates(o)
            try:
                processor.save_offer_to_db(o, job)
            except Exception:
                pass
        per_doc.append((fname, method, cost, len(products)))

    db = get_session_factory()()
    rows = db.query(OfferItemDB).all()
    for r in rows:
        o = {
            "product_name": r.product_name, "currency": r.currency,
            "price_per_unit": r.price_per_unit, "price_per_case": r.price_per_case,
            "price_per_unit_eur": r.price_per_unit_eur, "price_per_case_eur": r.price_per_case_eur,
            "supplier_name": r.supplier_name, "lead_time": r.lead_time,
            "custom_status": r.custom_status, "needs_manual_review": r.needs_manual_review,
            "source_type": r.source_type, "source_filename": r.source_filename,
        }
        all_rows.append((o, _classify(o)))

    # ── line-by-line CSV ──
    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["document", "product_name", "currency", "price_per_unit",
                        "price_per_case", "supplier", "lead_time", "custom_status",
                        "needs_review", "classification"])
            for o, cls in all_rows:
                w.writerow([o["source_filename"], o["product_name"], o["currency"],
                            o["price_per_unit"], o["price_per_case"], o["supplier_name"],
                            o["lead_time"], o["custom_status"],
                            bool(o["needs_manual_review"]), cls])

    # ── per-document + totals summary ──
    from collections import Counter
    def doc_counts(fname):
        c = Counter(cls for o, cls in all_rows if o["source_filename"] == fname)
        return c
    lines = []
    lines.append("# 19-document full-workflow acceptance run (AI disabled, $0)\n")
    lines.append("Real path: extract_from_file() → save_offer_to_db → read back. "
                 "No standalone readers called directly; no AI request made.\n")
    lines.append("| Document | Route | Extracted | Usable | Needs review | Incomplete | Rejected |")
    lines.append("|---|---|--:|--:|--:|--:|--:|")
    tot = Counter()
    for fname, method, cost, n in per_doc:
        c = doc_counts(fname)
        for k, v in c.items():
            tot[k] += v
        real = c["usable"] + c["needs_review"] + c["incomplete"]
        lines.append(f"| {fname[:42]} | {method[:26]} | {real} | {c['usable']} | "
                     f"{c['needs_review']} | {c['incomplete']} | {c['rejected']} |")
    total_offers = tot["usable"] + tot["needs_review"] + tot["incomplete"]
    lines.append(f"\n**Totals across {len(per_doc)} documents:** "
                 f"{total_offers} offers extracted — "
                 f"**{tot['usable']} usable without manual intervention**, "
                 f"{tot['needs_review']} need review, {tot['incomplete']} incomplete; "
                 f"{tot['rejected']} non-offer rows declined. AI cost: $0 (fallback not authorised).\n")
    out_md = "\n".join(lines)
    if md_path:
        with open(md_path, "w") as fh:
            fh.write(out_md)
    print(out_md)
    print(f"\nline-by-line CSV: {csv_path}" if csv_path else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    asyncio.run(run(a.docs, a.csv, a.md))
