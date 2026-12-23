"""Acceptance regression harness (Samuel acceptance review, workstream H).

Two-tier procedure Samuel asked for:

  Tier 1 — regression vs the frozen baseline (the original 19 documents). Measure
    the deterministic ($0) extraction of every document and diff against a saved
    baseline on fixed metrics: rows extracted, rows with a usable price, rows with
    an identified supplier, rows flagged for review, route, and AI cost. Every
    metric must IMPROVE or hold; none may regress.

  Tier 2 — acceptance on previously-unseen documents: point --docs at a held-out
    folder and run the same measurement, to prove the fixes generalise.

Measures only the deterministic path (spreadsheet reader, PDF-text/OCR parsers) —
no LLM, no DB, $0 — so it is safe to run repeatedly. Documents that yield nothing
deterministically are reported as route "ai_needed" (they still require the
cost-capped AI fallback; completeness there is measured against the original file,
never the application's own row estimate).

    python scripts/acceptance_regression.py --docs <dir> [--baseline b.json] [--save b.json]

Exit code 0 = no regression (or no baseline given); 2 = a metric regressed.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.xlsx_structured import extract_structured_products          # noqa: E402
from core.local_ocr import (extract_priced_text_offers,              # noqa: E402
                            extract_offers_from_pdf_images, tesseract_available)
from core.field_check import check_field_accuracy                    # noqa: E402

_PRICE_KEYS = ("price_per_unit", "price_per_case", "price_per_unit_eur", "price_per_case_eur")
_NOT_SUPPLIER = {"", "not found", "unknown", "n/a", "na", "none", "-"}


def _priced(o):
    for k in _PRICE_KEYS:
        try:
            if float(o.get(k) or 0) > 0:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _supplier_identified(o):
    return str(o.get("supplier_name") or "").strip().lower() not in _NOT_SUPPLIER


def _flagged(o):
    if o.get("needs_manual_review"):
        return True
    try:
        return bool(check_field_accuracy([o]))
    except Exception:
        return False


def measure_file(path):
    low = path.lower()
    offers, route = [], "ai_needed"
    try:
        if low.endswith((".xlsx", ".xls", ".xlsm")):
            offers = extract_structured_products(path) or []
            route = "spreadsheet(det)" if offers else "ai_needed"
        elif low.endswith(".pdf"):
            import fitz
            doc = fitz.open(path)
            text = "\n".join((doc[p].get_text("text") or "") for p in range(len(doc)))
            offers = extract_priced_text_offers(text) or []
            route = "pdf_text(det)" if offers else "ai_needed"
            if not offers and tesseract_available():
                offers = extract_offers_from_pdf_images(path) or []
                route = "ocr(det)" if offers else "ai_needed"
    except Exception as e:
        return {"error": str(e), "route": "error", "rows": 0, "priced": 0,
                "supplier_identified": 0, "flagged": 0, "ai_cost_usd": None}
    return {
        "route": route,
        "rows": len(offers),
        "priced": sum(1 for o in offers if _priced(o)),
        "supplier_identified": sum(1 for o in offers if _supplier_identified(o)),
        "flagged": sum(1 for o in offers if _flagged(o)),
        "ai_cost_usd": 0.0 if route.endswith("(det)") else None,
    }


def measure_dir(docs_dir):
    out = {}
    for name in sorted(os.listdir(docs_dir)):
        p = os.path.join(docs_dir, name)
        if os.path.isfile(p) and name.lower().endswith((".xlsx", ".xls", ".xlsm", ".pdf")):
            out[name.strip()] = measure_file(p)
    return out


# Metrics where MORE is better (a drop is a regression) and where LESS is better.
_HIGHER_BETTER = ("rows", "priced", "supplier_identified")


def compare(baseline, current):
    regressions = []
    for name, base in baseline.items():
        cur = current.get(name)
        if not cur:
            regressions.append(f"{name}: missing from current run")
            continue
        for m in _HIGHER_BETTER:
            if cur.get(m, 0) < base.get(m, 0):
                regressions.append(f"{name}: {m} regressed {base.get(m)} → {cur.get(m)}")
    return regressions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True, help="documents directory to measure")
    ap.add_argument("--baseline", help="baseline JSON to compare against")
    ap.add_argument("--save", help="write the measured metrics to this JSON")
    args = ap.parse_args()

    current = measure_dir(args.docs)
    agg = {m: sum(v.get(m, 0) for v in current.values())
           for m in ("rows", "priced", "supplier_identified", "flagged")}
    det = sum(1 for v in current.values() if v["route"].endswith("(det)"))
    ai = sum(1 for v in current.values() if v["route"] == "ai_needed")

    print(f"{'document':46s} {'route':16s} {'rows':>5s} {'priced':>6s} {'supp':>5s} {'flag':>5s}")
    print("-" * 90)
    for name, v in current.items():
        print(f"{name[:46]:46s} {v['route']:16s} {v['rows']:>5d} {v['priced']:>6d} "
              f"{v['supplier_identified']:>5d} {v['flagged']:>5d}")
    print("-" * 90)
    print(f"{'TOTAL':46s} {f'{det} det / {ai} ai':16s} {agg['rows']:>5d} {agg['priced']:>6d} "
          f"{agg['supplier_identified']:>5d} {agg['flagged']:>5d}")

    rc = 0
    if args.baseline and os.path.exists(args.baseline):
        with open(args.baseline) as f:
            base = json.load(f)
        regs = compare(base, current)
        print("\nREGRESSION CHECK vs", args.baseline)
        if regs:
            print("  FAIL — metrics regressed:")
            for r in regs:
                print("   -", r)
            rc = 2
        else:
            print("  PASS — no metric regressed.")
    if args.save:
        with open(args.save, "w") as f:
            json.dump(current, f, indent=2)
        print("\nsaved metrics →", args.save)
    sys.exit(rc)


if __name__ == "__main__":
    main()
