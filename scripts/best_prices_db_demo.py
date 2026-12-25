"""scripts/best_prices_db_demo.py — Best Prices / Alerts through ingestion + DB
persistence (Samuel review-2 §6).

Drives the REAL production save path (workers.processor.save_offer_to_db) and the
REAL alerts engine (core.event_writer.record_price_events) against a database,
then reads the results back. Shows: persistence, cross-supplier best price,
auto alerts (new_best_price / competitive_supplier), duplicate prevention, and a
price-history timeline. Structured ($0) offers, no AI.

    python scripts/best_prices_db_demo.py            # in-memory SQLite (default)
    DATABASE_URL=postgresql://user@/db python scripts/best_prices_db_demo.py

The offers below are a controlled two-supplier set: the real acceptance corpus
has no two suppliers quoting the same in-date SKU (a reported finding), so the
cross-supplier path can only be exercised on a constructed set — but every row is
persisted and every alert is computed by the shipped engine.
"""
import os
import pathlib
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "x")

from core.database import Base, get_engine, get_session_factory  # noqa: E402
from core.event_writer import record_price_events  # noqa: E402
from core.normalization import peer_group_id, peer_group_id_from_ean  # noqa: E402
from models.offer_item import OfferItemDB  # noqa: E402
from models.price_event import PriceEventDB  # noqa: E402
from models.source_file import SourceFileDB  # noqa: F401,E402 — FK target
from workers.processor import save_offer_to_db  # noqa: E402

Base.metadata.create_all(bind=get_engine())
Session = get_session_factory()
_T0 = datetime.utcnow()


def peer_key(r):
    return (peer_group_id_from_ean(r.ean_code, r.incoterm, r.location, r.custom_status,
                                   getattr(r, "perfume_format", None),
                                   getattr(r, "retail_state", None))
            or peer_group_id(r.brand, r.product_name, unit_volume_ml=r.unit_volume_ml,
                             units_per_case=r.units_per_case, incoterm=r.incoterm,
                             location=r.location, alcohol_percent=r.alcohol_percent,
                             vintage=r.vintage, custom_status=r.custom_status))


def offer(name, supplier, ppu, fname, days_ago=5):
    return {
        "uid": uuid.uuid4().hex, "source_filename": fname, "product_name": name,
        "supplier_name": supplier, "currency": "EUR", "price_per_unit": ppu,
        "price_per_unit_eur": ppu, "units_per_case": 6, "unit_volume_ml": 700,
        "incoterm": "DAP", "location": "Antwerp", "custom_status": "T2",
        # a real datetime so the demo is portable to SQLite as well as PostgreSQL
        "offer_date": _T0 - timedelta(days=days_ago), "needs_manual_review": False,
        "source_type": "xlsx_structured",
    }


def ingest(rows, job):
    for r in rows:
        save_offer_to_db(r, job)


def banner(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    banner("1. INGEST — Supplier Alpha price list (job A)")
    A = [offer("Grey Goose Vodka 70cl", "Alpha Drinks Ltd", 22.00, "alpha_pricelist.xlsx"),
         offer("Hendricks Gin 70cl", "Alpha Drinks Ltd", 25.00, "alpha_pricelist.xlsx"),
         offer("Bombay Sapphire 70cl", "Alpha Drinks Ltd", 18.00, "alpha_pricelist.xlsx")]
    ingest(A, "jobA")
    db = Session()
    print("offers persisted:", db.query(OfferItemDB).count())
    print("alerts after first supplier:", len(record_price_events(db, scope_job_id="jobA")))
    db.close()

    banner("2. INGEST — Supplier Beta (job B) undercuts Grey Goose")
    B = [offer("Grey Goose Vodka 70cl", "Beta Wholesale SA", 20.50, "beta_pricelist.xlsx"),
         offer("Hendricks Gin 70cl", "Beta Wholesale SA", 26.00, "beta_pricelist.xlsx"),
         offer("Bombay Sapphire 70cl", "Beta Wholesale SA", 18.00, "beta_pricelist.xlsx")]
    ingest(B, "jobB")
    db = Session()
    print("offers persisted:", db.query(OfferItemDB).count())
    for e in record_price_events(db, scope_job_id="jobB"):
        print(f"  ALERT {e.event_type}: {e.previous_supplier} €{e.previous_price_eur:.2f} "
              f"→ {e.current_supplier} €{e.current_price_eur:.2f} ({e.delta_pct:+.1f}%)")
    db.close()

    banner("3. BEST PRICE per product (read back from the DB)")
    db = Session()
    groups = defaultdict(list)
    for r in db.query(OfferItemDB).all():
        groups[peer_key(r)].append(r)
    for grp in groups.values():
        best = min(grp, key=lambda r: r.price_per_unit_eur)
        sellers = ", ".join(f"{r.supplier_name} €{r.price_per_unit_eur:.2f}"
                            for r in sorted(grp, key=lambda r: r.price_per_unit_eur))
        print(f"  {best.product_name:24s} BEST {best.supplier_name} "
              f"€{best.price_per_unit_eur:.2f}   [{sellers}]")
    db.close()

    banner("4. DUPLICATE PREVENTION — re-ingest alpha_pricelist.xlsx (job A2)")
    db = Session()
    before, ev_before = db.query(OfferItemDB).count(), db.query(PriceEventDB).count()
    db.close()
    ingest(A, "jobA2")
    db = Session()
    added_ev = record_price_events(db, scope_job_id="jobA2")
    print(f"  offers {before} -> {db.query(OfferItemDB).count()} (added "
          f"{db.query(OfferItemDB).count() - before}); "
          f"alerts {ev_before} -> {db.query(PriceEventDB).count()} (added {len(added_ev)})")
    db.close()

    banner("5. PRICE HISTORY — Alpha v2 drops Grey Goose to €19.75 (job D)")
    ingest([offer("Grey Goose Vodka 70cl", "Alpha Drinks Ltd", 19.75,
                  "alpha_pricelist_v2.xlsx", days_ago=1)], "jobD")
    db = Session()
    for e in record_price_events(db, scope_job_id="jobD"):
        print(f"  ALERT {e.event_type}: {e.previous_supplier} €{e.previous_price_eur:.2f} "
              f"→ {e.current_supplier} €{e.current_price_eur:.2f} ({e.delta_pct:+.1f}%)")
    gg = db.query(OfferItemDB).filter(OfferItemDB.product_name.like("Grey Goose%")).first()
    print("  Grey Goose timeline:")
    for e in (db.query(PriceEventDB).filter(PriceEventDB.peer_group_id == peer_key(gg))
                .order_by(PriceEventDB.id).all()):
        print(f"    {e.previous_supplier} €{e.previous_price_eur:.2f} → "
              f"{e.current_supplier} €{e.current_price_eur:.2f}  [{e.event_type}]")
    print(f"\n  TOTAL offers {db.query(OfferItemDB).count()}, "
          f"alerts {db.query(PriceEventDB).count()}. No AI, $0.")
    db.close()


if __name__ == "__main__":
    main()
