"""scripts/availability_persistence_demo.py — availability / lead-time / customs
capture + DB persistence (Samuel review-2 §4).

Parses a PREMIUM BRANDS-style structured price list, persists every row through
the production save path (workers.processor.save_offer_to_db), then reads the
stored values back — proving availability / lead-time ("In stock" vs "N weeks"),
customs tier (T1/T2), delivery (warehouse/location) and quantity survive BOTH
extraction and persistence. Deterministic, $0, no AI.

    python scripts/availability_persistence_demo.py                 # built-in sample
    python scripts/availability_persistence_demo.py /path/to/PRICELIST.xlsx
    DATABASE_URL=postgresql://user@/db python scripts/availability_persistence_demo.py

With no file argument a small PREMIUM BRANDS-like workbook is generated, so the
script runs anywhere without the confidential client file.
"""
import os
import pathlib
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "x")

from openpyxl import Workbook  # noqa: E402

from core.database import Base, get_engine, get_session_factory  # noqa: E402
from core.xlsx_structured import extract_structured_products  # noqa: E402
from models.offer_item import OfferItemDB  # noqa: E402
from models.source_file import SourceFileDB  # noqa: F401,E402 — FK target
from workers.processor import save_offer_to_db  # noqa: E402

Base.metadata.create_all(bind=get_engine())
Session = get_session_factory()


def _sample_workbook(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Blad1"
    ws.append(["", "", "PREMIUM BRANDS B.V."])
    ws.append(["2026-12-01"])
    ws.append(["", "Cases", "Product", "bottle", "content", "alc.vol",
               "details", "Euro", "Case", "Bottle", "Available", "Ex Bonded"])
    ws.append(["", "", "", "", "", "", "", "", "Price", "Price", "T2/T1", "Warehouse"])
    rows = [
        (29, "Aberfeldy 12y Goldbar", 111, 18.5, "stock/T2"),
        (250, "Aberfeldy 12y Goldbar", 111, 18.5, "1 week/T2"),
        (125, "Aberlour 10y Forest Reserve", 103.5, 17.25, "1 week/T2"),
        (3, "Aberlour A'Bunadh", 186, 31, "stock/T2"),
        (5, "Nikka From The Barrel", 300, 50, "2 weeks/T1"),
        (12, "Hibiki Harmony", 540, 90, "stock/T1"),
    ]
    for qty, name, cprice, bprice, avail in rows:
        ws.append([qty, "cases", name, 6, 70, 40, "rf/cl", "Euro",
                   cprice, bprice, avail, "Loendersloot"])
    wb.save(path)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    tmp = None
    if not src:
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "premium_brands_sample.xlsx")
        _sample_workbook(src)
        print(f"(no file given — generated sample {src})")

    prods = extract_structured_products(src)
    print(f"Parsed {len(prods)} rows from {os.path.basename(src)}")

    job = "availability-demo"
    fname = os.path.basename(src)
    for p in prods:
        p["uid"] = uuid.uuid4().hex
        p.setdefault("source_filename", fname)
        p.setdefault("supplier_name", "Premium Brands B.V.")
        # offer_date arrives as an ISO string; coerce to datetime so the demo is
        # portable to SQLite as well as PostgreSQL (PostgreSQL casts either way).
        od = p.get("offer_date")
        if isinstance(od, str) and od:
            try:
                p["offer_date"] = datetime.fromisoformat(od[:19].replace("Z", ""))
            except ValueError:
                p["offer_date"] = None
        save_offer_to_db(p, job)

    db = Session()
    rows = db.query(OfferItemDB).filter(OfferItemDB.job_id == job).all()
    print(f"Persisted and re-read {len(rows)} rows\n")
    for attr in ("lead_time", "custom_status", "location"):
        print(f"stored {attr}:")
        for v, n in Counter(str(getattr(r, attr)) for r in rows).most_common(8):
            print(f"  {n:4d}  {v!r}")
    lt = sum(1 for r in rows if r.lead_time)
    print(f"\nlead_time populated: {lt}/{len(rows)}  "
          f"quantity_case: {sum(1 for r in rows if r.quantity_case is not None)}/{len(rows)}")
    print("\nsame product, two availability states (one SKU, lead time differs):")
    for r in rows:
        if (r.product_name or "").startswith("Aberfeldy 12y Goldbar"):
            print(f"  {r.product_name!r} qty={r.quantity_case} "
                  f"custom_status={r.custom_status!r} lead_time={r.lead_time!r} "
                  f"location={r.location!r}")
    db.close()


if __name__ == "__main__":
    main()
