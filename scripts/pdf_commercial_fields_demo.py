"""recon157 — PDF-text commercial-field capture + persistence demo.

Samuel 2026-12-25, point 4 (generalised): a populated price is not a complete
offer. The free-text PDF offers must also preserve the customs tier, available
quantity, delivery terms and lead time that the document states — and those must
survive into the database, not just the parser.

This demo is deterministic and self-contained: it uses the two representative
layouts from the review (Week-51 one-line offers with a trailing availability
line; Whisky-Specials multi-line blocks with Leadtime/Exworks), extracts them
with the shipped parser, then persists them through the production save path into
a throwaway SQLite database and reads the rows back. No OpenAI, no network, $0.

    python scripts/pdf_commercial_fields_demo.py
    DATABASE_URL=sqlite:////tmp/x.sqlite python scripts/pdf_commercial_fields_demo.py
"""
import os
import sys
import uuid
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Default to an isolated throwaway SQLite DB unless the caller overrides it.
if not os.getenv("DATABASE_URL"):
    os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(
        tempfile.gettempdir(), f"loxo_pdf_fields_demo_{uuid.uuid4().hex[:8]}.sqlite")

from core.database import Base, get_engine, get_session_factory   # noqa: E402
from models.offer_item import OfferItemDB                         # noqa: E402
from models.source_file import SourceFileDB                       # noqa: E402  (register table)
from core.local_ocr import extract_priced_text_offers             # noqa: E402
from workers import processor                                     # noqa: E402

WEEK51 = """De: Paul Judd paul@psatrading.co.uk
Objet: Week 51

Please see below some of this week's offers
Johnnie Walker Black 12 x 1 Ltr x 40% T2 EUR 167.00
1200 cases available ex Loendersloot
Johnnie Walker Black Label 24 x 20cl x 40% T2 EUR 77.80
250 cases available ex Loendersloot
Grey Goose 6 x 1 Ltr x 40% T2 US$ 105.00
400 cases available ex Loendersloot
"""

WHISKY = """De: JVH Global info@jvh-global.com
Objet: WHISKY SPECIALS

Aberfeldy 12yo
6/70/40  GBX REF T2
Exworks Loendersloot
Leadtime: On Stock
360
€ 18,90
€ 113,40
Dimple Golden Selection
6/70/40  REF T2
DAP Loendersloot
Leadtime: 5-10 Days
1260
€ 10,55
€ 63,30
"""


def main():
    Base.metadata.create_all(get_engine())
    print("DATABASE_URL =", os.environ["DATABASE_URL"])
    print("(isolated throwaway database; no AI; no network)\n")

    for fname, text in (("Week 51.pdf", WEEK51), ("WHISKY SPECIALS.pdf", WHISKY)):
        job = "job_" + uuid.uuid4().hex[:8]
        offers = extract_priced_text_offers(text)
        for o in offers:
            o["source_filename"] = fname
            o["uid"] = "uid_" + uuid.uuid4().hex
            processor.save_offer_to_db(o, job)
        print(f"ingested {len(offers)} offer(s) from {fname} through save_offer_to_db")

    db = get_session_factory()()
    rows = db.query(OfferItemDB).all()
    print(f"\nread back {len(rows)} row(s) from the database:\n")
    print(f"  {'product':34s} {'cur':3s} {'price':>7s} {'cust':4s} "
          f"{'qty_case':>8s} {'qty_btl':>7s} {'inco':4s} {'location':12s} lead_time")
    print("  " + "-" * 104)
    for r in rows:
        print(f"  {(r.product_name or '')[:34]:34s} {r.currency or '':3s} "
              f"{(r.price_per_unit or r.price_per_case or 0):7.2f} {r.custom_status or '':4s} "
              f"{('' if r.quantity_case is None else int(r.quantity_case)):>8} "
              f"{('' if r.quantity_bottles is None else int(r.quantity_bottles)):>7} "
              f"{r.incoterm or '':4s} {(r.location or '')[:12]:12s} {r.lead_time or ''}")

    def cov(fname, field):
        rr = [r for r in rows if r.source_filename == fname]
        return sum(1 for r in rr if getattr(r, field) not in (None, "")), len(rr)
    print("\ncoverage (populated / rows):")
    for fname in ("Week 51.pdf", "WHISKY SPECIALS.pdf"):
        q = sum(1 for r in rows if r.source_filename == fname
                and (r.quantity_case or r.quantity_bottles))
        n = sum(1 for r in rows if r.source_filename == fname)
        print(f"  {fname:22s} custom_status {cov(fname,'custom_status')[0]}/{n}  "
              f"lead_time {cov(fname,'lead_time')[0]}/{n}  "
              f"location {cov(fname,'location')[0]}/{n}  quantity {q}/{n}")
    print("\nEvery row is review-gated (needs_manual_review=True); nothing is invented.")


if __name__ == "__main__":
    main()
