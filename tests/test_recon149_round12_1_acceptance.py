"""recon149 regression guard — Samuel round-12.1 acceptance review.

Four deterministic ($0, no AI) fixes verified end-to-end on the real supplier
files and locked here against regression:

  §1  Mixed-PDF duplicate prevention — two offers with the SAME product name but
      DIFFERENT commercial conditions (price/quantity/volume) must BOTH be kept
      for review; only a confirmed identical line is dropped.
  §2  Units per case — a bare "bottle" pack-size column is mapped to
      units_per_case, and a case/bottle-price inconsistency or a collector set is
      flagged for review (Glenfarclas Family Cask Trunk: 50 bottles, case and
      bottle both EUR 63,500).
  §3  OCR quantity accuracy — the bottle/case count is recovered even when an
      ABV / bottle-size sits between it and the price (Dom Pérignon Blanc 2010 →
      127), while a line that truly has no count (Alcodis "…16° (R)") stays None
      and never reads an ABV, age or brand number as a quantity.
  §4  Restore safety — the restore script refuses outright to restore into
      production (see tests/… the subprocess test below).

Fixtures are built in-memory; no network, no cost.
"""
import os
import sys
import shutil
import pathlib
import tempfile
import subprocess

import pytest  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used-in-unit-tests")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import core.local_ocr as lo  # noqa: E402
from core.xlsx_structured import extract_structured_products  # noqa: E402

_REPO = pathlib.Path(__file__).resolve().parent.parent


# ── §1 Mixed-PDF duplicate prevention ────────────────────────────────────────
def test_mixed_pdf_same_name_different_conditions_both_kept():
    """Samuel round-12.1 §1 — an image-table 'Falcon Gin' (120 @ 12.50) and a
    readable text 'Falcon Gin 1L' (150 @ 16.50) share a name but differ on
    price/quantity/volume, so BOTH are kept and the text one is flagged — the
    different commercial conditions are never silently discarded. An identical
    text line (same name/price) IS dropped."""
    ocr = [{"product_name": "Falcon Gin", "price_per_unit": 12.50,
            "quantity_bottles": 120, "currency": "EUR",
            "needs_manual_review": True, "source_type": "image_ocr"}]
    text = ("Falcon Gin, 120 bottles, EUR 12.50 per bottle\n"          # identical → drop
            "Falcon Gin 1L, 150 bottles, EUR 16.50 per bottle\n")      # different → keep
    merged, n_added, warning = lo.reconcile_mixed_pdf(ocr, text)
    assert n_added == 1, merged                      # only the differing line added
    assert len(merged) == 2
    kept = next(o for o in merged if o.get("source_type") == "pdf_text")
    assert kept["price_per_unit"] == 16.5
    assert kept["quantity_bottles"] == 150
    assert kept["unit_volume_ml"] == 1000.0
    assert kept["needs_manual_review"] is True
    assert any("different price/quantity/volume" in f
               for f in kept.get("error_flags", [])), kept.get("error_flags")


def test_mixed_pdf_true_duplicate_dropped():
    """A text line identical in name AND price/quantity to an OCR row is a true
    duplicate and is dropped (no spurious second row)."""
    ocr = [{"product_name": "Zephyr Gin", "price_per_unit": 12.50,
            "quantity_bottles": 150, "source_type": "image_ocr"}]
    text = "Zephyr Gin 70cl, 150 bottles, EUR 12.50 per bottle\n"
    merged, n_added, _ = lo.reconcile_mixed_pdf(ocr, text)
    assert n_added == 0 and len(merged) == 1, merged


def test_same_commercial_offer_helper():
    """The duplicate test is condition-aware, not name-only."""
    a = {"product_name": "Falcon Gin", "price_per_unit": 12.5, "quantity_bottles": 120}
    same = {"product_name": "Falcon Gin", "price_per_unit": 12.5}
    diff_price = {"product_name": "Falcon Gin", "price_per_unit": 16.5}
    diff_qty = {"product_name": "Falcon Gin", "price_per_unit": 12.5, "quantity_bottles": 150}
    diff_name = {"product_name": "Falcon Vodka", "price_per_unit": 12.5}
    assert lo._same_commercial_offer(a, same) is True
    assert lo._same_commercial_offer(a, diff_price) is False
    assert lo._same_commercial_offer(a, diff_qty) is False
    assert lo._same_commercial_offer(a, diff_name) is False


# ── §2 Units per case + collector / price-inconsistency flags ─────────────────
def _pricelist_fixture() -> str:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Blad1"
    ws.append(["Product", "bottle", "content", "alc.vol",
               "Case Price", "Bottle Price", "Euro", "Cases"])
    ws.append(["Aalborg Taffel Akvavit", 6, 70, 45, 31.5, 5.25, "Euro", 20])
    ws.append(["Aberfeldy 12y", 6, 70, 40, 111.0, 18.5, "Euro", 29])
    ws.append(["Glenfarclas Family Cask Trunk (Unique Collectors item)",
               50, 20, 50.61, 63500, 63500, "Euro", 3])
    p = os.path.join(tempfile.mkdtemp(), "PRICELIST test.xlsx")
    wb.save(p)
    return p


def test_bottles_per_case_mapped_to_units_per_case():
    """Samuel round-12.1 §2 — a column simply headed 'bottle' (value 6) is the
    bottles-per-case and is mapped to units_per_case for every row, not dropped."""
    prods = extract_structured_products(_pricelist_fixture())
    assert len(prods) == 3
    assert all(p.get("units_per_case") for p in prods), \
        [p.get("units_per_case") for p in prods]
    assert prods[0]["units_per_case"] == 6.0
    assert prods[0]["unit_volume_ml"] == 700.0        # 70 cl → 700 ml


def test_collector_case_equals_bottle_price_flagged():
    """Samuel round-12.1 §2 — the collector trunk (50 bottles, case == bottle
    price) is flagged for review; ordinary rows (case = unit × pack) are not."""
    prods = extract_structured_products(_pricelist_fixture())
    trunk = next(p for p in prods if "Trunk" in p["product_name"])
    assert trunk["units_per_case"] == 50.0
    assert trunk["needs_manual_review"] is True
    flags = " ".join(trunk.get("error_flags", []))
    assert "inconsistent" in flags and "collector" in flags, flags
    # a normal row must NOT be flagged by this rule
    normal = next(p for p in prods if p["product_name"] == "Aalborg Taffel Akvavit")
    assert not normal.get("needs_manual_review")


# ── §3 OCR quantity accuracy ──────────────────────────────────────────────────
def test_ocr_quantity_recovered_with_abv_and_size_between():
    """Samuel round-12.1 §3 — the count is read even when the ABV and bottle size
    sit between it and the price. Dom Pérignon Blanc 2010 → qty 127, price 297.44,
    and the vintage year is kept in the name (never read as the quantity)."""
    o = lo._parse_line("Dom Pérignon Blanc 2010 12,5% 1,5L 127 297.44")
    assert o is not None
    assert o["quantity_bottles"] == 127
    assert o["price_per_unit"] == 297.44
    assert "2010" in o["product_name"]                 # year kept
    assert "127" not in o["product_name"]              # count stripped


def test_ocr_abv_degrees_not_read_as_quantity():
    """An Alcodis line carries NO count — the ABV in degrees ('16°'), an age
    ('12 YO') and a brand number ('Licor 43') must never be read as a quantity."""
    o = lo._parse_line("2.8743 LICOR LICOR 43 CHOCOLATE 0,70 Litros 16° 7.50")
    assert o is not None
    assert o["quantity_bottles"] is None, o
    assert o["price_per_unit"] == 7.5
    o2 = lo._parse_line("2.10099 WHISKY LAPHROAIG 12 YO 0,70 Litros 46° 23.50")
    assert o2 is not None and o2["quantity_bottles"] is None, o2


# ── §4 Restore safety — never into production ─────────────────────────────────
def test_restore_script_refuses_production():
    """Samuel round-12.1 §4 — restore_db.sh refuses outright (exit 3) when the
    target host is production, and the refusal cannot be bypassed by FORCE=1."""
    script = _REPO / "scripts" / "backup" / "restore_db.sh"
    assert script.exists(), script
    if not shutil.which("bash"):
        pytest.skip("bash not available")
    env = dict(os.environ,
               PROD_DB_HOST="prod-db.example.com",
               TARGET_DATABASE_URL="postgres://u:p@prod-db.example.com:5432/loxo",
               BACKUP_ACCOUNT="dummy", FORCE="1")
    r = subprocess.run(["bash", str(script), "some_dump.dump"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    assert "REFUSING" in r.stderr and "PRODUCTION" in r.stderr
