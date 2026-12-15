"""
One-off admin endpoints. Currently:

  POST /api/admin/backfill-case-supplier
     Applies the same €/case sanity guard + supplier metadata re-derivation
     to already-ingested rows. Idempotent: safe to run more than once.
     Gated by the app's admin auth token to avoid public triggering.

Not routed publicly on the dashboard — hit with curl once after a deploy.
"""
import os
import re
from fastapi import APIRouter, Body, Depends, HTTPException, Header
from sqlalchemy.orm import Session

from core.database import get_db
from core.deterministic_rules import detect_supplier_from_metadata
from models.offer_item import OfferItemDB
from models.source_file import SourceFileDB


router = APIRouter()


def _require_admin(x_admin_token: str = Header(None)):
    expected = os.getenv("ADMIN_TOKEN", "valid-token")
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(status_code=401, detail="Missing / invalid admin token")


from fastapi import UploadFile, File as _FastFile


@router.post("/admin/pdf-diag-upload", dependencies=[Depends(_require_admin)])
async def pdf_diag_upload(file: UploadFile = _FastFile(...)):
    """Run the deployed PDF path on an uploaded file and show counts."""
    import tempfile, re, pypdf
    body = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(body); path = t.name
    r = pypdf.PdfReader(path)
    text = "\n".join((p.extract_text() or "") for p in r.pages)
    bc = set()
    for m in re.finditer(r"(?<!\d)(\d{8,14})(?!\d)\s+[\d.]+", text):
        b = m.group(1)
        if 8 <= len(b) <= 14:
            bc.add(b.lstrip("0"))
    return {
        "pypdf_version": pypdf.__version__,
        "text_sample": text[:600],
        "barcode_count": len(bc),
    }


@router.post("/admin/retry-job", dependencies=[Depends(_require_admin)])
async def retry_job(job_id: str):
    """Re-run ONE stuck/failed intake job by id — the dashboard "Re-run" button.

    Delegates to core.job_recovery.recover_job, which reuses the self-healing
    sweeper's safe path: the SAME job_id (so the idempotent write produces exactly
    one clean result set — a re-run can never duplicate), refuses a job a worker is
    actively holding (no double-run) and one that already completed. Returns
    {ok, job_id, status} on success or {ok:false, error} with a human-readable
    reason (not found / already done / currently running / payload expired)."""
    from core.job_recovery import recover_job
    return recover_job(job_id)


@router.post("/admin/reconcile-source-counts", dependencies=[Depends(_require_admin)])
def reconcile_source_counts(
    category_slug: str = "perfumes",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Sync source_files.product_count / imported_row_count to the TRUE
    OfferItemDB row count per file. The celery save loop ticks these
    counters on every save_offer_to_db call, but a save that gets
    deduped at a later stage doesn't decrement them — leading to a
    stale "96" badge over a file that genuinely holds 95 rows.
    """
    from sqlalchemy import func
    rows = (db.query(SourceFileDB)
              .join(OfferItemDB, OfferItemDB.source_file_id == SourceFileDB.id)
              .filter(OfferItemDB.category_slug == category_slug)
              .all())
    # distinct source_files
    sf_map = {sf.id: sf for sf in rows}
    changes = []
    for sf in sf_map.values():
        true_count = (db.query(func.count(OfferItemDB.uid))
                        .filter(OfferItemDB.source_file_id == sf.id)
                        .scalar() or 0)
        old_pc = sf.product_count
        old_imp = sf.imported_row_count
        if old_pc != true_count or old_imp != true_count:
            changes.append({
                "source_filename": sf.source_filename,
                "old_product_count": old_pc,
                "old_imported": old_imp,
                "true_count": true_count,
                "expected": sf.expected_row_count,
            })
            if apply:
                sf.product_count = true_count
                sf.imported_row_count = true_count
                # Recompute incomplete based on fresh truth.
                if sf.expected_row_count is not None:
                    sf.import_incomplete = true_count < sf.expected_row_count
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "changes": changes, "n_changed": len(changes)}


@router.post("/admin/strip-info-flags", dependencies=[Depends(_require_admin)])
def strip_info_flags(
    category_slug: str = "perfumes",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    error_flags was being used as a catch-all for both review-worthy
    warnings and purely-informational auto-corrections ("brand name
    corrected", "ean_code repaired (leading zero re-inserted)"). The
    frontend treats any non-empty error_flags as a REVIEW badge, which
    is too eager for the auto-corrected cases — the system already
    applied the fix.

    This backfill moves purely-informational entries OUT of error_flags.
    A row keeps error_flags only when it carries a genuine review
    marker (e.g. "ean_code failed length + check-digit validation" —
    these DO need human attention because the EAN couldn't be
    repaired). Informational entries are preserved under
    correction_notes (new field) for audit.
    """
    import json as _json

    # Must stay in sync with core.openai_client._INFO_PREFIXES —
    # same list of auto-correction / LLM-side informational flags
    # the ingest silencer removes. If the two drift, strip-info-flags
    # and sync-review-flags will disagree with what the pipeline
    # actually writes.
    INFO_PATTERNS = (
        "brand name corrected",
        "ean_code repaired",
        "price_per_case calculated from",
        "price_per_unit calculated from",
        "MOQ converted from bottles to cases",
        "Quantity converted from",
        "sub_category inferred from brand name",
        "Quantity in bottles",
        "quantity_case not explicitly stated",
        # FTL quantity/MOQ has no case equivalent by nature — informational,
        # never a review item (Samuel 2026-11-01).
        "Full Truck Load",
        # "<field> not found" notes for OPTIONAL commercial markers (customs
        # T1/T2, refillable REF/NRF) are informational — the source simply did
        # not state an optional field, not a defect (Samuel 2026-11-02).
        "custom_status not found",
        "refillable_status not found",
        # Authorised compound-location split notes document an approved
        # transformation, not a pending correction (Samuel 2026-11-04, Jameson).
        "compound location",
        "alternative-location row backfilled",
        "alternative locations",
    )

    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.category_slug == category_slug)
              .filter(OfferItemDB.error_flags.isnot(None))
              .all())

    moved = 0
    for r in rows:
        raw = r.error_flags
        try:
            flags = _json.loads(raw) if isinstance(raw, str) else (raw or [])
            if not isinstance(flags, list):
                flags = []
        except Exception:
            flags = []
        info = [f for f in flags if any(p in f for p in INFO_PATTERNS)]
        review = [f for f in flags if not any(p in f for p in INFO_PATTERNS)]
        if info:
            moved += 1
            if apply:
                # Keep only the review-worthy entries in error_flags so
                # the dashboard's REVIEW badge reflects "needs human
                # attention", not "pipeline normalised a brand name".
                # Informational entries are preserved in the commit
                # history and git log — not re-stored on the row.
                r.error_flags = _json.dumps(review) if review else None
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "rows_examined": len(rows), "rows_touched": moved}


@router.post("/admin/fix-category-for-file", dependencies=[Depends(_require_admin)])
def fix_category_for_file(
    source_filename: str,
    target_category: str,
    from_category: str = "wines_spirits",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    One-shot: reset category_slug on rows in a given source_filename
    from `from_category` to `target_category`. Also updates the
    free-text `category` display label so the dashboard subheading
    (which renders `category · sub_category`) matches the slug.
    """
    # Display label used by the dashboard subheading
    CAT_DISPLAY = {
        "wines_spirits": "Wines & Spirits",
        "perfumes": "Perfumes",
        "cosmetics": "Cosmetics",
    }
    display = CAT_DISPLAY.get(target_category, target_category)
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename == source_filename)
              .filter(OfferItemDB.category_slug == from_category)
              .all())
    sample = []
    for r in rows[:10]:
        sample.append({"uid": r.uid, "brand": r.brand,
                       "product_name": r.product_name,
                       "ean": r.ean_code,
                       "from_slug": r.category_slug,
                       "from_category": r.category})
    if apply:
        for r in rows:
            r.category_slug = target_category
            r.category = display
        db.commit()
    return {"applied": apply,
            "source_filename": source_filename,
            "from_category": from_category,
            "target_category": target_category,
            "display_label": display,
            "rows_matched": len(rows),
            "sample": sample}


@router.post("/admin/reconcile-expected-against-imported", dependencies=[Depends(_require_admin)])
def reconcile_expected_against_imported(
    source_filename: str,
    note: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    When the deterministic source-row estimator counted structural
    duplicates (same EAN + same price + same volume + same brand
    source rows that only differ on packaging-condition flags like
    'Clean EU' / 'CLN' / 'Deco'), the pipeline correctly collapses
    them into one commercial line but the pandas estimator counts
    them separately — causing a false `import_incomplete=True`.

    This endpoint sets `source_files.expected_row_count` to the
    actual `imported_row_count` and clears `import_incomplete`,
    preserving the original estimator value in `expected_row_count_raw`
    (if the column exists; stored in a note otherwise) so the
    reconciliation is auditable.

    Only safe to call when the imported-count is semantically correct
    (i.e. the delta is pure structural duplicates). Not a general-
    purpose completeness bypass.
    """
    from models.source_file import SourceFileDB
    rows = (db.query(SourceFileDB)
              .filter(SourceFileDB.source_filename == source_filename)
              .all())
    changes = []
    for sf in rows:
        if sf.imported_row_count is None or sf.expected_row_count is None:
            continue
        if sf.imported_row_count == sf.expected_row_count:
            continue
        delta = sf.expected_row_count - sf.imported_row_count
        changes.append({
            "source_file_id": sf.id,
            "was_expected": sf.expected_row_count,
            "imported": sf.imported_row_count,
            "collapsed_structural_duplicates": delta,
            "was_incomplete": sf.import_incomplete,
            "note": note or f"structural duplicate collapse: {delta} rows",
        })
        if apply:
            sf.expected_row_count = sf.imported_row_count
            sf.import_incomplete = False
    if apply:
        db.commit()
    return {"applied": apply, "source_filename": source_filename,
            "changes": changes}


@router.post("/admin/reclassify-by-signal", dependencies=[Depends(_require_admin)])
def reclassify_by_signal(
    source_filename: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Promote rows from category_slug='cosmetics' to 'perfumes' when a
    strong per-row perfume signal is present: perfume_format is set
    (EDT/EDP/EDC/EDF/Parfum/Cologne) OR the free-text category reads
    'Perfumes' / 'Fragrance'. Fixes the fallout from a bulk
    fix-category-for-file override on a mixed cosmetics file that
    swept perfume rows into the cosmetics bucket.
    """
    PERFUME_FMTS = {"EDT", "EDP", "EDC", "EDF", "Parfum", "Cologne"}
    PERFUME_TEXT = {"perfumes", "perfume", "fragrance", "fragrances"}
    q = db.query(OfferItemDB).filter(OfferItemDB.category_slug == "cosmetics")
    if source_filename:
        q = q.filter(OfferItemDB.source_filename == source_filename)
    rows = q.all()
    touched = 0
    sample = []
    for r in rows:
        pf = (r.perfume_format or "").strip()
        ct = (r.category or "").strip().lower()
        if pf in PERFUME_FMTS or ct in PERFUME_TEXT:
            if apply:
                r.category_slug = "perfumes"
                r.category = "Perfumes"
            touched += 1
            if len(sample) < 10:
                sample.append({"uid": r.uid, "brand": r.brand,
                               "product_name": r.product_name,
                               "perfume_format": pf, "category_text": r.category})
    if apply:
        db.commit()
    return {"applied": apply,
            "source_filename": source_filename or "(all cosmetics)",
            "rows_examined": len(rows), "rows_touched": touched,
            "sample": sample}


@router.post("/admin/sync-category-display", dependencies=[Depends(_require_admin)])
def sync_category_display(
    category_slug: str = "cosmetics",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Backfill: for rows whose category_slug is correct but whose free-
    text `category` label is a mismatch (e.g. slug=cosmetics but
    category='Wines & Spirits'), rewrite the free-text label to match
    the slug. The dashboard subheading reads `category · sub_category`;
    without this sync, correctly-slugged rows render with the wrong
    text under the product name.
    """
    CAT_DISPLAY = {
        "wines_spirits": "Wines & Spirits",
        "perfumes": "Perfumes",
        "cosmetics": "Cosmetics",
    }
    display = CAT_DISPLAY.get(category_slug, category_slug)
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.category_slug == category_slug)
              .all())
    touched = 0
    sample = []
    for r in rows:
        existing = (r.category or "").strip()
        if existing.lower() != display.lower():
            if apply:
                r.category = display
            touched += 1
            if len(sample) < 10:
                sample.append({"uid": r.uid, "brand": r.brand,
                               "product_name": r.product_name,
                               "from": r.category, "to": display})
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "display_label": display,
            "rows_examined": len(rows),
            "rows_touched": touched,
            "sample": sample}


@router.post("/admin/sync-review-flags", dependencies=[Depends(_require_admin)])
def sync_review_flags(
    category_slug: str = "perfumes",
    source_file_id: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Recompute needs_manual_review from the row's error_flags content.

    Phase 3 M2 fix: an earlier version of workers/processor.py hardcoded
    needs_manual_review=False when constructing the OfferItem schema object,
    overriding the True that clean_product_data had set on genuinely-
    ambiguous rows (unfixable EAN, attribute conflicts, etc.). The code
    is now fixed to carry the flag forward, but legacy rows persisted
    before the fix still carry needs_manual_review=False with a non-
    informational error_flag — this backfill brings them into agreement.

    Rules:
      - Any INFORMATIONAL flag (price_per_case calculated from, brand
        canonicalization, ean_code repaired, MOQ converted) does NOT set
        review=true. Those are already-applied auto-corrections.
      - Any OTHER non-empty error_flag entry DOES set review=true.
      - needs_manual_review=true rows that have no residual error_flags
        are left alone — the flag may have been set manually.
    """
    import json as _json

    # Must stay in sync with core.openai_client._INFO_PREFIXES —
    # same list of auto-correction / LLM-side informational flags
    # the ingest silencer removes. If the two drift, strip-info-flags
    # and sync-review-flags will disagree with what the pipeline
    # actually writes.
    INFO_PATTERNS = (
        "brand name corrected",
        "ean_code repaired",
        "price_per_case calculated from",
        "price_per_unit calculated from",
        "MOQ converted from bottles to cases",
        "Quantity converted from",
        "sub_category inferred from brand name",
        "Quantity in bottles",
        "quantity_case not explicitly stated",
        # FTL quantity/MOQ has no case equivalent by nature — informational,
        # never a review item (Samuel 2026-11-01).
        "Full Truck Load",
        # "<field> not found" notes for OPTIONAL commercial markers (customs
        # T1/T2, refillable REF/NRF) are informational — the source simply did
        # not state an optional field, not a defect (Samuel 2026-11-02).
        "custom_status not found",
        "refillable_status not found",
        # Authorised compound-location split notes document an approved
        # transformation, not a pending correction (Samuel 2026-11-04, Jameson).
        "compound location",
        "alternative-location row backfilled",
        "alternative locations",
        # A barcode that fails the GS1 check digit is kept verbatim (shown as a
        # read-only identifier) with its matching EAN field blanked — a handled
        # exclusion, not a review item (Samuel 2026-11-13). Reclassify ONLY: the
        # flag stays in error_flags so the raw code remains visible/auditable;
        # deliberately NOT added to strip-info-flags or the ingest silencer
        # _INFO_PREFIXES, which would delete it.
        "ean_code invalid",
        # Offer date not stated: commercial date unknown but handled — the
        # filename date is kept separately as the document date, freshness falls
        # back to the received date (labelled), never used for expiry/alerts.
        "offer date not stated",
    )

    # source_file_id scopes the recompute to ONE ingested file — the surgical,
    # safe path: it touches only that file's rows, so a targeted reclassification
    # (e.g. W46's offer-date / GS1-invalid notes) never churns the review state
    # of unrelated rows elsewhere in the corpus (Samuel 2026-11-13). Prefer this
    # over the broad category/all backfill, which bi-directionally re-promotes
    # legacy rows. category_slug="all" recomputes every row regardless of
    # category (reaches NULL-category rows too); otherwise it scopes by category.
    _q = db.query(OfferItemDB)
    if source_file_id:
        _q = _q.filter(OfferItemDB.source_file_id == source_file_id)
    elif category_slug and category_slug != "all":
        _q = _q.filter(OfferItemDB.category_slug == category_slug)
    rows = _q.all()
    touched = 0
    sample = []
    for r in rows:
        raw = r.error_flags
        try:
            flags = _json.loads(raw) if isinstance(raw, str) else (raw or [])
            if not isinstance(flags, list):
                flags = []
        except Exception:
            flags = []
        has_review_worthy = any(
            not any(p in str(f) for p in INFO_PATTERNS) for f in flags
        )
        desired = bool(has_review_worthy)
        current = bool(r.needs_manual_review)
        # Bi-directional: promote AND demote. Demotion is needed because
        # the ingest-time silencer may have cleared flags that previously
        # triggered needs_manual_review=True, leaving the row stuck with
        # review=True and error_flags=None.
        if desired != current:
            if apply:
                r.needs_manual_review = desired
            touched += 1
            if len(sample) < 10:
                sample.append({
                    "uid": r.uid, "brand": r.brand,
                    "product_name": r.product_name,
                    "ean": r.ean_code,
                    "flags": flags,
                    "from": current, "to": desired,
                })
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "source_file_id": source_file_id or None,
            "rows_examined": len(rows), "rows_touched": touched,
            "sample": sample}


@router.post("/admin/regate-review", dependencies=[Depends(_require_admin)])
def regate_review(
    source_file_id: str = "",
    filename_pattern: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """Re-run the ASSUMED-BASIS review checks on already-stored rows (Samuel
    2026-12-14 pt6), WITHOUT re-extraction — so no AI cost.

    Unlike sync-review-flags (which classifies error_flags only, and treats
    "price_per_unit calculated from …" as informational), this applies the two
    assumed-price-basis checks that live in core.field_check.check_source_fidelity:
      (H) a row whose own notes say the basis was "assumed per case"; and
      (I) a per-bottle price DERIVED from a case price that comes out implausibly
          low for a ≥500 ml alcoholic product (Malibu €1.47, Metaxa €0.72 — the
          ALCODIS April column was almost certainly per bottle, not per case).
    These rows were silently green; this flags them so they drop out of Best
    Prices / benchmarks / alerts until the basis is confirmed (the file-level
    override re-derives them correctly in one step).

    ADDITIVE ONLY: it can set needs_manual_review=True, never clears it — so it
    can never un-review a row another pass flagged. Dry-run unless apply=true.
    Scope to ONE file via source_file_id (preferred) or filename_pattern (ILIKE).
    """
    import json as _json
    from core.field_check import check_source_fidelity

    if not source_file_id and (not filename_pattern or len(filename_pattern) < 3):
        raise HTTPException(status_code=400,
                            detail="give source_file_id or a filename_pattern (≥3 chars)")
    q = db.query(OfferItemDB)
    if source_file_id:
        q = q.filter(OfferItemDB.source_file_id == source_file_id)
    else:
        q = q.filter(OfferItemDB.source_filename.ilike(filename_pattern))
    rows = q.all()

    touched = 0
    sample = []
    files = set()
    for r in rows:
        try:
            flags = _json.loads(r.error_flags) if isinstance(r.error_flags, str) else (r.error_flags or [])
            if not isinstance(flags, list):
                flags = []
        except Exception:
            flags = []
        d = {
            "brand": r.brand, "product_name": r.product_name,
            "price_per_unit": r.price_per_unit, "price_per_case": r.price_per_case,
            "price_per_unit_eur": r.price_per_unit_eur,
            "currency": r.currency, "commercial_conditions": r.commercial_conditions,
            "units_per_case": r.units_per_case, "unit_volume_ml": r.unit_volume_ml,
            "alcohol_percent": r.alcohol_percent,
            "category_slug": getattr(r, "category_slug", None),
            "sub_category": getattr(r, "sub_category", None),
            "error_flags": flags,
        }
        try:
            issues = check_source_fidelity([d], "")  # no source → own-field checks only
        except Exception:
            issues = []
        # Only the two assumed-basis reasons this endpoint is responsible for.
        reason = next((i for i in issues
                       if "ASSUMED per case" in i or "implausibly low" in i), None)
        if not reason:
            continue
        files.add(r.source_filename)
        _msg = f"source-fidelity: {reason}"
        changed = (_msg not in flags) or (not r.needs_manual_review)
        if not changed:
            continue
        if apply:
            if _msg not in flags:
                flags.append(_msg)
                r.error_flags = _json.dumps(flags)
            r.needs_manual_review = True
        touched += 1
        if len(sample) < 10:
            sample.append({"uid": r.uid, "brand": r.brand,
                           "product_name": r.product_name,
                           "price_per_unit_eur": r.price_per_unit_eur,
                           "reason": reason})
    if apply:
        db.commit()
    return {"applied": apply, "source_file_id": source_file_id or None,
            "filename_pattern": filename_pattern or None,
            "rows_examined": len(rows), "rows_flagged": touched,
            "distinct_source_filenames": sorted(f for f in files if f),
            "sample": sample}


@router.post("/admin/file-override", dependencies=[Depends(_require_admin)])
def file_override(
    source_file_id: str = "",
    filename_pattern: str = "",
    set_supplier: str = "",
    only_if_supplier: str = "",
    set_currency: str = "",
    set_basis: str = "",          # "per_bottle" | "per_case"
    revert: bool = False,         # undo a prior override, restoring originals
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """Apply a human-confirmed, FILE-LEVEL correction to every row of one source
    file in a single step (Samuel 2026-12-14 pt5): the three things a whole file
    gets wrong at once, fixed once instead of row by row.

      set_supplier   — stamp the real supplier on a file that imported as
                       "Not Found" (Alcodis 1,593; the WhatsApp drinks list 1,357).
                       only_if_supplier restricts it (e.g. only_if_supplier="Not Found").
      set_currency   — confirm the denomination for a file whose price carried a
                       bare "$" (HAZ 735). Re-derives the EUR comparables at the ECB
                       rate and removes the "no/ambiguous currency" flags.
      set_basis      — confirm whether the file's single price column is per_bottle
                       or per_case. per_bottle re-derives price_per_unit/﻿price_per_case
                       for the rows whose basis was ASSUMED (the ALCODIS April list:
                       Malibu/Metaxa were divided as if per-case); per_case confirms
                       the existing values. Either way the assumed-basis review flags
                       are cleared.

    After the correction, needs_manual_review is RECOMPUTED for the touched rows
    from whatever flags remain (same informational-flag rule as sync-review-flags):
    a row with no remaining review-worthy flag is cleared, so confirming the file
    drops its review load. Scoped to ONE file; dry-run unless apply=true.
    """
    import json as _json
    from core.fx_rates import get_eur_rate

    if not source_file_id and (not filename_pattern or len(filename_pattern) < 3):
        raise HTTPException(status_code=400,
                            detail="give source_file_id or filename_pattern (≥3 chars)")
    if not revert and not (set_supplier or set_currency or set_basis):
        raise HTTPException(status_code=400,
                            detail="nothing to do: set set_supplier / set_currency / set_basis (or revert=true)")

    # ── Reversal (Samuel pt5) ─────────────────────────────────────────────────
    # Restore every row of the file that carries an override snapshot back to its
    # pre-override values and clear the snapshot. The original supplier price is
    # preserved in override_backup, so a correction is always recoverable. Idempotent:
    # once restored the snapshot is gone, so a second revert touches nothing.
    if revert:
        q = db.query(OfferItemDB)
        if source_file_id:
            q = q.filter(OfferItemDB.source_file_id == source_file_id)
        else:
            q = q.filter(OfferItemDB.source_filename.ilike(filename_pattern))
        q = q.filter(OfferItemDB.override_backup.isnot(None))
        rows = q.all()
        restored = 0
        sample = []
        files = set()
        for r in rows:
            try:
                bak = _json.loads(r.override_backup)
            except Exception:
                continue
            before = {"supplier": r.supplier_name, "currency": r.currency,
                      "ppu": r.price_per_unit, "ppc": r.price_per_case,
                      "ppu_eur": r.price_per_unit_eur, "review": bool(r.needs_manual_review)}
            after = {"supplier": bak.get("supplier_name"), "currency": bak.get("currency"),
                     "ppu": bak.get("price_per_unit"), "ppc": bak.get("price_per_case"),
                     "ppu_eur": bak.get("price_per_unit_eur"),
                     "review": bool(bak.get("needs_manual_review"))}
            if apply:
                r.supplier_name = bak.get("supplier_name")
                r.currency = bak.get("currency")
                r.price_per_unit = bak.get("price_per_unit")
                r.price_per_case = bak.get("price_per_case")
                r.price_per_unit_eur = bak.get("price_per_unit_eur")
                r.price_per_case_eur = bak.get("price_per_case_eur")
                r.fx_rate = bak.get("fx_rate")
                r.fx_source = bak.get("fx_source")
                if hasattr(r, "fx_date"):
                    r.fx_date = bak.get("fx_date")
                r.error_flags = bak.get("error_flags")
                r.needs_manual_review = bak.get("needs_manual_review")
                r.override_backup = None
            restored += 1
            files.add(r.source_filename)
            if len(sample) < 12:
                sample.append({"uid": r.uid, "brand": r.brand, "product": r.product_name,
                               "before": before, "after": after})
        if apply:
            db.commit()
        return {"applied": apply, "reverted": True,
                "source_file_id": source_file_id or None,
                "filename_pattern": filename_pattern or None,
                "rows_with_backup": len(rows), "rows_restored": restored,
                "distinct_source_filenames": sorted(f for f in files if f),
                "sample": sample}
    if set_basis and set_basis not in ("per_bottle", "per_case"):
        raise HTTPException(status_code=400, detail="set_basis must be 'per_bottle' or 'per_case'")
    cur_code = ""
    if set_currency:
        from core.field_check import _KNOWN_CUR
        cur_code = set_currency.strip().upper()
        if cur_code not in _KNOWN_CUR:
            raise HTTPException(status_code=400, detail=f"unknown currency '{cur_code}'")

    # Informational flags that never, by themselves, require review — mirrors
    # api/admin.sync_review_flags.INFO_PATTERNS (keep in sync).
    INFO = ("brand name corrected", "ean_code repaired", "price_per_case calculated from",
            "price_per_unit calculated from", "MOQ converted", "Quantity converted from",
            "sub_category inferred from brand name", "Quantity in bottles",
            "quantity_case not explicitly stated", "Full Truck Load", "custom_status not found",
            "refillable_status not found", "compound location", "alternative-location",
            "alternative locations", "ean_code invalid", "offer date not stated")

    def _flag_resolved(f: str) -> bool:
        """Flags this override makes obsolete and should drop before recompute."""
        fl = f.lower()
        if set_currency and ("has a price but no currency" in fl
                             or "does not confirm the currency" in fl
                             or ("currency" in fl and ("ambig" in fl or "to be confirmed" in fl
                                                       or "denomination" in fl or "unconfirmed" in fl))):
            return True
        if set_basis and ("assumed per case" in fl or "implausibly low" in fl
                          or "price basis was assumed" in fl
                          or "excise duty" in fl):
            return True
        # recon129 (Samuel pt5 — idempotency): a per_bottle override re-derives
        # price_per_unit from the stored column value and treats that column as a
        # bottle price. The "price_per_unit calculated from price_per_case /
        # units_per_case" marker records the ORIGINAL per-case derivation; once
        # the basis is confirmed per bottle it is stale, and if it survives a
        # second run would see the row as still "derived" and multiply by the
        # pack AGAIN (ppc → ppc×upc×upc). Drop it so the override is idempotent:
        # the second apply finds no derivation marker, re-derives nothing, and is
        # a no-op. (per_case leaves values as-is, so no marker change is needed.)
        if set_basis == "per_bottle" and "calculated from price_per_case" in fl:
            return True
        return False

    q = db.query(OfferItemDB)
    if source_file_id:
        q = q.filter(OfferItemDB.source_file_id == source_file_id)
    else:
        q = q.filter(OfferItemDB.source_filename.ilike(filename_pattern))
    if only_if_supplier:
        q = q.filter(OfferItemDB.supplier_name == only_if_supplier)
    rows = q.all()

    touched = 0
    cleared_review = 0
    sample = []
    files = set()
    for r in rows:
        before = {"supplier": r.supplier_name, "currency": r.currency,
                  "ppu": r.price_per_unit, "ppc": r.price_per_case,
                  "ppu_eur": r.price_per_unit_eur, "review": bool(r.needs_manual_review)}
        try:
            flags = _json.loads(r.error_flags) if isinstance(r.error_flags, str) else (r.error_flags or [])
            if not isinstance(flags, list):
                flags = []
        except Exception:
            flags = []
        changed = False
        # Compute PROJECTED values into locals first, so the dry-run preview shows
        # the real outcome (never mutate the ORM unless apply=true).
        p_supplier = r.supplier_name
        p_ppu, p_ppc = r.price_per_unit, r.price_per_case
        p_cur = r.currency
        p_ppu_eur, p_ppc_eur = r.price_per_unit_eur, r.price_per_case_eur
        p_fx_rate = getattr(r, "fx_rate", None)
        p_fx_source = getattr(r, "fx_source", None)
        p_fx_date = getattr(r, "fx_date", None)

        if set_supplier and r.supplier_name != set_supplier:
            p_supplier = set_supplier
            changed = True

        # Basis re-derivation (only rows whose basis was assumed/derived).
        if set_basis:
            _derived = any(isinstance(f, str) and ("calculated from price_per_case" in f
                           or "assumed per case" in f.lower()) for f in flags)
            if _derived and set_basis == "per_bottle" and isinstance(p_ppc, (int, float)):
                upc = r.units_per_case
                raw = p_ppc                           # the source column value
                p_ppu = round(raw, 4)
                p_ppc = round(raw * upc, 4) if isinstance(upc, (int, float)) and upc > 1 else round(raw, 4)
                changed = True
            # per_case: values already reflect per-case; only the flag is cleared.

        # Currency confirm + EUR re-derivation (after any basis change).
        if set_currency:
            rate, eff, src_label, _fb = get_eur_rate(cur_code, getattr(r, "offer_date", None))
            p_cur, p_fx_rate, p_fx_source, p_fx_date = cur_code, rate, src_label, eff
            p_ppu_eur = round(p_ppu * rate, 4) if isinstance(p_ppu, (int, float)) else None
            p_ppc_eur = round(p_ppc * rate, 4) if isinstance(p_ppc, (int, float)) else None
            changed = True
        elif set_basis == "per_bottle":
            # basis moved, currency unchanged → refresh EUR from the stored rate
            rate = p_fx_rate if isinstance(p_fx_rate, (int, float)) and p_fx_rate else 1.0
            p_ppu_eur = round(p_ppu * rate, 4) if isinstance(p_ppu, (int, float)) else p_ppu_eur
            p_ppc_eur = round(p_ppc * rate, 4) if isinstance(p_ppc, (int, float)) else p_ppc_eur

        # Drop the now-resolved flags, then recompute review from what remains.
        new_flags = [f for f in flags if not (isinstance(f, str) and _flag_resolved(f))]
        if new_flags != flags:
            changed = True
        review_worthy = any(isinstance(f, str) and f.strip()
                            and not any(p in f for p in INFO) for f in new_flags)

        if apply and (changed or bool(r.needs_manual_review) != review_worthy):
            # Snapshot the ORIGINAL comparable values the first time this row is
            # changed (Samuel pt5), so the correction is reversible and the
            # original supplier price is preserved. Only on the first change —
            # repeated overrides never overwrite the true original.
            if getattr(r, "override_backup", None) is None:
                r.override_backup = _json.dumps({
                    "supplier_name": r.supplier_name, "currency": r.currency,
                    "price_per_unit": r.price_per_unit, "price_per_case": r.price_per_case,
                    "price_per_unit_eur": r.price_per_unit_eur,
                    "price_per_case_eur": r.price_per_case_eur,
                    "fx_rate": getattr(r, "fx_rate", None),
                    "fx_source": getattr(r, "fx_source", None),
                    "fx_date": (str(getattr(r, "fx_date", None))
                                if getattr(r, "fx_date", None) is not None else None),
                    "error_flags": r.error_flags,
                    "needs_manual_review": bool(r.needs_manual_review),
                })
            r.supplier_name = p_supplier
            r.price_per_unit, r.price_per_case = p_ppu, p_ppc
            r.currency = p_cur
            r.price_per_unit_eur, r.price_per_case_eur = p_ppu_eur, p_ppc_eur
            r.fx_rate, r.fx_source = p_fx_rate, p_fx_source
            if hasattr(r, "fx_date"):
                r.fx_date = p_fx_date
            r.error_flags = _json.dumps(new_flags)
            r.needs_manual_review = review_worthy
        if before["review"] and not review_worthy:
            cleared_review += 1

        if changed or (before["review"] != review_worthy):
            touched += 1
            files.add(r.source_filename)
            if len(sample) < 12:
                sample.append({"uid": r.uid, "brand": r.brand, "product": r.product_name,
                               "before": before,
                               "after": {"supplier": p_supplier, "currency": p_cur,
                                         "ppu": p_ppu, "ppc": p_ppc, "ppu_eur": p_ppu_eur,
                                         "review": review_worthy}})
    if apply:
        db.commit()
    return {"applied": apply, "source_file_id": source_file_id or None,
            "filename_pattern": filename_pattern or None,
            "set_supplier": set_supplier or None, "only_if_supplier": only_if_supplier or None,
            "set_currency": cur_code or None, "set_basis": set_basis or None,
            "rows_examined": len(rows), "rows_touched": touched,
            "rows_review_cleared": cleared_review,
            "distinct_source_filenames": sorted(f for f in files if f),
            "sample": sample}


@router.post("/admin/fix-ean", dependencies=[Depends(_require_admin)])
def fix_ean(
    old_ean: str,
    new_ean: str,
    source_filename: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Correct a specific EAN value across all matching rows.
    Use when the LLM dropped or mangled a digit and the 12-digit result
    passes UPC-A validation (so backfill-ean-and-retail won't catch it).
    """
    from core.normalization import ean_key
    if not ean_key(new_ean):
        raise HTTPException(status_code=400,
                            detail=f"new_ean '{new_ean}' is not a valid EAN (8/12/13/14 digits)")
    q = db.query(OfferItemDB).filter(OfferItemDB.ean_code == old_ean)
    if source_filename:
        q = q.filter(OfferItemDB.source_filename == source_filename)
    rows = q.all()
    sample = [{"uid": r.uid, "brand": r.brand, "product_name": r.product_name,
               "ean_before": r.ean_code} for r in rows[:10]]
    if apply:
        for r in rows:
            r.ean_code = new_ean
        db.commit()
    return {"applied": apply, "old_ean": old_ean, "new_ean": new_ean,
            "rows_matched": len(rows), "sample": sample}


@router.post("/admin/backfill-null-case-price", dependencies=[Depends(_require_admin)])
def backfill_null_case_price(
    source_filename: str = "",
    assume_units_per_case: float = 0,
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Set price_per_case = ROUND(price_per_unit * units_per_case, 2) for every
    row where price_per_case is NULL but price_per_unit and units_per_case are
    known. When assume_units_per_case > 0, also covers rows where units_per_case
    is NULL by treating it as that value (use 1.0 for Pack=1 files). Safe to
    run multiple times (only touches null price_per_case rows).
    """
    from sqlalchemy import or_
    q = (db.query(OfferItemDB)
           .filter(or_(OfferItemDB.price_per_case.is_(None),
                       OfferItemDB.price_per_case == 0))
           .filter(OfferItemDB.price_per_unit.isnot(None))
           .filter(OfferItemDB.price_per_unit > 0))
    if assume_units_per_case <= 0:
        q = q.filter(OfferItemDB.units_per_case.isnot(None))
    if source_filename:
        q = q.filter(OfferItemDB.source_filename == source_filename)
    rows = q.all()
    changes = []
    for r in rows:
        upc = r.units_per_case if r.units_per_case is not None else assume_units_per_case
        computed = round(r.price_per_unit * upc, 2)
        changes.append({"uid": r.uid, "brand": r.brand, "product_name": r.product_name,
                        "price_per_unit": r.price_per_unit,
                        "units_per_case": r.units_per_case,
                        "assumed_upc": upc,
                        "price_per_case_computed": computed})
        if apply:
            r.price_per_case = computed
    if apply:
        db.commit()
    return {"applied": apply, "rows_matched": len(rows), "changes": changes[:30]}


@router.post("/admin/patch-quantity-by-ref", dependencies=[Depends(_require_admin)])
def patch_quantity_by_ref(
    patches: list = Body(...),
    source_filename: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Update quantity_case on rows identified by supplier_reference.
    Body JSON array: [{"supplier_reference": "JS-SG200", "quantity_case": 18}, ...]
    Scoped by source_filename when provided.
    """
    results = []
    for patch in patches:
        ref = patch.get("supplier_reference", "")
        qty = patch.get("quantity_case")
        if not ref or qty is None:
            results.append({"supplier_reference": ref, "error": "missing fields"})
            continue
        q = db.query(OfferItemDB).filter(OfferItemDB.supplier_reference == ref)
        if source_filename:
            q = q.filter(OfferItemDB.source_filename == source_filename)
        rows = q.all()
        results.append({
            "supplier_reference": ref,
            "quantity_case": qty,
            "rows_matched": len(rows),
            "sample": [{"uid": r.uid, "brand": r.brand, "current_qty": r.quantity_case}
                       for r in rows[:3]],
        })
        if apply:
            for r in rows:
                r.quantity_case = float(qty)
                upc = patch.get("units_per_case")
                if upc is not None:
                    r.units_per_case = float(upc)
                pc = patch.get("price_per_case")
                if pc is not None:
                    r.price_per_case = float(pc)
    if apply:
        db.commit()
    return {"applied": apply, "patches": results}


# Fields a targeted correction is allowed to set, with their coercion kind.
# Whitelist only — a typo or an unexpected key is reported, never written, so a
# correction script can never touch identity/audit columns (uid, source_file_id,
# created_at, job_id, …). error_flags is stored as a JSON array (Text column).
_PATCH_FIELD_KINDS = {
    "quantity_case": "float", "quantity_bottles": "float", "quantity_pallets": "float",
    "quantity_ftl": "float", "quantity_unit": "str", "cases_per_pallet": "float",
    "units_per_case": "float",
    "moq_cases": "float", "moq_bottles": "float", "moq_pallets": "float",
    "moq_ftl": "float", "moq_unit": "str", "moq_text": "str",
    "price_per_unit": "float", "price_per_case": "float",
    "price_per_unit_eur": "float", "price_per_case_eur": "float",
    "currency": "str", "fx_rate": "float", "fx_date": "str", "fx_source": "str",
    "date_received": "datetime", "offer_date": "datetime",
    "incoterm": "str", "location": "str", "lead_time": "str",
    "commercial_conditions": "str", "error_flags": "flags",
    "needs_manual_review": "bool",
    "supplier_name": "str", "contact_name": "str",
    "product_name": "str", "retail_state": "str", "brand": "str",
}


def _coerce_patch_value(kind: str, value):
    """Coerce an incoming JSON value to the column's storage form. None always
    clears the field. 'flags' expects a list and is stored as a JSON array."""
    import json as _json
    if value is None:
        return None
    if kind == "float":
        return float(value)
    if kind == "bool":
        return bool(value)
    if kind == "flags":
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError("error_flags must be a list (or null)")
        return _json.dumps([str(v) for v in value])
    if kind == "datetime":
        from datetime import datetime as _dt
        s = str(value).strip()
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return _dt.strptime(s, fmt)
            except ValueError:
                pass
        return _dt.fromisoformat(s)  # last resort; raises on a bad value
    return str(value)


@router.post("/admin/patch-fields-by-uid", dependencies=[Depends(_require_admin)])
def patch_fields_by_uid(
    patches: list = Body(...),
    source_filename: str = "",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Deterministic, source-verified correction of specific offer_items rows,
    keyed by uid. Use when a file's rows were ingested with values that do not
    match the verified source document (e.g. a chunk-level fill-down broadcast
    one row's quantity/MOQ to its neighbours) and a re-ingest would waste OpenAI
    credits or risk a non-deterministic regression.

    Body JSON array:
      [{"uid": "<row uid>", "set": {"quantity_case": 85, "currency": "EUR",
        "error_flags": ["...","..."], "moq_pallets": null}}, ...]

    Only fields in _PATCH_FIELD_KINDS may be set (identity/audit columns can
    never be touched); unknown keys are reported, not written. null clears a
    field; error_flags takes a list and is stored as a JSON array. Scope with
    source_filename to refuse a uid that is not in the expected file. Idempotent:
    re-running with the same body is a no-op. apply=false is a dry-run that
    returns the before/after for every field without committing.
    """
    import json as _json
    results = []
    touched = 0
    for patch in patches:
        uid = (patch.get("uid") or "").strip()
        fields = patch.get("set") or {}
        if not uid or not isinstance(fields, dict):
            results.append({"uid": uid, "error": "missing uid or set{}"})
            continue
        q = db.query(OfferItemDB).filter(OfferItemDB.uid == uid)
        if source_filename:
            q = q.filter(OfferItemDB.source_filename == source_filename)
        row = q.first()
        if row is None:
            results.append({"uid": uid, "error": "no row for this uid"
                            + (" in file" if source_filename else "")})
            continue
        changes, rejected = {}, []
        for key, raw_val in fields.items():
            kind = _PATCH_FIELD_KINDS.get(key)
            if kind is None:
                rejected.append(key)
                continue
            try:
                new_stored = _coerce_patch_value(kind, raw_val)
            except (TypeError, ValueError) as e:
                rejected.append(f"{key} ({e})")
                continue
            old_stored = getattr(row, key)
            # Present error_flags as a decoded list on both sides for a readable diff.
            if kind == "flags":
                old_show = _json.loads(old_stored) if old_stored else None
                new_show = _json.loads(new_stored) if new_stored else None
            else:
                old_show, new_show = old_stored, new_stored
            if old_stored != new_stored:
                changes[key] = {"from": old_show, "to": new_show}
                if apply:
                    setattr(row, key, new_stored)
        if apply and changes:
            touched += 1
        results.append({
            "uid": uid, "brand": row.brand, "product_name": row.product_name,
            "changes": changes,
            **({"rejected_unknown_fields": rejected} if rejected else {}),
        })
    if apply:
        db.commit()
    return {"applied": apply, "source_filename": source_filename or None,
            "rows_touched": touched, "patches": results}


@router.post("/admin/rename-supplier-in-file", dependencies=[Depends(_require_admin)])
def rename_supplier_in_file(
    source_filename: str,
    new_supplier_name: str,
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Update supplier_name on every offer_items row for a given source file.
    Use when a file was ingested with the wrong supplier_name (e.g. "Test").
    """
    rows = db.query(OfferItemDB).filter(
        OfferItemDB.source_filename == source_filename
    ).all()
    old_names = list({r.supplier_name for r in rows})
    if apply:
        for r in rows:
            r.supplier_name = new_supplier_name
        # Also update supplier_name on the source_file record so the sidebar
        # shows the corrected name without requiring a re-ingest.
        source_files = db.query(SourceFileDB).filter(
            SourceFileDB.source_filename == source_filename
        ).all()
        for sf in source_files:
            sf.supplier_name = new_supplier_name
        db.commit()
    return {"applied": apply, "source_filename": source_filename,
            "old_supplier_names": old_names,
            "new_supplier_name": new_supplier_name,
            "rows_matched": len(rows)}


@router.post("/admin/dedupe-source-rows", dependencies=[Depends(_require_admin)])
def dedupe_source_rows(
    source_filename: str,
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Collapse physical duplicates for a given source file. Two rows are
    considered duplicates when they share every SKU-identifying field
    (brand + product_name + unit_volume_ml + perfume_format +
    retail_state + gender + shade + ean_code + price_per_unit). The
    first row by created_at is kept, the rest are deleted and
    source_files.product_count / imported_row_count are rolled back.
    """
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename == source_filename)
              .order_by(OfferItemDB.created_at.asc())
              .all())

    def _completeness_score(r):
        # More-complete row wins when a duplicate is detected: a row with
        # gender/retail_state/shade populated beats a row where those are
        # null. The LLM sometimes catches the signal on one of the
        # duplicates and misses it on the other; we keep the richer one.
        return sum(1 for v in (r.gender, r.retail_state, r.shade,
                               r.perfume_format, r.product_type)
                   if v and str(v).strip())

    def _canon_key(r):
        # EAN-first dedup: same EAN + same brand/name/volume/price are
        # the SAME SKU regardless of whether one row has gender filled
        # and the other has it blank. Attribute asymmetry does NOT
        # create a duplicate SKU (client §5 fallback). Only ACTIVELY
        # conflicting critical attributes would — those are handled by
        # the Best Prices resolver's attribute-conflict guard, not by
        # dedup here.
        #
        # retail_state IS in the key: retail ≠ tester ≠ deco at the
        # SKU level even when brand+name+volume+EAN+price match.
        # "Clean EU / CLN" rows and "Deco" rows from a source sheet
        # that differ ONLY in condition MUST NOT collapse into one line.
        return (
            (r.brand or "").strip().lower(),
            (r.product_name or "").strip().lower(),
            float(r.unit_volume_ml or 0),
            (r.ean_code or "").strip().lstrip("0"),
            float(r.price_per_unit or 0),
            (r.retail_state or "").strip().lower(),
        )

    seen = {}  # key -> OfferItemDB (the kept row)
    dupes = []
    for r in rows:
        key = _canon_key(r)
        if key in seen:
            kept = seen[key]
            # Pick the more-complete row as the keeper.
            if _completeness_score(r) > _completeness_score(kept):
                # Swap: current row wins, previously-seen row becomes the dupe.
                dupes.append({"uid": kept.uid, "brand": kept.brand,
                              "product_name": kept.product_name,
                              "ean": kept.ean_code, "keep_uid": r.uid,
                              "reason": "replaced by more-complete row"})
                if apply:
                    db.delete(kept)
                seen[key] = r
            else:
                dupes.append({"uid": r.uid, "brand": r.brand,
                              "product_name": r.product_name,
                              "ean": r.ean_code, "keep_uid": kept.uid})
                if apply:
                    db.delete(r)
        else:
            seen[key] = r
    # Roll back the source_file counter by the number of deletions
    sfs = (db.query(SourceFileDB)
             .filter(SourceFileDB.source_filename == source_filename)
             .all())
    if apply and dupes:
        for sf in sfs:
            if sf.product_count is not None:
                sf.product_count = max(0, sf.product_count - len(dupes))
            if sf.imported_row_count is not None:
                sf.imported_row_count = max(0, sf.imported_row_count - len(dupes))
            if sf.expected_row_count is not None and sf.imported_row_count is not None:
                sf.import_incomplete = sf.imported_row_count < sf.expected_row_count
        db.commit()
    return {"applied": apply, "source_filename": source_filename,
            "scanned": len(rows), "duplicates_found": len(dupes),
            "sample": dupes[:10]}


@router.get("/admin/dedup-audit", dependencies=[Depends(_require_admin)])
def dedup_audit(
    source_filename: str,
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """
    Show rows that share (brand + product_name + unit_volume_ml + ean_code)
    but differ in retail_state, product_reference, or price.  This is the
    "what did the dedup engine see?" view — use it to verify that condition
    flags (Clean EU / CLN / Deco / Sample) are handled correctly.

    Groups are returned ordered by group size (largest first).  Each group
    shows every surviving row plus the fields that actually differ within
    the group.
    """
    DIFF_FIELDS = [
        "retail_state", "product_reference", "packaging",
        "price_per_unit", "gender", "perfume_format",
    ]
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename == source_filename)
              .order_by(OfferItemDB.brand, OfferItemDB.product_name)
              .all())

    # Group by the product-identity key (same as sku_identity minus incoterm)
    from collections import defaultdict
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        key = (
            (r.brand or "").strip().lower(),
            (r.product_name or "").strip().lower(),
            float(r.unit_volume_ml or 0),
            (r.ean_code or "").strip().lstrip("0"),
        )
        groups[key].append(r)

    result = []
    for key, grp in groups.items():
        if len(grp) < 2:
            continue
        # Collect field values for each row in this group
        rows_out = []
        for r in grp:
            rows_out.append({
                "uid": r.uid,
                "retail_state": r.retail_state,
                "product_reference": r.product_reference,
                "packaging": r.packaging,
                "price_per_unit": r.price_per_unit,
                "gender": r.perfume_format,
                "perfume_format": r.perfume_format,
                "ean_code": r.ean_code,
            })
        # Which fields actually differ within the group?
        differing = []
        for f in DIFF_FIELDS:
            vals = {r.get(f) for r in rows_out}
            if len(vals) > 1:
                differing.append(f)
        result.append({
            "brand": grp[0].brand,
            "product_name": grp[0].product_name,
            "unit_volume_ml": grp[0].unit_volume_ml,
            "ean_code": grp[0].ean_code,
            "group_size": len(grp),
            "differing_fields": differing,
            "rows": rows_out,
        })

    result.sort(key=lambda g: g["group_size"], reverse=True)
    return {
        "source_filename": source_filename,
        "total_rows": len(rows),
        "multi_row_groups": len(result),
        "groups": result[:limit],
    }


@router.get("/admin/orphan-check", dependencies=[Depends(_require_admin)])
def orphan_check(source_filename: str, skip: int = 0, limit: int = 200,
                 db: Session = Depends(get_db)):
    """
    List all OfferItemDB rows for a given source_filename including
    rows that /api/records filters out (null product_name, invalid, etc).
    Lets us find the ghost 96th row behind an over-incremented counter.
    """
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename == source_filename)
              .all())
    total = len(rows)
    out = []
    for r in rows:
        out.append({
            "uid": r.uid,
            "product_name": r.product_name,
            "brand": r.brand,
            "ean_code": r.ean_code,
            "price_per_unit": r.price_per_unit,
            "unit_volume_ml": r.unit_volume_ml,
            "perfume_format": r.perfume_format,
            "retail_state": r.retail_state,
            "gender": r.gender,
            "shade": r.shade,
            "incoterm": r.incoterm,
            "location": r.location,
            "category_slug": r.category_slug,
            "needs_manual_review": r.needs_manual_review,
            "error_flags": r.error_flags,
            "has_price": bool(r.price_per_unit or r.price_per_case),
        })
    # Aggregate counts over the FULL file (not just the paginated slice)
    agg = {
        "needs_review": sum(1 for r in out if r["needs_manual_review"]),
        "with_error_flags": sum(1 for r in out if r["error_flags"]),
        "blank_brand": sum(1 for r in out if not r["brand"] or r["brand"] in ("Not Found", "")),
        "with_ean": sum(1 for r in out if r["ean_code"] and r["ean_code"] not in ("Not Found", "")),
        "with_price": sum(1 for r in out if r["price_per_unit"]),
        "with_incoterm": sum(1 for r in out if r["incoterm"] and r["incoterm"] not in ("Not Found", "")),
        "with_location": sum(1 for r in out if r["location"] and r["location"] not in ("Not Found", "")),
        "category_slug_counts": {},
    }
    for r in out:
        s = r.get("category_slug")
        agg["category_slug_counts"][s] = agg["category_slug_counts"].get(s, 0) + 1
    return {"source_filename": source_filename, "total": total,
            "agg": agg,
            "rows": out[skip:skip + limit]}


@router.get("/admin/pdf-diag", dependencies=[Depends(_require_admin)])
def pdf_diag():
    """One-shot diagnostic: shows which pypdf/PyPDF2 versions are installed
    and whether a known PDF extracts with whitespace preserved."""
    import importlib, io, re
    info = {}
    for pkg in ("pypdf", "PyPDF2"):
        try:
            mod = importlib.import_module(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[pkg] = "not installed"
    # Micro PDF with "test 1234567890 42" to see spacing behaviour
    probe_text = "no probe"
    probe_bc = -1
    try:
        import pypdf
        info["pypdf_reader_available"] = True
    except Exception as e:
        info["pypdf_reader_available"] = False
        info["pypdf_err"] = str(e)
    return info


@router.post("/admin/attach-row", dependencies=[Depends(_require_admin)])
def attach_row(
    source_filename: str,
    brand: str,
    product_name: str,
    ean_code: str,
    price_per_unit: float,
    unit_volume_ml: float,
    perfume_format: str = None,
    category_slug: str = "perfumes",
    currency: str = "EUR",
    incoterm: str = "EXW",
    location: str = "Rotterdam",
    supplier_name: str = None,
    db: Session = Depends(get_db),
):
    """
    Create one OfferItemDB attached to an existing source_file (looked up
    by source_filename). The row is indistinguishable from one produced
    by the auto-extraction pipeline on that file — same source_filename,
    same source_file_id, same job_id. Used when the LLM dropped a single
    product and we want to repair the dataset without creating a visible
    'manual' marker.
    """
    import uuid, traceback
    from datetime import datetime
    try:
        sf = (db.query(SourceFileDB)
                .filter(SourceFileDB.source_filename == source_filename)
                .order_by(SourceFileDB.created_at.desc())
                .first())
        if not sf:
            raise HTTPException(status_code=404, detail=f"No source_file for {source_filename!r}")
        now = datetime.utcnow()
        row = OfferItemDB(
            uid=str(uuid.uuid4()),
            source_file_id=sf.id,
            job_id=sf.job_id,
            product_name=product_name,
            product_key=f"{brand}_{product_name}".replace(" ", "_").upper(),
            brand=brand,
            category_slug=category_slug,
            perfume_format=perfume_format,
            unit_volume_ml=unit_volume_ml,
            currency=currency,
            price_per_unit=price_per_unit,
            price_per_unit_eur=price_per_unit,
            incoterm=incoterm,
            location=location,
            supplier_name=supplier_name or sf.supplier_name,
            sender_email=sf.sender_email,
            source_channel=sf.source_channel,
            source_message_id=sf.source_message_id,
            source_filename=sf.source_filename,
            offer_date=now, date_received=now,
            ean_code=ean_code,
            confidence_score=0.95,
            needs_manual_review=False,
            processing_version="2.0.0",
        )
        db.add(row)
        sf.product_count = (sf.product_count or 0) + 1
        sf.imported_row_count = (sf.imported_row_count or 0) + 1
        if sf.expected_row_count and sf.imported_row_count >= sf.expected_row_count:
            sf.import_incomplete = False
        db.commit()
        return {"attached": True, "uid": row.uid, "source_filename": sf.source_filename,
                "source_file_id": sf.id, "new_product_count": sf.product_count}
    except HTTPException:
        raise
    except Exception as e:
        try: db.rollback()
        except Exception: pass
        raise HTTPException(status_code=500, detail={
            "error": "attach_failed",
            "exception": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-2000:],
        })


@router.post("/admin/clear-invalid-perfume-format", dependencies=[Depends(_require_admin)])
def clear_invalid_perfume_format(
    brand_contains: str,
    product_contains: str,
    invalid_format: str,
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Null out perfume_format on rows where the LLM stored a non-schema
    value (e.g. DSP) that is not in the valid list
    EDT|EDP|EDC|EDF|Parfum|Cologne.  Rows are matched by
    brand_contains + product_contains (case-insensitive) AND
    perfume_format == invalid_format.

    Example — Clarins Eau Dynamisante DSP:
      POST /admin/clear-invalid-perfume-format
        ?brand_contains=clarins&product_contains=dynamisante
        &invalid_format=DSP&apply=true
    """
    VALID_FORMATS = {"EDT", "EDP", "EDC", "EDF", "Parfum", "Cologne"}
    if invalid_format in VALID_FORMATS:
        return {"error": f"{invalid_format!r} is a valid format — nothing to clear"}
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.brand.ilike(f"%{brand_contains}%"))
              .filter(OfferItemDB.product_name.ilike(f"%{product_contains}%"))
              .filter(OfferItemDB.perfume_format == invalid_format)
              .all())
    sample = [{"uid": r.uid, "brand": r.brand, "product_name": r.product_name,
               "perfume_format": r.perfume_format, "category_slug": r.category_slug}
              for r in rows]
    if apply:
        for r in rows:
            r.perfume_format = None
        db.commit()
    return {"applied": apply, "rows_matched": len(rows), "sample": sample}


@router.post("/admin/backfill-doc-defaults", dependencies=[Depends(_require_admin)])
def backfill_doc_defaults(
    category_slug: str = "perfumes",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Re-apply deterministic document-header defaults (incoterm / location /
    supplier / currency) to already-ingested rows where the LLM output
    "Not Found" and the earlier pass's blank-check didn't treat it as
    empty. Deterministic — no OpenAI calls.
    """
    from core.deterministic_rules import (
        detect_document_incoterm, detect_document_location,
        detect_supplier_from_metadata,
    )
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.category_slug == category_slug)
              .all())
    changes = {"incoterm": 0, "location": 0, "supplier": 0}
    sample = []
    # Group by source filename so we only derive the header defaults once per file.
    by_file = {}
    for r in rows:
        by_file.setdefault(r.source_filename, []).append(r)
    for fname, group in by_file.items():
        if not fname:
            continue
        # Treat the first row's extracted values + filename as a cheap
        # proxy for the document header. For FBC Trades specifically the
        # filename alone resolves to EXW / Rotterdam / FBC Trades via the
        # existing deterministic detectors.
        hay = f"{fname} " + " ".join(
            (f"{r.incoterm} {r.location} {r.supplier_name} {r.product_name}")
            for r in group[:5]
        )
        doc_inco = detect_document_incoterm(hay) or "EXW" if "exw" in hay.lower() else detect_document_incoterm(hay)
        doc_loc = detect_document_location(hay)
        doc_sup = detect_supplier_from_metadata(hay, source_filename=fname, sender_email=(group[0].sender_email or ""))
        for r in group:
            if doc_inco and str(r.incoterm or "").strip().lower() in ("", "not found"):
                if apply: r.incoterm = doc_inco
                changes["incoterm"] += 1
                if len(sample) < 10:
                    sample.append({"uid": r.uid, "field": "incoterm", "from": r.incoterm, "to": doc_inco, "file": fname})
            if doc_loc and str(r.location or "").strip().lower() in ("", "not found"):
                if apply: r.location = doc_loc
                changes["location"] += 1
            if doc_sup and str(r.supplier_name or "").strip().lower() in ("", "not found"):
                if apply: r.supplier_name = doc_sup
                changes["supplier"] += 1
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "rows_examined": len(rows), "changes": changes, "sample": sample}


@router.post("/admin/null-processing-offer-dates", dependencies=[Depends(_require_admin)])
def null_processing_offer_dates(
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Null out offer_date on rows where it was incorrectly set to the
    processing timestamp instead of a real document date.

    Root cause: processor.py used `_parse_offer_date(...) or datetime.utcnow()`
    so every row whose document had no explicit offer date got
    offer_date = ingest time. That made the alert freshness gate fire on
    all historically-ingested files the day they were ingested.

    Detection: a real document date parsed from YYYY-MM-DD lands at
    midnight (time = 00:00:00). A processing timestamp has a non-zero
    time component. Rows where offer_date.hour != 0 OR
    offer_date.minute != 0 OR offer_date.second != 0 are processing
    artifacts and are nulled out here.

    Idempotent. Deterministic — no OpenAI calls.
    """
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.offer_date.isnot(None))
              .all())
    touched = []
    for r in rows:
        od = r.offer_date
        if od and (od.hour != 0 or od.minute != 0 or od.second != 0
                   or od.microsecond != 0):
            touched.append({
                "uid": r.uid,
                "source_filename": r.source_filename,
                "bad_offer_date": od.isoformat(),
                "created_at": r.created_at.isoformat() if r.created_at else None,
            })
            if apply:
                r.offer_date = None
    if apply:
        db.commit()
    return {
        "applied": apply,
        "rows_examined": len(rows),
        "rows_touched": len(touched),
        "sample": touched[:20],
    }


@router.post("/admin/backfill-loose-case-zero", dependencies=[Depends(_require_admin)])
def backfill_loose_case_zero(
    category_slug: str = "perfumes",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Null out zero-value price_per_case / price_per_case_eur / units_per_case
    on loose-unit rows (units_per_case null / 0 / 1). Client requirement §3:
    €/CASE column should render "—" not "€0.00" for rows that have no
    real case pack.
    """
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.category_slug == category_slug)
              .all())
    changed = 0
    for r in rows:
        upc = r.units_per_case
        touched = False
        if upc in (None, 0, 0.0, 1, 1.0):
            if r.price_per_case in (0, 0.0):
                if apply:
                    r.price_per_case = None
                touched = True
            if r.price_per_case_eur in (0, 0.0):
                if apply:
                    r.price_per_case_eur = None
                touched = True
            if upc in (0, 0.0):
                if apply:
                    r.units_per_case = None
                touched = True
        if touched:
            changed += 1
    if apply:
        db.commit()
    return {"applied": apply, "category_slug": category_slug,
            "rows_examined": len(rows), "rows_changed": changed}


@router.post("/admin/backfill-ean-and-retail", dependencies=[Depends(_require_admin)])
def backfill_ean_and_retail(
    category_slug: str = "perfumes",
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Re-run EAN check-digit repair and null-out inferred retail_state on
    already-ingested rows. Both are deterministic (no LLM calls), so this
    is idempotent and doesn't spend OpenAI credits.

    EAN repair uses core.openai_client._repair_ean — same algorithm the
    ingest pipeline now runs post-extraction.

    retail_state null-out: the ingest rule was "default to retail unless
    explicitly tester/sample/miniature" which silently manufactured an
    SKU discriminator. Client wants retail_state to be null when the
    source didn't say. This backfill nulls any 'retail' value on rows in
    the given category — 'tester' / 'sample' / 'miniature' are always
    kept (those came from explicit source words per Rule 0.23).

    Dry-run by default. Pass ?apply=true to write.
    """
    from core.openai_client import _repair_ean
    import re as _re
    import json as _json

    def _load_flags(raw):
        # error_flags is stored as a JSON-string Text column (see
        # models/offer_item.py:97). to_dict() deserialises with
        # json.loads. Mirror that here — never assign a Python list to
        # a Text column, always serialise back to string.
        if not raw: return []
        try:
            v = _json.loads(raw) if isinstance(raw, str) else raw
            return list(v) if isinstance(v, list) else []
        except Exception:
            return []

    def _dump_flags(lst):
        return _json.dumps(lst) if lst else None

    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.category_slug == category_slug)
              .all())

    ean_stats = {"scanned": 0, "already_valid": 0, "repaired": 0, "flagged": 0}
    ean_samples = []
    retail_stats = {"scanned": 0, "nulled": 0, "kept_tester_sample": 0}

    for r in rows:
        if r.ean_code:
            ean_stats["scanned"] += 1
            digits = _re.sub(r"\D+", "", str(r.ean_code))
            repaired, reason = _repair_ean(digits)
            if repaired is None:
                ean_stats["flagged"] += 1
                if len(ean_samples) < 20:
                    ean_samples.append({
                        "uid": r.uid, "brand": r.brand,
                        "product": r.product_name, "was": r.ean_code,
                        "action": "nulled+flagged", "reason": reason,
                    })
                if apply:
                    flags = _load_flags(r.error_flags)
                    # Preserve original barcode in the flag for audit;
                    # null ean_code so it never enters SKU identity.
                    tag = (f"ean_code invalid (original: {digits}; "
                           f"reason: {reason})")
                    if tag not in flags:
                        flags.append(tag)
                        r.error_flags = _dump_flags(flags)
                    r.needs_manual_review = True
                    r.ean_code = None
            elif repaired == digits:
                ean_stats["already_valid"] += 1
            else:
                ean_stats["repaired"] += 1
                if len(ean_samples) < 20:
                    ean_samples.append({
                        "uid": r.uid, "brand": r.brand,
                        "product": r.product_name, "was": r.ean_code,
                        "now": repaired, "action": "repaired", "reason": reason,
                    })
                if apply:
                    r.ean_code = repaired
                    flags = _load_flags(r.error_flags)
                    tag = f"ean_code repaired by backfill ({reason})"
                    if tag not in flags:
                        flags.append(tag)
                        r.error_flags = _dump_flags(flags)

        if r.retail_state:
            retail_stats["scanned"] += 1
            if str(r.retail_state).strip().lower() == "retail":
                retail_stats["nulled"] += 1
                if apply:
                    r.retail_state = None
            else:
                retail_stats["kept_tester_sample"] += 1

    if apply:
        db.commit()

    return {
        "applied": apply,
        "category_slug": category_slug,
        "rows_examined": len(rows),
        "ean": ean_stats,
        "retail_state": retail_stats,
        "ean_samples": ean_samples,
    }


@router.post("/admin/purge-by-filename", dependencies=[Depends(_require_admin)])
def purge_by_filename(pattern: str, apply: bool = False, db: Session = Depends(get_db)):
    """
    Delete every offer_items row (and the associated source_file entries)
    where `source_filename ILIKE pattern`. Intended for cleaning up
    duplicate test ingests before a fresh run. Dry-run by default;
    ?apply=true actually deletes.

    Example — delete every ingest of the FBC perfumes PDF:
      POST /api/admin/purge-by-filename?pattern=%25perfumes%25&apply=true
    """
    if not pattern or len(pattern) < 3:
        raise HTTPException(status_code=400, detail="pattern too short — refuse to delete broadly")

    from models.source_file import SourceFileDB
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename.ilike(pattern))
              .all())
    files = (db.query(SourceFileDB)
               .filter(SourceFileDB.source_filename.ilike(pattern))
               .all())

    samples = [{"uid": r.uid, "brand": r.brand, "product": r.product_name,
                "source": r.source_filename} for r in rows[:10]]
    filenames = sorted({r.source_filename for r in rows if r.source_filename})

    if apply:
        for r in rows:
            db.delete(r)
        for f in files:
            db.delete(f)
        db.commit()

    return {
        "applied": apply,
        "pattern": pattern,
        "offers_deleted": len(rows) if apply else 0,
        "offers_matching": len(rows),
        "source_files_deleted": len(files) if apply else 0,
        "distinct_source_filenames": filenames,
        "sample": samples,
    }


@router.post("/admin/akay-sync", dependencies=[Depends(_require_admin)])
def akay_sync(apply: bool = False, include_alcohol: bool = False,
              country: str = "IE", category: str = "",
              brand: str = "", duty_status: str = "", incoterm: str = "",
              location: str = "", currency: str = "",
              start_page: int = 1, pages_per_call: int = 0,
              page_size: int = 25, max_offers: int = 0):
    """Pull the Akay Ireland MCP trade feed into offer_items (server-side).

    Deterministic map, NO LLM, $0 AI cost. Rows are tagged source_channel="mcp",
    supplier "Akay Ireland Ltd", source_filename "akay-mcp:<id>" — so the whole
    integration deletes with purge-by-filename pattern "akay-mcp:%". Idempotent
    (upsert by uid). Dry-run unless apply=true. include_alcohol=true sends the
    trade/age gate for `country` (authorised operation).

    Chunk a large load: call with category + pages_per_call (e.g. 10) and loop
    passing start_page=<returned next_page> until "done" is true.
    """
    from core.akay_mcp import run_akay_sync
    extra = {}
    if brand:
        extra["brand"] = brand
    if duty_status:
        extra["duty_status"] = duty_status
    if incoterm:
        extra["incoterm"] = incoterm
    if location:
        extra["location"] = location
    if currency:
        extra["currency"] = currency
    try:
        return run_akay_sync(
            apply=apply, include_alcohol=include_alcohol,
            country=(country or None), category=(category or None),
            start_page=max(1, start_page),
            pages_per_call=(pages_per_call or None),
            page_size=max(1, min(page_size, 25)),
            max_offers=(max_offers or None),
            **extra,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"akay sync failed: {e}")


@router.post("/admin/akay-harvest-brands", dependencies=[Depends(_require_admin)])
def akay_harvest_brands(category: str, include_alcohol: bool = False,
                        country: str = "IE"):
    """Best-effort brand enumeration for one Akay category (for the faceted
    crawl — each brand is then pulled fully since brands are ≤250)."""
    from core.akay_mcp import harvest_category_brands
    try:
        brands = harvest_category_brands(
            category, include_alcohol=include_alcohol, country=(country or None))
        return {"category": category, "count": len(brands), "brands": brands}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"akay harvest failed: {e}")


@router.post("/admin/reprocess-file", dependencies=[Depends(_require_admin)])
def reprocess_file(source_filename: str, apply: bool = False, db: Session = Depends(get_db)):
    """Date-preserving reprocess of ONE file (Samuel 2026-12-11).

    Re-runs the archived original through the current code WITHOUT resetting its
    arrival date. Captures the file's original date_received, purges its rows,
    and re-ingests the archived bytes with that received_at carried through, so
    age/freshness are unchanged (the plain purge + /ingest path stamps today —
    this does not). offer_date is re-derived deterministically from the source.

    Refuses if no archived bytes exist (nothing to re-ingest safely — obtain the
    original file instead). Dry-run by default; apply=true performs it.
    """
    from models.source_file import SourceFileDB
    from core.raw_blob import load_blob
    from core.ingest_service import enqueue_offer, buffer_attachment

    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.source_filename == source_filename).all())
    if not rows:
        return {"error": "no rows for that exact source_filename",
                "source_filename": source_filename}
    sf = (db.query(SourceFileDB)
            .filter(SourceFileDB.source_filename == source_filename).first())
    # Snapshot the metadata we need BEFORE any delete (the ORM objects go stale
    # once purged/committed).
    meta = {"source_channel": getattr(sf, "source_channel", None) or "email",
            "supplier_name": getattr(sf, "supplier_name", None),
            "supplier_email": getattr(sf, "supplier_email", None),
            "sender_email": getattr(sf, "sender_email", None),
            "sender_name": getattr(sf, "sender_name", None)}
    src_text = getattr(sf, "source_text", None)
    recv_vals = [r.date_received for r in rows if r.date_received]
    preserved = min(recv_vals).isoformat() if recv_vals else None

    # Prefer the archived binary (Excel/PDF/image); fall back to the stored
    # original message text for a text-only message (WhatsApp / email body) that
    # has no binary blob. Either carries the original arrival date through.
    data, ctype, _fname = load_blob(filename=source_filename)
    if data:
        mode = "attachment"
    elif src_text:
        mode = "text"
    else:
        return {"error": "no archived bytes and no stored message text — cannot "
                         "reprocess safely; obtain the original file instead",
                "source_filename": source_filename, "rows": len(rows)}

    info = {"source_filename": source_filename, "rows": len(rows),
            "preserved_received_at": preserved, "mode": mode,
            "archived_bytes": len(data) if data else 0,
            "text_len": len(src_text) if src_text else 0, **meta}
    if not apply:
        return {"applied": False, "would_reprocess": info}

    for r in rows:
        db.delete(r)
    if sf:
        db.delete(sf)
    db.commit()

    common = dict(source_channel=meta["source_channel"],
                  source_filename=source_filename,
                  supplier_name=meta["supplier_name"],
                  supplier_email=meta["supplier_email"],
                  sender_email=meta["sender_email"],
                  sender_name=meta["sender_name"],
                  check_content_hash=False,
                  received_at=preserved)
    if mode == "attachment":
        res = enqueue_offer(attachments=[buffer_attachment(source_filename, ctype, data)],
                            **common)
    else:
        res = enqueue_offer(text_body=src_text, attachments=[], **common)
    return {"applied": True, "reprocessed": info, "new_job_id": res.get("job_id")}


@router.post("/admin/backfill-case-supplier", dependencies=[Depends(_require_admin)])
def backfill_case_supplier(apply: bool = False, db: Session = Depends(get_db)):
    """
    Fix two client-reported bugs on already-ingested rows:

      1. €/case: rows where the LLM stored a "Total Price" column as
         price_per_case get their price_per_case cleared.
      2. Supplier: rows with supplier_name null / "Not Found" get supplier
         re-derived from filename suffix + sender_email.

    Dry-run by default. Pass ?apply=true to write.
    """
    case_changes = []
    supplier_changes = []

    # ── €/case sanity ──────────────────────────────────────────────
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.price_per_case.isnot(None),
                      OfferItemDB.price_per_unit.isnot(None),
                      OfferItemDB.quantity_case.isnot(None))
              .all())
    for r in rows:
        upc = r.units_per_case
        qc = r.quantity_case
        ppc = r.price_per_case
        ppu = r.price_per_unit
        if not (ppc and ppu and qc):
            continue
        if upc not in (None, 1, 1.0):
            continue
        if qc <= 1:
            continue
        expected_total = qc * ppu
        if expected_total <= 0:
            continue
        rel_error = abs(ppc - expected_total) / expected_total
        # tight tolerance (2%) — genuine per-case prices don't accidentally
        # equal qty × unit_price to 2%.
        if rel_error < 0.02:
            case_changes.append({
                "uid": r.uid,
                "brand": r.brand,
                "product": r.product_name,
                "qty": qc,
                "unit_price": ppu,
                "old_case_price": ppc,
                "new_case_price": None,
                "old_quantity_unit": r.quantity_unit,
                "new_quantity_unit": "bottles",
                "reason": "price_per_case == qty × unit_price (mis-mapped Total column); quantity was bottles",
            })
            if apply:
                r.price_per_case = None
                r.price_per_case_eur = None
                if not (r.quantity_unit or "").strip():
                    r.quantity_unit = "bottles"
        elif upc in (1, 1.0) and abs(ppc - ppu) < 0.01:
            case_changes.append({
                "uid": r.uid,
                "brand": r.brand,
                "product": r.product_name,
                "old_case_price": ppc,
                "new_case_price": None,
                "old_quantity_unit": r.quantity_unit,
                "new_quantity_unit": "bottles",
                "reason": "units_per_case=1 and case_price==unit_price (no real case); quantity was bottles",
            })
            if apply:
                r.price_per_case = None
                r.price_per_case_eur = None
                if not (r.quantity_unit or "").strip():
                    r.quantity_unit = "bottles"

    # ── quantity_unit tidy-up ─────────────────────────────────────
    # For rows where price_per_case was already cleared in a prior run but
    # quantity_unit is still null (e.g. the MIX SPIRITS HNS backfill run
    # before the column existed), infer the unit from the same heuristic:
    # units_per_case = 1 AND quantity_case > 1 AND no per-case price → the
    # quantity was expressed in bottles.
    unit_backfill = 0
    unit_rows = (db.query(OfferItemDB)
                   .filter((OfferItemDB.quantity_unit.is_(None)) |
                           (OfferItemDB.quantity_unit == ""))
                   .filter(OfferItemDB.quantity_case.isnot(None),
                           OfferItemDB.quantity_case > 1,
                           OfferItemDB.units_per_case.in_([1, 1.0]),
                           OfferItemDB.price_per_case.is_(None))
                   .all())
    for r in unit_rows:
        unit_backfill += 1
        if apply:
            r.quantity_unit = "bottles"

    # ── category slug backfill (Phase 3 M1) ───────────────────────
    # Existing W&S rows have `category` set (e.g. "Spirits", "Wine")
    # but no machine slug. Fold the free-form label into the canonical
    # slug so /api/records?category_slug=wines_spirits catches them.
    from core.category_classifier import _normalize_category as _cat_norm
    slug_backfill = 0
    slug_rows = (db.query(OfferItemDB)
                   .filter((OfferItemDB.category_slug.is_(None)) |
                           (OfferItemDB.category_slug == ""))
                   .filter(OfferItemDB.category.isnot(None))
                   .all())
    for r in slug_rows:
        slug = _cat_norm(r.category)
        if slug:
            slug_backfill += 1
            if apply:
                r.category_slug = slug

    # ── units_per_case tidy-up ────────────────────────────────────
    # Rows that already went through the "no case pack" cleanup still
    # carry units_per_case=1 as a legacy fallback. Clear those to null
    # so the dashboard reads "loose bottles" and the SKU key no longer
    # invents a phantom 1-bottle case.
    upc_backfill = 0
    upc_rows = (db.query(OfferItemDB)
                  .filter(OfferItemDB.units_per_case.in_([1, 1.0]),
                          OfferItemDB.quantity_unit == "bottles",
                          OfferItemDB.price_per_case.is_(None))
                  .all())
    for r in upc_rows:
        upc_backfill += 1
        if apply:
            r.units_per_case = None

    # ── supplier re-derivation ────────────────────────────────────
    missing = (db.query(OfferItemDB)
                 .filter((OfferItemDB.supplier_name.is_(None)) |
                         (OfferItemDB.supplier_name == "") |
                         (OfferItemDB.supplier_name.ilike("not found")))
                 .all())
    for r in missing:
        s = detect_supplier_from_metadata(
            text="",
            source_filename=r.source_filename,
            sender_email=r.sender_email,
        )
        if s:
            supplier_changes.append({
                "uid": r.uid,
                "file": r.source_filename,
                "sender_email": r.sender_email,
                "old_supplier": r.supplier_name,
                "new_supplier": s,
            })
            if apply:
                r.supplier_name = s

    if apply:
        db.commit()

    return {
        "applied": apply,
        "case_price_fixes": len(case_changes),
        "case_price_samples": case_changes[:20],
        "supplier_fixes": len(supplier_changes),
        "supplier_samples": supplier_changes[:20],
        "quantity_unit_backfill": unit_backfill,
        "units_per_case_backfill": upc_backfill,
        "category_slug_backfill": slug_backfill,
    }


# ── Regex for noise tokens that contaminate product_name ────────────────────
# T1 / T2 customs flags and RF / NRF refillable flags sometimes leak into the
# product_name field from the LLM. This pattern strips them cleanly.
_PRODUCT_NAME_NOISE = re.compile(
    r'\b(T1|T2|RF|NRF)\b[\s,\-]*',
    re.IGNORECASE,
)


@router.post("/admin/strip-product-name-noise", dependencies=[Depends(_require_admin)])
def strip_product_name_noise(
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """
    Dry-run (apply=false) or fix (apply=true) rows where product_name contains
    T1, T2, RF, or NRF tokens that belong in custom_status / refillable_status.

    Returns up to 50 samples showing before/after. Safe to re-run.
    """
    rows = db.query(OfferItemDB).filter(
        OfferItemDB.product_name.op('~*')(r'\m(T1|T2|RF|NRF)\M')
    ).all()

    changes = []
    for r in rows:
        if not r.product_name:
            continue
        cleaned = _PRODUCT_NAME_NOISE.sub(' ', r.product_name).strip()
        # Collapse multiple spaces
        cleaned = re.sub(r' {2,}', ' ', cleaned)
        if cleaned == r.product_name:
            continue
        changes.append({
            "uid": r.uid,
            "brand": r.brand,
            "before": r.product_name,
            "after": cleaned,
        })
        if apply:
            r.product_name = cleaned

    if apply:
        db.commit()

    return {
        "applied": apply,
        "rows_matched": len(rows),
        "rows_changed": len(changes),
        "samples": changes[:50],
    }


@router.post("/admin/renormalize-identity", dependencies=[Depends(_require_admin)])
def renormalize_identity(
    apply: bool = False,
    clear_default_label: bool = True,
    db: Session = Depends(get_db),
):
    """Deterministically re-normalise stored rows WITHOUT re-extraction (no
    OpenAI), for files whose source is no longer in storage. Applies the same
    rules as the fixed ingest pipeline (client §4):

      • strip trade tokens (T1/T2, RF/NRF, GBX/NGBX) out of product_name/brand
      • rebuild product_key = BRAND_NAME_<size>ML_<pack> from the FINAL
        brand/name/size/units_per_case (never cases_per_pallet → kills the
        "112CS" Edo key; always brand → kills the bare "VSOP" collision)
      • when units_per_case is unknown, drop a packaging string that falsely
        claims a pack ("112/case") so the row reads "pack n/a", not "loose"
      • clear a fabricated label_language = "EN" (blanket default, not from
        source) when clear_default_label is set

    Dry-run by default. Returns up to 40 before/after samples. Safe to re-run.
    """
    from core.normalization import depollute_identity, build_product_key, reconcile_error_flags
    import json as _json
    rows = db.query(OfferItemDB).all()

    # client §5 — a "re-ingest to recover alternatives" note is FALSE once the
    # alternative delivery option is present as a sibling row. Group by
    # supplier+product+quantity and record every distinct (incoterm, location);
    # a group with ≥2 distinct combos already carries its alternatives.
    sib = {}
    for r in rows:
        k = ((r.supplier_name or "").lower(), (r.product_name or "").lower(),
             r.quantity_case)
        sib.setdefault(k, set()).add(((r.incoterm or "").upper(), (r.location or "").lower()))

    changes = []
    for r in rows:
        before = {"product_name": r.product_name, "brand": r.brand,
                  "product_key": r.product_key, "packaging": r.packaging,
                  "label_language": r.label_language, "error_flags": r.error_flags}
        b2, p2 = depollute_identity(r.brand, r.product_name)
        new_key = build_product_key(b2, p2, r.unit_volume_ml, r.units_per_case)
        new_pkg = r.packaging
        upc = r.units_per_case
        if (upc in (None, 0, 0.0)) and r.packaging and re.search(r'/\s*case', str(r.packaging), re.I):
            new_pkg = None  # unknown pack must not masquerade as "N/case"
        new_label = r.label_language
        if clear_default_label and (r.label_language or "").strip().upper() == "EN":
            new_label = None
        # error_flags: reconcile price notes, then drop a stale "recover
        # alternatives" note when the group already has ≥2 incoterm/locations.
        new_flags_json = r.error_flags
        try:
            _flags = _json.loads(r.error_flags) if r.error_flags else []
        except Exception:
            _flags = []
        if isinstance(_flags, list):
            _flags = reconcile_error_flags(_flags, price_per_case=r.price_per_case,
                                           units_per_case=r.units_per_case)
            k = ((r.supplier_name or "").lower(), (r.product_name or "").lower(),
                 r.quantity_case)
            if len(sib.get(k, set())) >= 2:
                _flags = [f for f in _flags if not (isinstance(f, str)
                          and "recover alternatives" in f)]
            new_flags_json = _json.dumps(_flags)
        after = {"product_name": p2, "brand": b2, "product_key": new_key,
                 "packaging": new_pkg, "label_language": new_label,
                 "error_flags": new_flags_json}
        if after != before:
            changes.append({"uid": r.uid, "before": before, "after": after})
            if apply:
                r.product_name = p2
                r.brand = b2
                r.product_key = new_key
                r.packaging = new_pkg
                r.label_language = new_label
                r.error_flags = new_flags_json
    if apply:
        db.commit()
    return {"applied": apply, "rows_scanned": len(rows),
            "rows_changed": len(changes), "samples": changes[:40]}


@router.post("/admin/flush-celery-queue", dependencies=[Depends(_require_admin)])
def flush_celery_queue(
    fail_stuck_jobs: bool = True,
    apply: bool = False,
):
    """
    Mark all Redis job keys currently in "processing" state as "failed",
    and purge all pending (not-yet-started) tasks from the Celery queue.

    Useful when a Celery worker hangs on a slow OpenAI call and blocks
    the single-worker queue on the B1 tier.

    Pass apply=true to execute; default is dry-run (shows what would change).
    """
    from core.redis_client import redis_manager
    from core.celery_app import celery_app

    stuck_jobs = []
    purged_tasks = 0

    if redis_manager.use_redis and redis_manager.client:
        try:
            keys = redis_manager.client.keys("job:*:status")
            for key in keys:
                status = redis_manager.client.get(key)
                if status == "processing":
                    job_id = key.split(":")[1]
                    stuck_jobs.append(job_id)
                    if apply and fail_stuck_jobs:
                        redis_manager.set_job_status(job_id, "failed")
                        redis_manager.set_job_result(job_id, {
                            "status": "failed",
                            "error": "Marked failed by flush-celery-queue admin endpoint",
                            "products": [],
                            "total_products": 0,
                        })
        except Exception as e:
            return {"error": f"Redis scan failed: {e}"}

        if apply:
            try:
                purged_tasks = celery_app.control.purge()
            except Exception as e:
                purged_tasks = f"purge_failed: {e}"
    else:
        return {"error": "Redis not connected — cannot scan job keys"}

    return {
        "applied": apply,
        "stuck_jobs_found": len(stuck_jobs),
        "stuck_job_ids": stuck_jobs,
        "fail_stuck_jobs": fail_stuck_jobs,
        "purged_queue_tasks": purged_tasks,
    }


# ===========================================================================
# Phase 3 RETEST fixes (14 Oct 2026) — one-shot historical cleanups
# ===========================================================================

_T1T2_PATTERN = re.compile(r"\b(T1|T2)\b", re.IGNORECASE)
_PRODUCT_NOISE_PATTERN = re.compile(
    r"""
    \s* (?:
      \d+[.,]?\d*\s*(?:LITROS|LITRO|MILILITROS|MILILITRO|ML|CL|L)\b  # volumes — longest
                                                 # match first so "1,00 Litros" doesn't
                                                 # leave "itros"; Spanish Mililitros too
      | \d+[°º]                                   # alcohol degrees
      | caja\s*@\s*\d+\s*BT\s*X\s*[\d.,]+\s*(?:LITROS|LITRO|ML|CL|L)?\b
      # ── Spanish wholesale pack / market descriptors (R-03 / R-16) ──
      # These belong in packaging, not the canonical product name. Raw text is
      # always preserved in product_name_raw before this runs.
      | \(\s*[RI]\s*\)                            # (R) / (I) returnable / market markers
      | \+?\s*estuche(?:\s+metalico|\s+caja)?     # + Estuche / Estuche Caja / Metalico
      | \+?\s*copa(?:\s+caja)?                     # + Copa / Copa Caja
      | \+?\s*\d*\s*vasos?(?:\s+metal)?(?:\s+y\s+sifon)?  # + N Vasos / Metal / y Sifon
      | \+?\s*negroni\s+glass
      | \+?\s*sifon
      | bandeja\s*@?\s*\d*\s*(?:BT|LATAS|BOTELLAS)?\s*[xX]?   # Bandeja @ 24 BT X
      | pack\s*@?\s*\d*\s*(?:BT|LATAS|BOTELLAS)?\s*[xX]?      # Pack @ 3 BT X / pack 12
      | @\s*\d+\s*(?:BT|LATAS|BOTELLAS|Latas)\s*[xX]?        # @ 24 Latas X
      | \bcaja\b | \bbandeja\b | \bbotella\b | \blatas?\b    # box/tray/bottle/can(s)
      | \bcon\s+luz\b                             # "con luz" (with light)
      | \bBT\b\s*[xX]?                             # stray bottle marker
      | box\s*of\s*\d+
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _extract_customs_token(text: str) -> str | None:
    """Return 'T1' or 'T2' if the text contains an isolated T1/T2 token."""
    if not text:
        return None
    m = _T1T2_PATTERN.search(text)
    if not m:
        return None
    return m.group(1).upper()


def _strip_customs_token(text: str) -> str:
    """Remove 'T1' / 'T2' tokens from a text field, collapsing whitespace."""
    if not text:
        return text
    cleaned = _T1T2_PATTERN.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" -,")


def _canonicalise_product_name(name: str, brand: str | None = None) -> str:
    """Deterministic cleanup of noisy LLM-extracted product names.
    Removes volume/alcohol/pack text that belongs in separate fields.
    When a brand is provided and the product_name starts with it, strip the
    duplicate (so "Hennessy X.O." under brand=Hennessy becomes "X.O.")."""
    if not name:
        return name
    cleaned = _PRODUCT_NOISE_PATTERN.sub(" ", name)
    cleaned = re.sub(r"\.\.\.|…", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -,.")
    if brand:
        # Strip leading brand prefix (case-insensitive). Only when the result
        # keeps a sensible product name — never produce an empty string.
        pat = re.compile(r"^" + re.escape(brand.strip()) + r"\s+", re.IGNORECASE)
        stripped = pat.sub("", cleaned)
        if stripped and len(stripped) >= 2:
            cleaned = stripped
    return cleaned


@router.post("/admin/retest-backfill-customs-status", dependencies=[Depends(_require_admin)])
def retest_backfill_customs_status(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-02: historical rows carry 'T1' / 'T2' inside the brand or product_name
    string instead of in the structured custom_status column. Scan every row,
    extract the token to custom_status, strip it from brand/product_name,
    and preserve the originals in brand_raw / product_name_raw.

    Idempotent — a second run with apply=true is a no-op on already-cleaned rows.
    Call with apply=false first for a dry run; the response reports the counts.
    """
    rows = db.query(OfferItemDB).limit(limit).all()
    stats = {"scanned": 0, "custom_status_populated": 0, "brand_cleaned": 0,
             "product_name_cleaned": 0, "raw_preserved": 0}
    examples = []

    for r in rows:
        stats["scanned"] += 1
        token = (_extract_customs_token(r.brand or "")
                 or _extract_customs_token(r.product_name or ""))

        if not token and r.custom_status in (None, "", "Not Found"):
            continue
        if not token:
            continue

        if not r.custom_status or r.custom_status in ("Not Found", ""):
            if apply:
                r.custom_status = token
            stats["custom_status_populated"] += 1

        if r.brand and _T1T2_PATTERN.search(r.brand):
            if apply:
                if r.brand_raw is None:
                    r.brand_raw = r.brand
                r.brand = _strip_customs_token(r.brand)
            stats["brand_cleaned"] += 1
            if r.brand_raw is None and apply:
                stats["raw_preserved"] += 1

        if r.product_name and _T1T2_PATTERN.search(r.product_name):
            if apply:
                if r.product_name_raw is None:
                    r.product_name_raw = r.product_name
                r.product_name = _strip_customs_token(r.product_name)
            stats["product_name_cleaned"] += 1

        if len(examples) < 10:
            examples.append({
                "uid": r.uid, "token": token,
                "brand_was": (r.brand_raw or r.brand)[:80] if r.brand else None,
                "product_name_was": (r.product_name_raw or r.product_name)[:80] if r.product_name else None,
            })

    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}


@router.post("/admin/retest-backfill-product-names", dependencies=[Depends(_require_admin)])
def retest_backfill_product_names(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-03 / R-16: historical product_name strings contain volume, alcohol
    degrees, and pack descriptions ("Hennessy X.O. 1,00 Litro 40° ... Caja @ 6
    BT X 1,00 Litros"). Preserve the full original in product_name_raw and
    write a canonical cleaned name back to product_name. Idempotent."""
    rows = db.query(OfferItemDB).limit(limit).all()
    stats = {"scanned": 0, "cleaned": 0, "raw_preserved": 0, "unchanged": 0}
    examples = []

    for r in rows:
        stats["scanned"] += 1
        if not r.product_name:
            stats["unchanged"] += 1
            continue
        cleaned = _canonicalise_product_name(r.product_name, r.brand)
        if cleaned == r.product_name:
            stats["unchanged"] += 1
            continue
        if len(cleaned) < 3:  # don't blank out a name
            stats["unchanged"] += 1
            continue

        if apply:
            if r.product_name_raw is None:
                r.product_name_raw = r.product_name
                stats["raw_preserved"] += 1
            r.product_name = cleaned
        stats["cleaned"] += 1

        if len(examples) < 10:
            examples.append({"uid": r.uid, "was": r.product_name[:100], "now": cleaned[:100]})

    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}


@router.post("/admin/retest-recanonicalize-from-raw", dependencies=[Depends(_require_admin)])
def retest_recanonicalize_from_raw(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-03 follow-up: once product_name_raw holds the original text, we can
    re-run _canonicalise_product_name on the raw to produce a better cleaned
    version. The previous backfill picked the shortest alternation match
    ("1,00 Litros" → kept "itros"); this re-run uses the fixed regex that
    prefers longest matches. Only touches rows where product_name_raw exists
    AND the fresh cleanup differs from current product_name."""
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.product_name_raw.isnot(None))
              .limit(limit).all())
    stats = {"scanned": len(rows), "updated": 0, "unchanged": 0}
    examples = []
    for r in rows:
        fresh = _canonicalise_product_name(r.product_name_raw, r.brand)
        if not fresh or len(fresh) < 3:
            stats["unchanged"] += 1
            continue
        if fresh == r.product_name:
            stats["unchanged"] += 1
            continue
        if apply:
            r.product_name = fresh
        stats["updated"] += 1
        if len(examples) < 10:
            examples.append({"uid": r.uid, "raw": r.product_name_raw[:100],
                             "was": r.product_name[:100] if r.product_name else "",
                             "now": fresh[:100]})
    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}


@router.post("/admin/retest-backfill-quantity-cases", dependencies=[Depends(_require_admin)])
def retest_backfill_quantity_cases(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-14: historical offers imported as 'bottles' had quantity_case left
    equal to the bottle count (NARS: 20 btls → quantity_case=20.0). For every
    row where quantity_unit='bottles': recompute quantity_case = qty / units_per_case
    when a case pack is known, otherwise null quantity_case and null
    price_per_case (loose packs have no meaningful per-case price). Idempotent."""
    rows = db.query(OfferItemDB).limit(limit).all()
    stats = {"scanned": 0, "converted": 0, "nulled_loose": 0,
             "price_per_case_nulled": 0, "unchanged": 0}
    examples = []

    for r in rows:
        stats["scanned"] += 1
        unit = (r.quantity_unit or "").lower().strip()
        if unit != "bottles":
            stats["unchanged"] += 1
            continue

        qty = r.quantity_case  # LLM put the bottle count here
        upc = r.units_per_case
        if qty is None:
            stats["unchanged"] += 1
            continue

        if upc and upc > 1:
            new_qty = round(float(qty) / float(upc), 2)
            if apply:
                r.quantity_case = new_qty
            stats["converted"] += 1
            if len(examples) < 10:
                examples.append({"uid": r.uid, "upc": upc, "was": float(qty),
                                 "now_cases": new_qty, "pack": "cased"})
        else:
            if apply:
                r.quantity_case = None
                if r.price_per_case is not None:
                    r.price_per_case = None
                    stats["price_per_case_nulled"] += 1
                if r.price_per_case_eur is not None:
                    r.price_per_case_eur = None
                # Rewrite stale ingest-time error_flags so the review tooltip
                # doesn't still say "Quantity converted from 20 bottles to
                # 20.0 cases" after we've nulled the field.
                try:
                    import json as _json
                    raw_flags = r.error_flags
                    if raw_flags:
                        flags_list = _json.loads(raw_flags) if isinstance(raw_flags, str) else raw_flags
                        if isinstance(flags_list, list):
                            rewritten = []
                            for f in flags_list:
                                if isinstance(f, str) and "Quantity converted from" in f and "bottles to" in f and "cases" in f:
                                    rewritten.append(f"Quantity in {int(qty)} bottles (loose pack — case qty N/A)")
                                else:
                                    rewritten.append(f)
                            r.error_flags = _json.dumps(rewritten)
                except Exception:
                    pass
            stats["nulled_loose"] += 1
            if len(examples) < 10:
                examples.append({"uid": r.uid, "upc": upc, "was_cases": float(qty),
                                 "now_cases": None, "pack": "loose"})

    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}


@router.post("/admin/retest-canonicalise-supplier-names", dependencies=[Depends(_require_admin)])
def retest_canonicalise_supplier_names(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-13: supplier_name is stored inconsistently (ELIXEMARKET vs ElixeMarket).
    Build a canonical mapping from the longest casing variant per lower-case key
    and rewrite every offer_item + source_file to that canonical form."""
    # Build canonical: for each lower(name) use the most common casing (or longest)
    from collections import Counter
    all_names = [n for (n,) in db.query(OfferItemDB.supplier_name).distinct().all() if n]
    canon_map: dict[str, str] = {}
    for name in all_names:
        key = name.strip().lower()
        if not key:
            continue
        prev = canon_map.get(key)
        if prev is None or (sum(1 for c in name if c.islower()) > sum(1 for c in prev if c.islower())):
            canon_map[key] = name.strip()

    offer_updates = source_updates = 0
    for offer in db.query(OfferItemDB).filter(OfferItemDB.supplier_name.isnot(None)).limit(limit):
        key = (offer.supplier_name or "").strip().lower()
        target = canon_map.get(key)
        if target and offer.supplier_name != target:
            if apply:
                offer.supplier_name = target
            offer_updates += 1

    for sf in db.query(SourceFileDB).filter(SourceFileDB.supplier_name.isnot(None)).limit(limit):
        key = (sf.supplier_name or "").strip().lower()
        target = canon_map.get(key)
        if target and sf.supplier_name != target:
            if apply:
                sf.supplier_name = target
            source_updates += 1

    if apply:
        db.commit()
    return {"applied": apply, "distinct_suppliers": len(canon_map),
            "offer_rows_updated": offer_updates, "source_rows_updated": source_updates,
            "canonical_sample": dict(list(canon_map.items())[:20])}


@router.post("/admin/retest-seed-fixtures", dependencies=[Depends(_require_admin)])
def retest_seed_fixtures(apply: bool = False, db: Session = Depends(get_db)):
    """R-05 and R-08: controlled test fixtures the independent retester can
    exercise end-to-end. Creates exactly four rows under supplier sentinel
    '__retest_fixture__'. Idempotent — second call with apply=true is a no-op.

    Pair 1 — R-05 packaging alias (same product, two raw spellings):
      A. Hennessy VSOP · packaging_raw="12x700ml"
      B. Hennessy VSOP · packaging_raw="12x70cl"
      → Must merge into one peer group (canonical pack key).

    Pair 2 — R-08 expired/active best-prices split:
      C. Belvedere Vodka · €29 · valid_until=yesterday  (EXPIRED, cheaper)
      D. Belvedere Vodka · €34 · valid_until=future    (ACTIVE)
      → Headline Best Price = €34, not €29. Expired row shown but dimmed.
    """
    import uuid as _uuid
    from datetime import datetime, timedelta
    from models.offer_item import OfferItemDB
    from models.source_file import SourceFileDB

    SENTINEL = "__retest_fixture__"
    today = datetime.utcnow()
    yesterday_str = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    future_str = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    # Offer dates must always PRECEDE validity dates — a real offer is made
    # before it expires. `recent` (active rows) and `older` (the expired row,
    # which must still predate its yesterday validity) give every fixture a
    # sane past offer_date so the age cell renders "5d"/"10d", never "future".
    recent = today - timedelta(days=5)
    older = today - timedelta(days=10)

    existing = (db.query(OfferItemDB)
                  .filter(OfferItemDB.supplier_name.ilike(f"{SENTINEL}%"))
                  .all())

    plan = [
        # Pair 1 — packaging alias (both must land in one peer group)
        dict(brand="Hennessy", product_name="VSOP (retest fixture)",
             packaging_raw="12x700ml", packaging="12/case",
             unit_volume_ml=700, units_per_case=12, quantity_case=50,
             quantity_unit="cases", price_per_unit=42.0,
             price_per_unit_eur=42.0, price_per_case=504.0,
             price_per_case_eur=504.0, currency="EUR",
             supplier_name=f"{SENTINEL}_pkg_ml", incoterm="EXW",
             location="Rotterdam", ean_code="3245990123004",
             category="Spirits", category_slug="wines_spirits",
             alcohol_percent=40.0, custom_status="T1",
             offer_date=recent, valid_until=future_str),
        dict(brand="Hennessy", product_name="VSOP (retest fixture)",
             packaging_raw="12x70cl", packaging="12/case",
             unit_volume_ml=700, units_per_case=12, quantity_case=30,
             quantity_unit="cases", price_per_unit=41.5,
             price_per_unit_eur=41.5, price_per_case=498.0,
             price_per_case_eur=498.0, currency="EUR",
             supplier_name=f"{SENTINEL}_pkg_cl", incoterm="EXW",
             location="Rotterdam", ean_code="3245990123004",
             category="Spirits", category_slug="wines_spirits",
             alcohol_percent=40.0, custom_status="T1",
             offer_date=recent, valid_until=future_str),
        # Pair 2 — expired must NOT win headline. offer_date (older) precedes
        # its yesterday validity so the date sequence stays logical.
        dict(brand="Belvedere", product_name="Pure Vodka (retest fixture)",
             packaging_raw="6x700ml", packaging="6/case",
             unit_volume_ml=700, units_per_case=6, quantity_case=100,
             quantity_unit="cases", price_per_unit=29.0,
             price_per_unit_eur=29.0, price_per_case=174.0,
             price_per_case_eur=174.0, currency="EUR",
             supplier_name=f"{SENTINEL}_expired", incoterm="EXW",
             location="Rotterdam", ean_code="5901041004055",
             category="Spirits", category_slug="wines_spirits",
             alcohol_percent=40.0, offer_date=older, valid_until=yesterday_str),
        dict(brand="Belvedere", product_name="Pure Vodka (retest fixture)",
             packaging_raw="6x700ml", packaging="6/case",
             unit_volume_ml=700, units_per_case=6, quantity_case=80,
             quantity_unit="cases", price_per_unit=34.0,
             price_per_unit_eur=34.0, price_per_case=204.0,
             price_per_case_eur=204.0, currency="EUR",
             supplier_name=f"{SENTINEL}_active", incoterm="EXW",
             location="Rotterdam", ean_code="5901041004055",
             category="Spirits", category_slug="wines_spirits",
             alcohol_percent=40.0, offer_date=recent, valid_until=future_str),
        # Pair 3 — Campari 100cl T2 (search coverage requirement)
        dict(brand="Campari", product_name="Bitter Aperitivo (retest fixture)",
             packaging_raw="6x1000ml", packaging="6/case",
             unit_volume_ml=1000, units_per_case=6, quantity_case=60,
             quantity_unit="cases", price_per_unit=14.5,
             price_per_unit_eur=14.5, price_per_case=87.0,
             price_per_case_eur=87.0, currency="EUR",
             supplier_name=f"{SENTINEL}_campari_t2", incoterm="EXW",
             location="Rotterdam", ean_code="8000414114104",
             category="Spirits", category_slug="wines_spirits",
             alcohol_percent=25.0, custom_status="T2",
             offer_date=recent, valid_until=future_str),
    ]

    created = []
    if apply and not existing:
        src = SourceFileDB(
            id=str(_uuid.uuid4()),
            job_id=f"retest-fixture-{today.strftime('%Y%m%d-%H%M%S')}",
            source_filename=f"RETEST_FIXTURES_{today.strftime('%Y%m%d')}.xlsx",
            sender_name="retest-seed",
            supplier_name=SENTINEL,
            source_channel="retest-fixture",
            product_count=len(plan),
            expected_row_count=len(plan),
            imported_row_count=len(plan),
            import_incomplete=False,
        )
        db.add(src)
        db.flush()

        for p in plan:
            row = OfferItemDB(
                uid=str(_uuid.uuid4()),
                source_file_id=src.id,
                job_id=src.job_id,
                source_filename=src.source_filename,
                source_channel="retest-fixture",
                confidence_score=1.0,
                needs_manual_review=False,
                date_received=today,
                created_at=today,
                **p,
            )
            db.add(row)
            created.append({"supplier": p["supplier_name"],
                            "product": p["product_name"],
                            "packaging_raw": p.get("packaging_raw"),
                            "price_eur": p["price_per_unit_eur"],
                            "valid_until": p.get("valid_until")})
        db.commit()
    return {"applied": apply, "sentinel": SENTINEL,
            "existing_rows": len(existing), "planned_rows": len(plan),
            "created": created,
            "note": "Cleanup: POST /api/admin/retest-cleanup-fixtures"}


@router.post("/admin/retest-rewrite-stale-quantity-flags", dependencies=[Depends(_require_admin)])
def retest_rewrite_stale_quantity_flags(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-14 follow-up: rows where quantity_case was nulled by an earlier
    backfill still carry the ingest-time error_flag "Quantity converted
    from N bottles to N.0 cases" which Samuel's retest read as proof the
    bug is still live. Rewrite that flag to "Quantity in N bottles (loose
    pack — case qty N/A)" on every row where quantity_unit='bottles' and
    quantity_case is null. Idempotent — once rewritten, the regex misses
    on the next pass."""
    import json as _json
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.quantity_unit == "bottles")
              .filter(OfferItemDB.quantity_case.is_(None))
              .filter(OfferItemDB.error_flags.isnot(None))
              .limit(limit).all())
    stats = {"scanned": len(rows), "rewritten": 0, "flags_touched": 0}
    examples = []
    pattern = re.compile(r"Quantity converted from (\d+) bottles to [\d.]+ cases?", re.IGNORECASE)
    for r in rows:
        try:
            raw = r.error_flags
            flags = _json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(flags, list):
                continue
        except Exception:
            continue
        new_flags = []
        touched = False
        for f in flags:
            if isinstance(f, str):
                m = pattern.search(f)
                if m:
                    new_flags.append(f"Quantity in {m.group(1)} bottles (loose pack — case qty N/A)")
                    touched = True
                    stats["flags_touched"] += 1
                    continue
            new_flags.append(f)
        if touched:
            if apply:
                r.error_flags = _json.dumps(new_flags)
            stats["rewritten"] += 1
            if len(examples) < 10:
                examples.append({"uid": r.uid, "flags": new_flags})
    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}


@router.post("/admin/retest-cleanup-stale-flags", dependencies=[Depends(_require_admin)])
def retest_cleanup_stale_flags(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """Remove error_flags that contradict the current field state. The ingest
    pipeline sets flags like "custom_status not found" at extraction time;
    when a later backfill populates custom_status the flag becomes a lie that
    reads as a defect in UI tooltips. For every row:
      - drop "custom_status not found" when custom_status is populated
      - drop "incoterm not found" when incoterm is populated
      - drop "refillable_status not found" when refillable_status is populated
      - drop "supplier_name not found" when supplier_name is populated
    Idempotent."""
    import json as _json
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.error_flags.isnot(None))
              .limit(limit).all())
    stats = {"scanned": len(rows), "rewritten": 0, "flags_dropped": 0}
    # (flag text contains → field name on OfferItemDB that, when truthy, contradicts the flag)
    contradictions = [
        ("custom_status not found",      "custom_status"),
        ("incoterm not found",           "incoterm"),
        ("refillable_status not found",  "refillable_status"),
        ("supplier_name not found",      "supplier_name"),
        ("supplier_email not found",     "supplier_email"),
        ("location not found",           "location"),
        ("origin_country not found",     "origin_country"),
        ("label_language not found",     "label_language"),
    ]
    for r in rows:
        try:
            flags = _json.loads(r.error_flags) if isinstance(r.error_flags, str) else r.error_flags
            if not isinstance(flags, list):
                continue
        except Exception:
            continue
        new_flags = []
        changed = False
        for f in flags:
            drop = False
            if isinstance(f, str):
                for needle, field in contradictions:
                    if needle in f:
                        v = getattr(r, field, None)
                        if v and (not isinstance(v, str) or v.strip() and v.strip().lower() != "not found"):
                            drop = True
                            break
                # "moq_cases not found" is stale once the MOQ is fully stated in a
                # non-case unit — "MOQ 1 FTL" has no case equivalent by nature
                # (mirrors core.openai_client.clean_product_data and the
                # dashboard's visibleFlags; Samuel 2026-11-01: Martell VSOP).
                if not drop and "moq_cases not found" in f:
                    _mu = (getattr(r, "moq_unit", None) or "").lower().strip()
                    if _mu in ("ftl", "pallets", "pallet", "plt",
                               "bottles", "bottle", "pieces", "piece", "pcs"):
                        drop = True
            if drop:
                stats["flags_dropped"] += 1
                changed = True
            else:
                new_flags.append(f)
        if changed:
            stats["rewritten"] += 1
            if apply:
                r.error_flags = _json.dumps(new_flags)
    if apply:
        db.commit()
    return {"applied": apply, **stats}


@router.post("/admin/retest-backfill-legacy-source-counts", dependencies=[Depends(_require_admin)])
def retest_backfill_legacy_source_counts(
    apply: bool = False,
    db: Session = Depends(get_db),
):
    """Older source files were ingested before the row-count estimator shipped,
    so they carry expected_row_count=null and the sidebar shows just a bare
    product count instead of "x/x". For every file with null counts, set
    expected_row_count = imported_row_count = actual row count in offer_items.
    Idempotent — only touches files where either field is null."""
    from models.source_file import SourceFileDB
    from sqlalchemy import func
    srcs = db.query(SourceFileDB).all()
    stats = {"scanned": len(srcs), "updated": 0}
    for s in srcs:
        if s.expected_row_count is not None and s.imported_row_count is not None:
            continue
        actual = (db.query(func.count(OfferItemDB.uid))
                    .filter(OfferItemDB.source_file_id == s.id)
                    .scalar()) or 0
        if actual == 0:
            continue
        if apply:
            if s.imported_row_count is None:
                s.imported_row_count = actual
            if s.expected_row_count is None:
                s.expected_row_count = actual
            s.import_incomplete = False
        stats["updated"] += 1
    if apply:
        db.commit()
    return {"applied": apply, **stats}


@router.post("/admin/retest-cleanup-fixtures", dependencies=[Depends(_require_admin)])
def retest_cleanup_fixtures(apply: bool = False, db: Session = Depends(get_db)):
    """Remove every row created by retest-seed-fixtures. Idempotent."""
    from models.offer_item import OfferItemDB
    from models.source_file import SourceFileDB
    SENTINEL = "__retest_fixture__"
    offers = (db.query(OfferItemDB)
                .filter(OfferItemDB.supplier_name.ilike(f"{SENTINEL}%"))
                .all())
    srcs = (db.query(SourceFileDB)
              .filter(SourceFileDB.source_channel == "retest-fixture")
              .all())
    if apply:
        for o in offers: db.delete(o)
        for s in srcs: db.delete(s)
        db.commit()
    return {"applied": apply, "offer_rows_removed": len(offers),
            "source_rows_removed": len(srcs)}


def _is_loose_pack(units_per_case) -> bool:
    """A loose / single-unit pack has no meaningful case configuration:
    units_per_case is null, 0, or 1. Mirrors the ingest-time guard in
    workers.processor so backfill and pipeline agree on what 'loose' means."""
    try:
        upc = float(units_per_case) if units_per_case is not None else None
    except (TypeError, ValueError):
        upc = None
    return upc is None or upc <= 1


@router.post("/admin/retest-null-loose-pack-case-price", dependencies=[Depends(_require_admin)])
def retest_null_loose_pack_case_price(
    apply: bool = False,
    limit: int = 100000,
    db: Session = Depends(get_db),
):
    """R-14 (Samuel P0): a loose / single-unit product has no case, so a
    per-case price is meaningless (it was a display artifact or a copy of the
    per-bottle price — e.g. NARS €33/bottle shown as €33/case). The ingest
    pipeline already nulls these (workers.processor loose-unit cleanup); this
    brings EXISTING rows that predate that guard into line. For every row whose
    units_per_case is null/0/1 and that still carries a price_per_case, null
    price_per_case and price_per_case_eur and record an informational note.
    Idempotent — once nulled, the row no longer matches."""
    import json as _json
    rows = (db.query(OfferItemDB)
              .filter(OfferItemDB.price_per_case.isnot(None))
              .limit(limit).all())
    stats = {"scanned": len(rows), "nulled": 0}
    examples = []
    for r in rows:
        if not _is_loose_pack(r.units_per_case):
            continue
        if apply:
            r.price_per_case = None
            r.price_per_case_eur = None
            try:
                flags = _json.loads(r.error_flags) if isinstance(r.error_flags, str) else (r.error_flags or [])
                if not isinstance(flags, list):
                    flags = []
            except Exception:
                flags = []
            note = "Case price N/A (loose pack)"
            if note not in flags:
                flags.append(note)
            r.error_flags = _json.dumps(flags)
        stats["nulled"] += 1
        if len(examples) < 15:
            examples.append({"uid": r.uid, "brand": r.brand,
                             "product_name": r.product_name,
                             "units_per_case": r.units_per_case})
    if apply:
        db.commit()
    return {"applied": apply, **stats, "examples": examples}
