from datetime import datetime
from sqlalchemy import Column, String, Float, Boolean, Integer, DateTime, Text, Index, ForeignKey
from sqlalchemy.orm import relationship
from core.database import Base


class OfferItemDB(Base):
    __tablename__ = "offer_items"

    uid = Column(String(64), primary_key=True)

    # FK → source_files
    source_file_id = Column(String(64), ForeignKey("source_files.id"), nullable=True, index=True)
    source_file    = relationship("SourceFileDB", back_populates="offer_items")

    # Job tracking (kept for quick filtering without joining)
    job_id = Column(String(64), nullable=False, index=True)

    # Core product fields
    product_name        = Column(String(512), nullable=True)
    # R-16: Immutable raw source description — the LLM's original extraction
    # before any canonicalisation. Never overwritten by backfills; drawer
    # shows this beside the canonical name so auditors can prove nothing
    # was silently rewritten.
    product_name_raw    = Column(String(1024), nullable=True)
    product_key         = Column(String(255), nullable=True)
    brand               = Column(String(255), nullable=True)
    # R-03: raw brand before T1/T2 token extraction + canonicalisation.
    brand_raw           = Column(String(255), nullable=True)
    range_name          = Column(String(255), nullable=True)  # e.g. Dior "Sauvage"
    category            = Column(String(255), nullable=True)  # human label
    sub_category        = Column(String(255), nullable=True)
    # Machine-normalised category slug: wines_spirits | perfumes | cosmetics.
    # Category classifier writes this; identity keys and dashboard filter
    # both read from it so a hand-typed "Wine & Spirits" ≡ "wines_spirits".
    category_slug       = Column(String(32), nullable=True, index=True)
    # Perfume-specific
    perfume_format      = Column(String(32), nullable=True)   # EDT|EDP|Parfum|Cologne|EDC
    retail_state        = Column(String(32), nullable=True)   # retail|tester|sample|miniature
    gender              = Column(String(32), nullable=True)   # men|women|unisex
    # Cosmetics-specific
    product_type        = Column(String(64), nullable=True)   # lipstick|foundation|mascara|…
    shade               = Column(String(128), nullable=True)  # colour / variant name
    size_weight_g       = Column(Float, nullable=True)        # grams for solid cosmetics
    # Supplier reference (already existed as product_reference — kept)
    packaging           = Column(String(255), nullable=True)
    packaging_raw       = Column(String(255), nullable=True)
    bottle_or_can_type  = Column(String(255), nullable=True)
    unit_volume_ml      = Column(Float, nullable=True)
    units_per_case      = Column(Float, nullable=True)
    cases_per_pallet    = Column(Float, nullable=True)
    quantity_case       = Column(Float, nullable=True)
    # The ORIGINAL unit the source used for `quantity_case`. Preserved so the
    # dashboard can honestly render "11 btls" when the source said "QTY btls",
    # even though the numeric value sits in quantity_case. Values are the same
    # short slugs the extractor emits: "cases" | "bottles" | "pallets" |
    # "pieces" | "ftl" | "unspecified".
    quantity_unit       = Column(String(32), nullable=True)
    # Source counts in native units — populated whenever the source expresses
    # availability in bottles / pieces / pallets / FTL. Keeps the drawer honest
    # when `quantity_case` cannot be computed (A11 FTL, A07/B05/H02 loose pack)
    # or when the trader needs to see the source quantity alongside the
    # normalised cases (A10 pallets, A12 bottle MOQ). Immutable at ingest.
    quantity_bottles    = Column(Float, nullable=True)
    quantity_pallets    = Column(Float, nullable=True)
    quantity_ftl        = Column(Float, nullable=True)
    gift_box            = Column(String(255), nullable=True)
    refillable_status   = Column(String(64), nullable=True)

    # Pricing
    currency          = Column(String(16), nullable=True)
    price_per_unit    = Column(Float, nullable=True)
    price_per_unit_eur = Column(Float, nullable=True)
    price_per_case    = Column(Float, nullable=True)
    price_per_case_eur = Column(Float, nullable=True)
    fx_rate           = Column(Float, nullable=True)
    fx_date           = Column(String(64), nullable=True)
    fx_source         = Column(String(128), nullable=True)  # e.g. "fallback-table-static-0.92" / "source-document" / "ECB-daily"

    # Product details
    alcohol_percent   = Column(Float, nullable=True)
    origin_country    = Column(String(255), nullable=True)
    supplier_country  = Column(String(255), nullable=True)
    incoterm          = Column(String(128), nullable=True)
    location          = Column(String(255), nullable=True)
    lead_time         = Column(String(255), nullable=True)
    moq_cases         = Column(Float, nullable=True)
    moq_unit          = Column(String(32), nullable=True)   # cases | bottles | pallets | pieces | ftl
    # Source MOQ in native unit — e.g. A12's "MOQ 12 btls" lives here while
    # moq_cases carries the normalised 2 cs. Drawer shows both so the trader
    # sees the supplier's own figure, not just the converted one.
    moq_bottles       = Column(Float, nullable=True)
    # Source MOQ in pallets / FTL — mirrors quantity_pallets / quantity_ftl so
    # "MOQ 1 pallet" / "MOQ 1 FTL" survive as a count (Samuel E07 2026-11-10).
    moq_pallets       = Column(Float, nullable=True)
    moq_ftl           = Column(Float, nullable=True)
    # Non-numeric MOQ preserved verbatim — e.g. "Full lot" (Samuel 2026-11-11,
    # Elixe Jack Daniel's OF-2026-02098). A qualitative MOQ has no case/bottle
    # count, so it is stored here and shown instead of a blank MOQ.
    moq_text          = Column(String(64), nullable=True)
    valid_until       = Column(String(64), nullable=True)
    best_before_date  = Column(String(64), nullable=True)
    vintage           = Column(String(64), nullable=True)
    ean_code          = Column(String(64), nullable=True)
    label_language    = Column(String(32), nullable=True)
    product_reference = Column(String(255), nullable=True)

    # Supplier / sender (denormalised for quick access without joining)
    supplier_name      = Column(String(255), nullable=True)
    # The human contact split out of a "Company - Person" supplier string, e.g.
    # "T&T - Bob Curtis" → supplier_name "Terroir & Tradition", contact "Bob
    # Curtis" (Samuel 2026-11-11, Yamazaki). The supplier field holds ONLY the
    # trading company.
    contact_name       = Column(String(255), nullable=True)
    supplier_email     = Column(String(255), nullable=True)
    supplier_reference = Column(String(255), nullable=True)
    sender_name        = Column(String(255), nullable=True)
    sender_email       = Column(String(255), nullable=True)

    # Source / tracking (denormalised)
    source_channel    = Column(String(128), nullable=True)
    source_message_id = Column(String(255), nullable=True)
    source_filename   = Column(String(512), nullable=True, index=True)

    attachment_filenames = Column(Text, nullable=True)  # JSON array
    attachment_count     = Column(Integer, nullable=True)

    # Quality / review
    confidence_score    = Column(Float, nullable=True)
    needs_manual_review = Column(Boolean, nullable=True)
    error_flags         = Column(Text, nullable=True)   # JSON array
    custom_status       = Column(String(128), nullable=True)
    processing_version  = Column(String(32), nullable=True)
    # Samuel 2026-12-16 pt5 — reversible file-level corrections. The FIRST time a
    # file-override changes a row it snapshots the pre-override comparable values
    # here (JSON); a revert restores them and clears it. Preserves the original
    # supplier price so any correction can be undone without re-ingesting.
    override_backup     = Column(Text, nullable=True)    # JSON snapshot

    # Supersession (R-07): a later offer may explicitly replace an earlier one
    # from the same supplier. The source states this in free text —
    # "New supplier offer replaces our earlier A01 price for this commercial
    # product." The ingest pipeline parses the referenced supplier_reference
    # into `supersedes_ref`; after persistence, the earlier row's
    # `superseded_by_uid` + `superseded_by_ref` are back-populated so Best
    # Prices can keep it out of ACTIONABLE CURRENT while leaving it fully
    # readable in HISTORY. Never a silent delete.
    supersedes_ref      = Column(String(255), nullable=True)
    superseded_by_uid   = Column(String(64), nullable=True, index=True)
    superseded_by_ref   = Column(String(255), nullable=True)

    # client §6.3 — offer-level commercial conditions preserved verbatim
    # (validity, immediate PO, payment terms, delivery to bonded warehouse).
    commercial_conditions = Column(Text, nullable=True)
    # client §2 — the content the extraction ran on ("email body",
    # "whatsapp message", "attachment: X"). Never a signature logo.
    source_type   = Column(String(255), nullable=True)

    # Timestamps
    offer_date    = Column(DateTime, nullable=True)
    # client §4 — a date derived from the source FILENAME, kept separate from
    # the commercial offer_date (which stays null unless the offer itself
    # stated a date). document_date never drives expiry / alerts / history.
    document_date        = Column(DateTime, nullable=True)
    document_date_source = Column(String(255), nullable=True)
    date_received = Column(DateTime, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("ix_offer_items_job_filename", "job_id", "source_filename"),
    )

    def to_dict(self) -> dict:
        """Return a plain dict representation (mirrors OfferItem schema).

        Also emits `peer_group_id`, the canonical peer identity computed from
        this row's brand + product + volume + pack + incoterm. The backend
        is the single source of truth for that identity: the dashboard reads
        `peer_group_id` off the record and uses it verbatim to look up
        `/api/benchmarks?peers` — no client-side re-derivation, no drift.
        """
        import json
        from core.normalization import (
            product_family_id, sku_identity, ean_key, peer_group_id,
            peer_group_id_from_ean, is_peer_group_qualified,
        )
        return {
            "uid": self.uid,
            # ── THREE IDENTITY LEVELS + EAN AS A SEPARATE SIGNAL ─────
            # A. FAMILY — brand + product name only. Used for search +
            #    cross-size roll-up.
            "product_family_id": product_family_id(
                self.brand, self.product_name,
            ),
            # B. SKU — physical product from ATTRIBUTES only (no EAN).
            #    Rows with EAN and rows without EAN can still match here.
            #    The EAN is emitted separately so the resolver can apply
            #    the "one EAN known → fall back to attributes" rule.
            "sku_identity": sku_identity(
                self.brand, self.product_name,
                unit_volume_ml=self.unit_volume_ml,
                units_per_case=self.units_per_case,
                alcohol_percent=self.alcohol_percent,
                vintage=self.vintage,
                category_slug=self.category_slug,
                perfume_format=self.perfume_format,
                retail_state=self.retail_state,
                gender=self.gender,
                shade=self.shade,
                product_type=self.product_type,
                size_weight_g=self.size_weight_g,
                range_name=self.range_name,
            ),
            "sku_ean": ean_key(self.ean_code),
            # EAN-primary: when a valid EAN is present, two records with the
            # same EAN + incoterm + location are ONE peer regardless of how
            # each supplier formatted shade / range / name — matching Best
            # Prices and Alerts. Falls back to the attribute key when no valid
            # EAN. (This is the fix for the NARS cross-screen "12M LOW"
            # inconsistency: shade "Fiji" vs range "Prism Veil" on the same
            # EAN no longer split the peer.)
            "peer_group_id": peer_group_id_from_ean(
                self.ean_code, self.incoterm, self.location,
                self.custom_status, self.perfume_format, self.retail_state,
            ) or peer_group_id(
                self.brand, self.product_name,
                unit_volume_ml=self.unit_volume_ml,
                units_per_case=self.units_per_case,
                incoterm=self.incoterm,
                location=self.location,
                alcohol_percent=self.alcohol_percent,
                vintage=self.vintage,
                ean_code=self.ean_code,
                category_slug=self.category_slug,
                perfume_format=self.perfume_format,
                retail_state=self.retail_state,
                gender=self.gender,
                shade=self.shade,
                product_type=self.product_type,
                size_weight_g=self.size_weight_g,
                range_name=self.range_name,
                # custom_status IS part of the peer identity (T1 vs T2 are
                # distinct peers). api/records.get_benchmarks already includes it
                # in the attribute-key fallback; to_dict omitted it, so for an
                # EAN-less T1/T2 row the key the dashboard looks up
                # (…|location|) did not match the benchmark key (…|location|t2)
                # and the 12M-Low / drawer benchmark silently blanked
                # (Samuel 2026-11-04: JW Red Label 24-Mar "no older historical"
                # although an identical 16-Mar T2 offer existed).
                custom_status=self.custom_status,
            ),
            "peer_qualified": is_peer_group_qualified(self.incoterm, self.location),
            "canonical_product_id": product_family_id(
                self.brand, self.product_name,
            ),
            "job_id": self.job_id,
            "source_file_id": self.source_file_id,
            "product_name": self.product_name,
            "product_name_raw": self.product_name_raw,
            "product_key": self.product_key,
            "brand": self.brand,
            "brand_raw": self.brand_raw,
            "range_name": self.range_name,
            "category": self.category,
            "category_slug": self.category_slug,
            "sub_category": self.sub_category,
            "perfume_format": self.perfume_format,
            "retail_state": self.retail_state,
            "gender": self.gender,
            "product_type": self.product_type,
            "shade": self.shade,
            "size_weight_g": self.size_weight_g,
            "packaging": self.packaging,
            "packaging_raw": self.packaging_raw,
            "bottle_or_can_type": self.bottle_or_can_type,
            "unit_volume_ml": self.unit_volume_ml,
            "units_per_case": self.units_per_case,
            "cases_per_pallet": self.cases_per_pallet,
            "quantity_case": self.quantity_case,
            "quantity_unit": self.quantity_unit,
            "quantity_bottles": self.quantity_bottles,
            "quantity_pallets": self.quantity_pallets,
            "quantity_ftl": self.quantity_ftl,
            "gift_box": self.gift_box,
            "refillable_status": self.refillable_status,
            "currency": self.currency,
            "price_per_unit": self.price_per_unit,
            "price_per_unit_eur": self.price_per_unit_eur,
            "price_per_case": self.price_per_case,
            "price_per_case_eur": self.price_per_case_eur,
            "fx_rate": self.fx_rate,
            "fx_date": self.fx_date,
            "fx_source": self.fx_source,
            "alcohol_percent": self.alcohol_percent,
            "origin_country": self.origin_country,
            "supplier_country": self.supplier_country,
            "incoterm": self.incoterm,
            "location": self.location,
            "lead_time": self.lead_time,
            "moq_cases": self.moq_cases,
            "moq_unit": self.moq_unit,
            "moq_bottles": self.moq_bottles,
            "moq_pallets": self.moq_pallets,
            "moq_ftl": self.moq_ftl,
            "moq_text": self.moq_text,
            "valid_until": self.valid_until,
            "best_before_date": self.best_before_date,
            "vintage": self.vintage,
            "ean_code": self.ean_code,
            "label_language": self.label_language,
            "product_reference": self.product_reference,
            "supplier_name": self.supplier_name,
            "contact_name": self.contact_name,
            "supplier_email": self.supplier_email,
            "supplier_reference": self.supplier_reference,
            "sender_name": self.sender_name,
            "sender_email": self.sender_email,
            "source_channel": self.source_channel,
            "source_message_id": self.source_message_id,
            "source_filename": self.source_filename,
            "attachment_filenames": json.loads(self.attachment_filenames) if self.attachment_filenames else [],
            "attachment_count": self.attachment_count,
            "confidence_score": self.confidence_score,
            "needs_manual_review": self.needs_manual_review,
            "error_flags": json.loads(self.error_flags) if self.error_flags else [],
            "custom_status": self.custom_status,
            "processing_version": self.processing_version,
            "supersedes_ref": self.supersedes_ref,
            "superseded_by_uid": self.superseded_by_uid,
            "superseded_by_ref": self.superseded_by_ref,
            "offer_date": self.offer_date.isoformat() if self.offer_date else None,
            "document_date": self.document_date.isoformat() if self.document_date else None,
            "document_date_source": self.document_date_source,
            "commercial_conditions": self.commercial_conditions,
            "source_type": self.source_type,
            "date_received": self.date_received.isoformat() if self.date_received else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }