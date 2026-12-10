"""core/ingest_service.py

Shared offer-intake plumbing used by every inbound channel:

  - api/ingest.py           — HTTP /ingest (JSON or multipart upload)
  - core/outlook_client.py  — Outlook/Graph email poller
  - api/whatsapp.py         — 360dialog inbound WhatsApp webhook

Builds the IngestRequest payload, applies the SAME source-filename and
content-hash dedup rules, and enqueues `process_document_task`. Keeping this
in one place means a fix to the dedup / filename logic lands for every channel
at once (Ali's rule: fix permanently, in one place, for all ingest paths).

Attachment carriers
-------------------
Two shapes feed the downstream resolver (core.file_download.resolve_attachment_bytes):
  * `buffer_attachment(...)`  — the bytes travel inside the payload
      (`data={"type":"Buffer","data":[...]}`). Used for email attachments and
      multipart uploads, where we already hold the bytes.
  * `media_attachment(...)`   — only the 360dialog media id travels
      (`data={"id": media_id}`); the bytes are fetched lazily at processing time.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class DuplicateIngest(Exception):
    """A file (by name) or its exact bytes (by content hash) were already
    ingested. api/ingest maps this to HTTP 400; the email poller and WhatsApp
    webhook catch it and skip the message (and still mark it handled)."""

    def __init__(self, detail: dict):
        self.detail = detail
        super().__init__(detail.get("message", "duplicate"))


# ─── broker-delivery flag ─────────────────────────────────────────────────────
# Set the instant a job is successfully handed to the Celery broker. The
# job_recovery sweeper uses it to tell a genuine orphan (recorded "queued" but
# the enqueue never reached the broker — how files silently went missing) from
# a job that IS in the broker and just waiting its turn. Only jobs WITHOUT this
# flag are safe to re-enqueue, so recovery can never double-run a live job.
_DELIVERED_KEY = "intake:delivered:"
_DELIVERED_TTL = 7 * 24 * 3600


def mark_delivered(job_id: str) -> None:
    from core.redis_client import redis_manager
    try:
        if redis_manager.use_redis and redis_manager.client:
            redis_manager.client.set(_DELIVERED_KEY + job_id, "1", ex=_DELIVERED_TTL)
    except Exception:
        pass


def was_delivered(job_id: str) -> bool:
    from core.redis_client import redis_manager
    try:
        if redis_manager.use_redis and redis_manager.client:
            return bool(redis_manager.client.get(_DELIVERED_KEY + job_id))
    except Exception:
        pass
    return False


# ─── supplier detection (mirrors the Make normalization prompts) ──────────────
# Supplier is derived ONLY from the message/email text (and, for email, the
# subject) using explicit markers/patterns — NEVER from the sender, the
# filename, or the attachment. If nothing matches, supplier is None (no
# fallback), exactly as the Make scenario produced it.

# An explicit supplier designation the user typed in the message ("Supplier: X",
# "Fournisseur - X", "Vendor = X", …). This is Samuel manually naming the
# commercial supplier on a forward and it MUST win over any quoted From:/De:
# header of the original sender. Multi-language + colon/dash/equals separators.
_SUPPLIER_LINE = re.compile(
    r'^[>\s]*(?:supplier|fournisseur|fournisseure|lieferant|fornitore|proveedor|'
    r'vendor|seller|supp)\s*[:\-=]\s*(.+)$',
    re.IGNORECASE)
_SUPPLIER_PATTERNS = [
    re.compile(r'\boffer\s+from\s+(.+)$', re.IGNORECASE),
    re.compile(r'\boffre\s+de\s+(.+)$', re.IGNORECASE),
    re.compile(r'\boffree\s+de\s+(.+)$', re.IGNORECASE),
    # A title line that names the supplier after a dash — "OFFER — MERIDIAN
    # TRADE", "OFFER - FBC TRADES". Case-sensitive OFFER + an uppercase/Title
    # company name so a lowercase "offer - see attached" never matches (Samuel
    # 2026-11-22: MERIDIAN TRADE WhatsApp header stored supplier "Not Found").
    re.compile(r'OFFER\s*[—–\-]\s*([A-Z0-9][A-Za-z0-9&.\'’ ]{2,60})'),
    # Forwarded-email headers inside the body — "From:" (EN), "De:" (FR),
    # "Von:" (DE). A leading ">" quote marker is common on a forward. The
    # original supplier lives here, distinct from the person forwarding.
    re.compile(r'^[>\s]*from\s*:\s*(.+)$', re.IGNORECASE),
    re.compile(r'^[>\s]*de\s*:\s*(.+)$', re.IGNORECASE),
    re.compile(r'^[>\s]*von\s*:\s*(.+)$', re.IGNORECASE),
]

# Organisation designators that mark a company name (not a person). Used to pull
# the supplier from an email SUBJECT lead ("Hillside Ledger Wholesale HL1207 | …")
# or a SIGN-OFF block ("Regards,\nHillside Ledger Wholesale") when no explicit
# SUPPLIER:/From: marker exists. Anchoring on these means a personal signature
# ("Regards, John") is never taken as a supplier (Samuel 2026-12-09 HL1207 — the
# supplier lived only in the covering email's subject + signature, so all 11 rows
# stored "Not Found" and lost every Best Prices comparison).
_COMPANY_SUFFIX = re.compile(
    r'\b(?:wholesale|wholesalers|merchants|trading|traders|trade|drinks|'
    r'spirits|wines?|beverages?|liquors?|imports?|exports?|distribution|'
    r'distributors?|supplies|provisions|logistics|holdings?|group|partners|'
    r'international|ltd|limited|b\.?v\.?|gmbh|s\.?a\.?|s\.?l\.?|sarl|a\.?g\.?|'
    r'inc|llc)\b',
    re.IGNORECASE)
_SIGNOFF_RE = re.compile(
    r'^\s*(?:kind\s+regards|best\s+regards|warm\s+regards|regards|best\s+wishes|'
    r'many\s+thanks|thanks\s+(?:and\s+regards)?|thank\s+you|cheers|sincerely|'
    r'yours\s+(?:faithfully|sincerely|truly)?|br|b/r)\b[\s,.!-]*$',
    re.IGNORECASE)
# A trailing offer-reference token that commonly follows the supplier in a subject
# line: HL1207, FB1207-R1, NQ-1201, AQ1126.
_REF_TOKEN = re.compile(r'\b[A-Z]{2,5}[-\s]?\d{2,6}(?:-?R\d+)?\b')


def _supplier_from_subject_lead(line: Optional[str]) -> Optional[str]:
    """A subject / first line of the form 'Company <REF> | …' → the leading
    company name, when it carries a company designator AND the structural
    separator-or-ref is present (so a plain 'Weekly Wines Offer' is not grabbed)."""
    if not line:
        return None
    s = line.strip().lstrip('>').strip()
    had_sep = bool(re.search(r'[—–|:/]', s))
    cut = re.split(r'\s*[—–|:/]\s*', s, maxsplit=1)[0]
    mref = _REF_TOKEN.search(cut)
    if mref:
        cut = cut[:mref.start()].strip()
    if (had_sep or mref) and _COMPANY_SUFFIX.search(cut) and len(cut.split()) >= 2:
        return _clean_supplier(cut)
    return None


def _supplier_from_signature(text: Optional[str]) -> Optional[str]:
    """A sign-off line ('Regards,') immediately followed by a company-designated
    name line ('Hillside Ledger Wholesale')."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines()]
    for i, ln in enumerate(lines):
        if _SIGNOFF_RE.match(ln):
            for nxt in lines[i + 1:i + 4]:
                if not nxt:
                    continue
                return _clean_supplier(nxt) if _COMPANY_SUFFIX.search(nxt) else None
    return None


def _clean_supplier(name: str) -> Optional[str]:
    name = (name or "").strip().strip('"\'')
    # "FBC Trades <connect@mail.fbctradeholdings.com>" → "FBC Trades": keep the
    # display name, drop the <email>. A bare "<email>" (no name) becomes "".
    name = re.sub(r'<[^>]*>', '', name).strip().strip('"\'')
    # Drop a trailing channel/parenthetical tag — "MERIDIAN TRADE (WhatsApp)"
    # → "MERIDIAN TRADE" (Samuel 2026-11-22).
    name = re.sub(r'\s*\([^)]*\)\s*$', '', name).strip()
    name = re.sub(r'[\.,;:]+$', '', name).strip()
    # Reject a left-over email address or an obviously-not-a-name capture.
    if not name or "@" in name or len(name) > 120:
        return None
    return name


def detect_supplier_from_text(*texts: Optional[str]) -> Optional[str]:
    """Detect a supplier name from one or more text blocks (e.g. body then
    subject), honoring the Make rules: an explicit `SUPPLIER:` marker wins,
    otherwise the `OFFER FROM` / `Offre de` / `From:` patterns, taking ALL
    words that follow. Returns None when nothing is clearly identifiable."""
    blocks = [t for t in texts if t]
    # Pass 1: explicit SUPPLIER: marker, anywhere.
    for t in blocks:
        for line in t.splitlines():
            m = _SUPPLIER_LINE.match(line)
            if m:
                name = _clean_supplier(m.group(1))
                if name:
                    return name
    # Pass 2: OFFER FROM / Offre de / From: patterns.
    for t in blocks:
        for line in t.splitlines():
            for pat in _SUPPLIER_PATTERNS:
                m = pat.search(line)
                if m:
                    name = _clean_supplier(m.group(1))
                    if name:
                        return name
    # Pass 3: a sign-off block naming a company ("Regards,\nHillside Ledger
    # Wholesale"). Company-designator-anchored, so a personal sign-off is skipped.
    for t in blocks:
        name = _supplier_from_signature(t)
        if name:
            return name
    # Pass 4: a subject / first line leading with the company before the offer
    # reference ("Hillside Ledger Wholesale HL1207 | Rotterdam / Bordeaux").
    for t in blocks:
        for line in t.splitlines():
            if not line.strip():
                continue
            name = _supplier_from_subject_lead(line)
            if name:
                return name
            break  # only the first non-empty line of each block
    return None


# ─── filename + dedup (one copy, shared by all channels) ──────────────────────

# Client §2/§7 (2026-11-06): a signature / decorative image (Outlook inline
# "image001.gif", a logo, a footer banner) is NOT an offer source. It must
# never become the source_filename and must never be sent for extraction —
# the ElixeMarket offers were wrongly attributed to image001.gif (the LOXO
# signature logo) because it happened to be attachments[0].
_SIG_NAME_RE = re.compile(
    r"(?i)^(?:image|img|logo|signature|sig|footer|banner|icon|header|"
    r"outlook-[-\w]*)[-_ ]?\d*\.(?:gif|png|jpe?g|bmp|svg|tiff?)$"
)


def _att_get(att, key, default=None):
    """Read a field from an attachment that may be a dict or an object."""
    if isinstance(att, dict):
        return att.get(key, default)
    return getattr(att, key, default)


def is_signature_attachment(att) -> bool:
    """True when an attachment is a signature / decorative image rather than a
    real offer document. Conservative: a genuine offer photo (a reasonably
    sized jpg/png with no inline Content-ID and a non-boilerplate name) is NOT
    treated as a signature, so it still reaches vision extraction."""
    name = str(_att_get(att, "fileName", "") or "").strip()
    ctype = str(_att_get(att, "contentType", "") or "").lower()
    size = _att_get(att, "fileSize", 0) or 0
    cid = _att_get(att, "contentId")
    lname = name.lower()
    is_image = ctype.startswith("image/") or lname.endswith(
        (".gif", ".png", ".jpg", ".jpeg", ".bmp", ".svg", ".tif", ".tiff"))
    if not is_image:
        return False
    # Auto-generated inline names (Outlook image001.gif, logo.png, …).
    if _SIG_NAME_RE.match(name):
        return True
    # GIFs are effectively never a product offer — signatures/banners are.
    if ctype == "image/gif" or lname.endswith(".gif"):
        return True
    # Inline image (has a Content-ID) that is small → decorative signature.
    try:
        if cid and size and int(size) < 50_000:
            return True
    except (TypeError, ValueError):
        pass
    return False


def generate_source_filename(source_filename, attachments, supplier_email,
                             supplier_name, source_message_id, job_id):
    if source_filename:
        return source_filename
    # Skip signature/decorative images so a logo never poses as the source.
    for att in (attachments or []):
        if is_signature_attachment(att):
            continue
        name = _att_get(att, "fileName")
        if name:
            return name
    base = supplier_email or supplier_name or "unknown_source"
    base = re.sub(r"[^a-zA-Z0-9@._-]", "_", base).lower()
    unique_part = source_message_id or job_id
    return f"{base}_{unique_part}.txt"


def check_duplicate_filename(filename: str) -> None:
    if not filename:
        return
    try:
        from core.database import get_session_factory
        from models.offer_item import OfferItemDB

        db = get_session_factory()()
        try:
            existing = (db.query(OfferItemDB.uid)
                          .filter(OfferItemDB.source_filename == filename)
                          .first())
            if existing:
                raise DuplicateIngest({
                    "error": "duplicate_file",
                    "message": f"File '{filename}' already processed.",
                    "filename": filename,
                })
        finally:
            db.close()
    except DuplicateIngest:
        raise
    except Exception as e:  # DB hiccup must not block intake
        logger.warning(f"Duplicate filename check failed: {e}")


def check_duplicate_content_hash(content_hash: str) -> None:
    if not content_hash:
        return
    try:
        from core.database import get_session_factory
        from models.source_file import SourceFileDB

        db = get_session_factory()()
        try:
            existing = (db.query(SourceFileDB.source_filename)
                          .filter(SourceFileDB.content_hash == content_hash)
                          .first())
            if existing:
                raise DuplicateIngest({
                    "error": "duplicate_content",
                    "message": (
                        f"File contents already ingested "
                        f"(previously as {existing[0]!r}). "
                        "Re-upload of the exact same bytes is refused. "
                        "If this is a genuinely new supplier offer, "
                        "the file bytes must differ."
                    ),
                    "existing_filename": existing[0],
                    "content_hash": content_hash,
                })
        finally:
            db.close()
    except DuplicateIngest:
        raise
    except Exception as e:
        logger.warning(f"Content-hash duplicate check failed: {e}")


# Supplier values that carry no identifying signal. A supplier equal to one of
# these (or null/blank) is treated as UNKNOWN so it never splits a true duplicate
# nor forces a false one — essential because many real offers have no supplier and
# the supplier is usually not yet extracted at enqueue time.
_UNKNOWN_SUPPLIERS = {"", "not found", "unknown", "n/a", "na", "none", "null", "-"}


def _norm_supplier(name) -> Optional[str]:
    """Normalise a supplier for dedup comparison; return None when it is unknown."""
    s = (name or "").strip().lower()
    return None if s in _UNKNOWN_SUPPLIERS else s


def check_duplicate_composite(filename: Optional[str],
                              content_hash: Optional[str],
                              supplier_name: Optional[str],
                              use_content_hash: bool = True) -> None:
    """Composite dedup keyed on (source_filename + content_hash + supplier).

    An incoming file is a duplicate of a prior source ONLY when ALL hold:
      1. the source_filename matches, AND
      2. the content_hash matches — when a hash is available on the incoming file
         (binary attachments). Text-only intakes have no hash, so they fall back
         to filename (their generated name is stable per message), AND
      3. the supplier is COMPATIBLE: supplier only discriminates when it is known
         on BOTH sides and differs. A missing/"Not Found" supplier on either side
         is a wildcard.

    Why the supplier wildcard matters: at enqueue time the supplier is usually not
    yet extracted (null), and many offers have no supplier at all — so requiring an
    exact supplier match would silently DISABLE dedup and spawn a duplicate on every
    re-poll. The wildcard keeps re-polls idempotent while still letting a genuinely
    different supplier keep its own row.

    This replaces the old filename-ONLY check, which wrongly dropped the second of
    two genuinely different offers that merely shared a filename (different bytes).
    Different bytes now mean different content_hash → both are kept.
    """
    if not filename and not (use_content_hash and content_hash):
        return
    inc_sup = _norm_supplier(supplier_name)
    try:
        from core.database import get_session_factory
        from models.source_file import SourceFileDB

        db = get_session_factory()()
        try:
            q = db.query(SourceFileDB.source_filename,
                         SourceFileDB.content_hash,
                         SourceFileDB.supplier_name)
            if filename:
                q = q.filter(SourceFileDB.source_filename == filename)
            if use_content_hash and content_hash:
                q = q.filter(SourceFileDB.content_hash == content_hash)
            for ex_fn, ex_hash, ex_sup in q.all():
                # Supplier blocks a match ONLY when both sides are known and differ.
                ex_sup_n = _norm_supplier(ex_sup)
                if inc_sup is not None and ex_sup_n is not None and inc_sup != ex_sup_n:
                    continue
                same_bytes = bool(use_content_hash and content_hash)
                raise DuplicateIngest({
                    "error": "duplicate_file",
                    "message": (
                        f"File {filename!r} already ingested ("
                        + ("same name & contents" if same_bytes else "same name")
                        + (f", supplier {ex_sup!r}" if ex_sup_n else "")
                        + "). Re-ingest refused; the raw copy is archived if this "
                          "dedup was wrong."
                    ),
                    "existing_filename": ex_fn,
                    "content_hash": content_hash,
                    "supplier_name": ex_sup,
                })
        finally:
            db.close()
    except DuplicateIngest:
        raise
    except Exception as e:  # a DB hiccup must never block intake
        logger.warning(f"Composite duplicate check failed: {e}")


# ─── attachment builders ──────────────────────────────────────────────────────

def buffer_attachment(file_name: str, content_type: Optional[str],
                      file_bytes: bytes) -> Dict[str, Any]:
    """An attachment that carries its own bytes (email / multipart upload)."""
    return {
        "fileName": file_name,
        "contentType": content_type or "application/octet-stream",
        "checksum": hashlib.sha256(file_bytes).hexdigest(),
        "contentId": None,
        "fileSize": len(file_bytes),
        "data": {"type": "Buffer", "data": list(file_bytes)},
    }


def media_attachment(file_name: str, content_type: Optional[str], media_id: str,
                     file_size: int = 0) -> Dict[str, Any]:
    """An attachment whose bytes are fetched lazily from 360dialog by media id."""
    return {
        "fileName": file_name,
        "contentType": content_type or "application/octet-stream",
        "checksum": "",
        "contentId": media_id,
        "fileSize": file_size,
        "data": {"id": media_id},
    }


def file_attachment(file_name: str, content_type: Optional[str], path: str,
                    file_size: int = 0, checksum: str = "") -> Dict[str, Any]:
    """An attachment whose bytes live in durable server storage (core.file_store).
    The job carries only the path, so payloads stay tiny and the file survives
    restarts / deploys / credit outages and can be retried anytime."""
    return {
        "fileName": file_name,
        "contentType": content_type or "application/octet-stream",
        "checksum": checksum or "",
        "contentId": None,
        "fileSize": file_size,
        "data": {"path": path},
    }


# ─── never-lose-a-file: archive the raw intake BEFORE any gate ─────────────────

def _attachment_bytes(att: Dict[str, Any]) -> Optional[bytes]:
    """Best-effort raw bytes of an attachment at intake, whatever its shape:
    inline Buffer (email / multipart upload), a durable file path, or None for a
    media-id reference whose bytes are only fetched later."""
    try:
        d = att.get("data")
        if isinstance(d, dict):
            if isinstance(d.get("data"), list):
                return bytes(d["data"])
            if d.get("path"):
                from core.file_store import load_file
                return load_file(d["path"])
        if isinstance(d, (bytes, bytearray)):
            return bytes(d)
        if att.get("carrier") == "path" and att.get("path"):
            from core.file_store import load_file
            return load_file(att["path"])
    except Exception:
        return None
    return None


def archive_raw_intake(job_id: str, dedup_filename: Optional[str],
                       channel: Optional[str], text_body: Optional[str],
                       attachments: Optional[List[Dict[str, Any]]]) -> None:
    """Durably archive the raw intake (email/body text + each attachment's bytes)
    in Postgres BEFORE the dedup/validation gates run. This is what makes
    "never lose a file" actually hold at the door: a DUPLICATE or otherwise
    rejected intake is bounced before processing, so without this it was never
    archived, never saved, gone (Samuel's BuzzBallz email, 2026-11-12). Entirely
    best-effort — it must never block or fail an ingest."""
    try:
        from core.raw_blob import save_blob
    except Exception:
        return
    try:
        if text_body and text_body.strip():
            base = dedup_filename or f"{channel or 'intake'}-{job_id}"
            name = base if base.lower().endswith(".txt") else base + ".body.txt"
            save_blob(job_id, name, "text/plain",
                      text_body.encode("utf-8", "ignore"))
    except Exception as e:
        logger.warning(f"intake archive (body) failed for {job_id}: {e}")
    for att in (attachments or []):
        try:
            b = _attachment_bytes(att)
            if b:
                save_blob(job_id, att.get("fileName") or att.get("name"),
                          att.get("contentType"), b)
        except Exception as e:
            logger.warning(f"intake archive (attachment) failed for {job_id}: {e}")


# ─── the single enqueue path ──────────────────────────────────────────────────

def enqueue_offer(*, source_channel: Optional[str] = None,
                  source_message_id: Optional[str] = None,
                  source_filename: Optional[str] = None,
                  supplier_email: Optional[str] = None,
                  supplier_name: Optional[str] = None,
                  sender_email: Optional[str] = None,
                  sender_name: Optional[str] = None,
                  subject: Optional[str] = None,
                  text_body: Optional[str] = None,
                  attachments: Optional[List[Dict[str, Any]]] = None,
                  content_hash: Optional[str] = None,
                  check_content_hash: bool = True,
                  received_at: Optional[str] = None) -> Dict[str, Any]:
    """Validate, dedup, and enqueue ONE offer for processing.

    Returns {"status":"accepted","job_id":..., "source_filename":...}.
    Raises DuplicateIngest on a filename or content-hash collision.

    `check_content_hash=False` stores the hash on the payload but skips the
    content-hash dedup query — used by the JSON /ingest path to preserve its
    historical behaviour (filename dedup only).
    """
    from schemas.ingest import IngestRequest
    from core.redis_client import redis_manager

    attachments = attachments or []
    job_id = str(uuid4())

    dedup_filename = generate_source_filename(
        source_filename=source_filename, attachments=attachments,
        supplier_email=supplier_email, supplier_name=supplier_name,
        source_message_id=source_message_id, job_id=job_id)

    # Archive the raw intake BEFORE the dedup gate, so nothing is ever lost at the
    # door — even a (possibly false) duplicate stays fully recoverable.
    archive_raw_intake(job_id, dedup_filename, source_channel, text_body, attachments)

    try:
        # Composite dedup: filename + content_hash + supplier (supplier is a
        # wildcard when unknown). Fixes the old filename-only collision that
        # dropped a genuinely different offer sharing a filename.
        check_duplicate_composite(dedup_filename, content_hash, supplier_name,
                                  use_content_hash=check_content_hash)
    except DuplicateIngest as dup:
        # Make the rejection VISIBLE (a dashboard "duplicate" row) instead of a
        # silent 400 that leaves no trace — so it can be reviewed and, if the
        # dedup was wrong, recovered from the archive above.
        try:
            from core.intake_log import record_intake, update_intake
            record_intake(job_id, channel=source_channel,
                          source_filename=dedup_filename, sender_name=sender_name,
                          sender_email=sender_email, supplier_name=supplier_name,
                          attachment_count=len(attachments),
                          has_text=bool(text_body), status="duplicate")
            _msg = dup.detail.get("message") if isinstance(dup.detail, dict) else None
            update_intake(job_id, error=_msg or "duplicate")
        except Exception as _e:
            logger.warning(f"duplicate intake record failed for {job_id}: {_e}")
        raise

    payload_dict = {
        "source_channel": source_channel,
        "source_message_id": source_message_id,
        "source_filename": dedup_filename,
        "supplier_email": supplier_email,
        "supplier_name": supplier_name,
        "sender_email": sender_email,
        "sender_name": sender_name,
        "subject": subject,
        "text_body": text_body,
        "attachments": attachments,
        "content_hash": content_hash,
        # client §6 — stamp arrival ONCE so a reprocess keeps the original
        # receipt time (age must not restart when the saved payload is re-run).
        # An explicit received_at (date-preserving reprocess of a file whose
        # saved payload has expired) is honoured; otherwise stamp now.
        "received_at": received_at or datetime.utcnow().isoformat(),
    }
    # Fail fast on a malformed payload here, not deep inside the worker.
    IngestRequest(**payload_dict)

    redis_manager.set_job_status(job_id, "processing")

    # Remember the payload (tiny now — it references saved files) so the job can
    # be re-queued later: credit-resume, /reprocess, or after any failure.
    try:
        from core.job_store import save_job_payload
        save_job_payload(job_id, payload_dict)
    except Exception as e:
        logger.warning(f"save_job_payload failed for {job_id}: {e}")

    # Instant, dashboard-visible intake record (received → processing → done/failed).
    try:
        from core.intake_log import record_intake
        record_intake(job_id, channel=source_channel,
                      source_filename=dedup_filename, sender_name=sender_name,
                      sender_email=sender_email, supplier_name=supplier_name,
                      attachment_count=len(attachments),
                      has_text=bool(text_body), status="queued")
    except Exception as e:  # visibility must never block ingest
        logger.warning(f"intake record failed for {job_id}: {e}")

    # Hand the job to the Celery worker. A transient broker/Redis blip must NOT
    # silently orphan the job at "queued" (which is exactly how files went
    # missing): retry the enqueue a few times, flag it delivered on success, and
    # if it still fails mark the intake FAILED (visible) instead of leaving a
    # fake "queued". The payload is already saved, so the job_recovery sweeper
    # re-enqueues it either way — no file is ever lost.
    # Lazy import breaks the cycle: workers.celery_tasks → (poller) → this module.
    from workers.celery_tasks import process_document_task
    try:
        process_document_task.apply_async(
            args=[job_id, payload_dict],
            retry=True,
            retry_policy={"max_retries": 3, "interval_start": 0.3,
                          "interval_step": 0.5, "interval_max": 2.0},
        )
        mark_delivered(job_id)
    except Exception as e:
        logger.error(f"enqueue to worker failed for {job_id} ({dedup_filename}): {e}")
        try:
            from core.intake_log import update_intake
            update_intake(job_id, status="failed",
                          error="could not reach the processing queue — will auto-retry")
        except Exception:
            pass
        # Deliberately not re-raised: the saved payload + sweeper recover it.

    logger.info(
        f"Enqueued offer job {job_id} via {source_channel or 'unknown'} "
        f"({len(attachments)} attachment(s), text={bool(text_body)}, "
        f"file={dedup_filename})")
    return {"status": "accepted", "job_id": job_id,
            "source_filename": dedup_filename}
