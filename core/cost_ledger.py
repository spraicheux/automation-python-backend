"""core/cost_ledger.py

Durable, Redis-backed AI-cost ledger for the per-file / monthly / per-supplier
cost monitoring Samuel asked for (2026-12-08, point 6).

The per-job usage key (``usage:<job_id>``) written by the worker — see
``core.openai_client`` — expires after 24h and carries no supplier/filename, so
it cannot answer "how much did we spend this month" or "which supplier costs the
most". This ledger keeps a PERMANENT rollup (monthly totals + per-supplier
spend never expire) plus a capped, long-lived per-file list for the recent view.

Token COUNTS are exact from the OpenAI API; the USD figure uses the static
per-million rates in ``core.openai_client._PRICE_PER_M`` — reconcile against the
OpenAI invoice for the authoritative bill. An Excel file read with no AI is
recorded at $0.00, so the breakdown also shows which formats are already free.

Deliberately Redis-only, same pattern as ``core/intake_log.py``: no DDL, safe
no-ops when Redis is unavailable, and recording NEVER raises into the worker.
Recording is idempotent per ``job_id`` (a re-record of the same job does not
double-count), while a genuine reprocess under a new job_id counts as the real
second spend it is.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from core.redis_client import redis_manager

logger = logging.getLogger(__name__)

# Keys. Aggregates (month:* / supl:* / months) are PERMANENT (no TTL). Per-file
# records are kept long but finite so the ledger can't grow without bound.
_FILE = "aicost:file:"            # + job_id -> json (one file's cost record)
_FILES_INDEX = "aicost:files"     # sorted set: job_id -> ts
_MONTH = "aicost:month:"          # + YYYY-MM -> hash of monthly totals
_MONTHS = "aicost:months"         # set of every YYYY-MM seen
_SUPL = "aicost:supl:"            # + YYYY-MM | all -> hash supplier -> cost_usd
_SUPLF = "aicost:suplf:"          # + YYYY-MM | all -> hash supplier -> file count

_FILE_TTL = 180 * 24 * 3600       # per-file records live ~6 months
_MAX_FILES = 1000                 # cap the recent-file index
_UNKNOWN = "(unknown supplier)"


def _r():
    if redis_manager.use_redis and redis_manager.client:
        return redis_manager.client
    return None


def _dec(v: Any) -> str:
    return v.decode() if isinstance(v, (bytes, bytearray)) else str(v)


def _supplier(name: Optional[str]) -> str:
    s = (name or "").strip()
    return s if s else _UNKNOWN


def record(job_id: str, usage: Dict[str, Any], *,
           supplier_name: Optional[str] = None,
           source_filename: Optional[str] = None,
           channel: Optional[str] = None) -> None:
    """Record a finished job's AI cost into the durable ledger. Idempotent per
    job_id. ``usage`` is the dict returned by ``core.openai_client.usage_finish``
    (keys: calls, prompt_tokens, completion_tokens, cost_usd, by_model)."""
    r = _r()
    if not r or not job_id or usage is None:
        return
    try:
        ts = time.time()
        month = time.strftime("%Y-%m", time.gmtime(ts))
        supplier = _supplier(supplier_name)
        cost = float(usage.get("cost_usd", 0.0) or 0.0)
        calls = int(usage.get("calls", 0) or 0)
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)

        rec = {
            "job_id": job_id, "ts": round(ts, 3), "month": month,
            "source_filename": source_filename, "supplier_name": supplier,
            "channel": channel, "cost_usd": round(cost, 4), "calls": calls,
            "prompt_tokens": pt, "completion_tokens": ct,
            "by_model": usage.get("by_model") or {},
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)),
        }

        # Idempotency gate: only the FIRST record for a job_id touches the
        # aggregates. set(nx=True) is atomic, so a double call can't double-count.
        first = r.set(_FILE + job_id, json.dumps(rec), nx=True, ex=_FILE_TTL)
        if not first:
            return

        r.zadd(_FILES_INDEX, {job_id: ts})
        # Trim the per-file index (and the now-orphaned records) to _MAX_FILES.
        n = r.zcard(_FILES_INDEX)
        if n > _MAX_FILES:
            old = r.zrange(_FILES_INDEX, 0, n - _MAX_FILES - 1)
            if old:
                r.zrem(_FILES_INDEX, *old)
                r.delete(*[_FILE + _dec(o) for o in old])

        # Permanent monthly + supplier rollups (never expire).
        mk = _MONTH + month
        r.hincrbyfloat(mk, "cost_usd", cost)
        r.hincrby(mk, "calls", calls)
        r.hincrby(mk, "prompt_tokens", pt)
        r.hincrby(mk, "completion_tokens", ct)
        r.hincrby(mk, "files", 1)
        r.sadd(_MONTHS, month)

        for scope in (month, "all"):
            r.hincrbyfloat(_SUPL + scope, supplier, cost)
            r.hincrby(_SUPLF + scope, supplier, 1)
    except Exception as e:
        logger.warning(f"cost_ledger.record failed for {job_id}: {e}")


def file_cost(job_id: str) -> Optional[float]:
    """Quick per-file USD lookup (for enriching the intake feed). None if the
    job was never metered."""
    r = _r()
    if not r or not job_id:
        return None
    try:
        raw = r.get(_FILE + job_id)
        if not raw:
            return None
        return float(json.loads(_dec(raw)).get("cost_usd", 0.0) or 0.0)
    except Exception:
        return None


def recent_files(limit: int = 50) -> List[Dict[str, Any]]:
    r = _r()
    if not r:
        return []
    try:
        ids = r.zrevrange(_FILES_INDEX, 0, max(0, limit - 1))
        out: List[Dict[str, Any]] = []
        for jid in ids:
            raw = r.get(_FILE + _dec(jid))
            if raw:
                out.append(json.loads(_dec(raw)))
        return out
    except Exception as e:
        logger.warning(f"cost_ledger.recent_files failed: {e}")
        return []


def _month_hash(r, month: str) -> Dict[str, Any]:
    h = r.hgetall(_MONTH + month) or {}
    g = lambda k, d="0": _dec(h.get(k.encode()) or h.get(k) or d)
    return {
        "month": month,
        "cost_usd": round(float(g("cost_usd")), 4),
        "calls": int(float(g("calls"))),
        "prompt_tokens": int(float(g("prompt_tokens"))),
        "completion_tokens": int(float(g("completion_tokens"))),
        "files": int(float(g("files"))),
    }


def months() -> List[Dict[str, Any]]:
    """All months with spend, most recent first."""
    r = _r()
    if not r:
        return []
    try:
        ms = sorted({_dec(m) for m in (r.smembers(_MONTHS) or set())}, reverse=True)
        return [_month_hash(r, m) for m in ms]
    except Exception as e:
        logger.warning(f"cost_ledger.months failed: {e}")
        return []


def suppliers(month: Optional[str] = None) -> List[Dict[str, Any]]:
    """Per-supplier spend for a month (``YYYY-MM``), or all-time when month is
    None. Sorted by cost descending."""
    r = _r()
    if not r:
        return []
    try:
        scope = month or "all"
        cost_h = r.hgetall(_SUPL + scope) or {}
        file_h = r.hgetall(_SUPLF + scope) or {}
        files = {_dec(k): int(float(_dec(v))) for k, v in file_h.items()}
        out = []
        for k, v in cost_h.items():
            name = _dec(k)
            out.append({
                "supplier_name": name,
                "cost_usd": round(float(_dec(v)), 4),
                "files": files.get(name, 0),
            })
        out.sort(key=lambda x: x["cost_usd"], reverse=True)
        return out
    except Exception as e:
        logger.warning(f"cost_ledger.suppliers failed: {e}")
        return []


def month_summary(month: Optional[str] = None) -> Dict[str, Any]:
    """Totals + per-supplier breakdown for a given month (defaults to the
    current UTC month)."""
    r = _r()
    m = month or time.strftime("%Y-%m", time.gmtime())
    if not r:
        return {"month": m, "cost_usd": 0.0, "calls": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "files": 0, "suppliers": []}
    summary = _month_hash(r, m)
    summary["suppliers"] = suppliers(m)
    return summary


def totals() -> Dict[str, Any]:
    """All-time totals, summed across every recorded month."""
    all_months = months()
    return {
        "cost_usd": round(sum(x["cost_usd"] for x in all_months), 4),
        "files": sum(x["files"] for x in all_months),
        "calls": sum(x["calls"] for x in all_months),
        "prompt_tokens": sum(x["prompt_tokens"] for x in all_months),
        "completion_tokens": sum(x["completion_tokens"] for x in all_months),
        "months": len(all_months),
    }
