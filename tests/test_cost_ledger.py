"""Durable AI-cost ledger (Samuel point 6, 2026-12-08).

Covers the three surfaces Samuel asked for — per file, per month, per supplier —
plus idempotency (a re-record of the same job_id must not double-count) and
month isolation. Uses a minimal in-memory Redis stand-in so the test needs no
running server and exercises the real bytes-decoding path."""
import calendar
import json
import pytest

from core import cost_ledger
from core.redis_client import redis_manager


class FakeRedis:
    """Just enough of redis-py (decode_responses=False) for cost_ledger."""
    def __init__(self):
        self.kv = {}        # str -> bytes
        self.z = {}         # str -> {member(str): score(float)}
        self.h = {}         # str -> {field(str): str}
        self.s = {}         # str -> set(str)

    def set(self, k, v, nx=False, ex=None):
        if nx and k in self.kv:
            return None
        self.kv[k] = v.encode() if isinstance(v, str) else v
        return True

    def get(self, k):
        return self.kv.get(k)

    def delete(self, *keys):
        for k in keys:
            self.kv.pop(k, None)

    def zadd(self, k, mapping):
        self.z.setdefault(k, {}).update(mapping)

    def zcard(self, k):
        return len(self.z.get(k, {}))

    def _sorted(self, k):
        return sorted(self.z.get(k, {}).items(), key=lambda kv: kv[1])

    def zrange(self, k, start, end):
        members = [m for m, _ in self._sorted(k)]
        end = len(members) - 1 if end == -1 else end
        return [m.encode() for m in members[start:end + 1]]

    def zrevrange(self, k, start, end):
        members = [m for m, _ in reversed(self._sorted(k))]
        end = len(members) - 1 if end == -1 else end
        return [m.encode() for m in members[start:end + 1]]

    def zrem(self, k, *members):
        for m in members:
            self.z.get(k, {}).pop(m.decode() if isinstance(m, bytes) else m, None)

    def hincrbyfloat(self, k, field, amount):
        h = self.h.setdefault(k, {})
        h[field] = str(float(h.get(field, "0")) + float(amount))
        return h[field]

    def hincrby(self, k, field, amount):
        h = self.h.setdefault(k, {})
        h[field] = str(int(float(h.get(field, "0"))) + int(amount))
        return h[field]

    def hgetall(self, k):
        return {f.encode(): v.encode() for f, v in self.h.get(k, {}).items()}

    def sadd(self, k, *members):
        self.s.setdefault(k, set()).update(members)

    def smembers(self, k):
        return {m.encode() for m in self.s.get(k, set())}


@pytest.fixture
def fake(monkeypatch):
    fr = FakeRedis()
    monkeypatch.setattr(redis_manager, "use_redis", True)
    monkeypatch.setattr(redis_manager, "client", fr)
    return fr


def _usage(cost, calls=1, pt=100, ct=20, model="gpt-4o"):
    return {"calls": calls, "prompt_tokens": pt, "completion_tokens": ct,
            "cost_usd": cost, "by_model": {model: {"calls": calls,
            "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost}}}


def _at(monkeypatch, ts):
    monkeypatch.setattr(cost_ledger.time, "time", lambda: ts)


# 2026-12 and 2026-11 reference timestamps (UTC), computed so the YYYY-MM the
# ledger derives via gmtime() is unambiguous.
TS_DEC = float(calendar.timegm((2026, 12, 8, 0, 0, 0)))
TS_NOV = float(calendar.timegm((2026, 11, 13, 0, 0, 0)))


def test_per_file_cost_recorded(fake, monkeypatch):
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("job1", _usage(0.47), supplier_name="Valehaven",
                       source_filename="VH1201.xlsx", channel="email")
    assert cost_ledger.file_cost("job1") == pytest.approx(0.47)
    recent = cost_ledger.recent_files()
    assert len(recent) == 1
    assert recent[0]["source_filename"] == "VH1201.xlsx"
    assert recent[0]["supplier_name"] == "Valehaven"
    assert recent[0]["month"] == "2026-12"


def test_monthly_summary_and_suppliers(fake, monkeypatch):
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("a", _usage(0.50), supplier_name="Valehaven")
    cost_ledger.record("b", _usage(0.30), supplier_name="Valehaven")
    cost_ledger.record("c", _usage(0.90), supplier_name="Northbridge")
    s = cost_ledger.month_summary("2026-12")
    assert s["month"] == "2026-12"
    assert s["cost_usd"] == pytest.approx(1.70)
    assert s["files"] == 3
    # Suppliers sorted by cost desc: Northbridge 0.90 > Valehaven 0.80.
    assert [x["supplier_name"] for x in s["suppliers"]] == ["Northbridge", "Valehaven"]
    assert s["suppliers"][0]["cost_usd"] == pytest.approx(0.90)
    assert s["suppliers"][1]["cost_usd"] == pytest.approx(0.80)
    assert s["suppliers"][1]["files"] == 2


def test_idempotent_no_double_count(fake, monkeypatch):
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("dup", _usage(0.25), supplier_name="Valehaven")
    cost_ledger.record("dup", _usage(0.25), supplier_name="Valehaven")  # same job_id
    s = cost_ledger.month_summary("2026-12")
    assert s["cost_usd"] == pytest.approx(0.25)
    assert s["files"] == 1
    assert len(cost_ledger.recent_files()) == 1


def test_zero_cost_excel_file_recorded_free(fake, monkeypatch):
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("xl", _usage(0.0, calls=0, pt=0, ct=0),
                       supplier_name="Valehaven", source_filename="direct.xlsx")
    assert cost_ledger.file_cost("xl") == 0.0
    s = cost_ledger.month_summary("2026-12")
    assert s["files"] == 1
    assert s["cost_usd"] == 0.0
    assert s["suppliers"][0]["cost_usd"] == 0.0


def test_months_isolated(fake, monkeypatch):
    _at(monkeypatch, TS_NOV)
    cost_ledger.record("nov", _usage(1.00), supplier_name="Valehaven")
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("dec", _usage(0.40), supplier_name="Valehaven")
    assert cost_ledger.month_summary("2026-11")["cost_usd"] == pytest.approx(1.00)
    assert cost_ledger.month_summary("2026-12")["cost_usd"] == pytest.approx(0.40)
    ms = {m["month"]: m for m in cost_ledger.months()}
    assert set(ms) == {"2026-11", "2026-12"}
    # months() is newest-first.
    assert cost_ledger.months()[0]["month"] == "2026-12"
    t = cost_ledger.totals()
    assert t["cost_usd"] == pytest.approx(1.40)
    assert t["files"] == 2
    assert t["months"] == 2
    # All-time per-supplier spans both months.
    allsupl = cost_ledger.suppliers(None)
    assert allsupl[0]["supplier_name"] == "Valehaven"
    assert allsupl[0]["cost_usd"] == pytest.approx(1.40)
    assert allsupl[0]["files"] == 2


def test_missing_supplier_bucketed(fake, monkeypatch):
    _at(monkeypatch, TS_DEC)
    cost_ledger.record("ns", _usage(0.10), supplier_name=None)
    s = cost_ledger.month_summary("2026-12")
    assert s["suppliers"][0]["supplier_name"] == "(unknown supplier)"


def test_safe_noop_without_redis(monkeypatch):
    monkeypatch.setattr(redis_manager, "use_redis", False)
    monkeypatch.setattr(redis_manager, "client", None)
    # None of these raise; all return empty/None.
    cost_ledger.record("x", _usage(0.5), supplier_name="S")
    assert cost_ledger.file_cost("x") is None
    assert cost_ledger.recent_files() == []
    assert cost_ledger.months() == []
    assert cost_ledger.month_summary("2026-12")["cost_usd"] == 0.0
    assert cost_ledger.totals()["files"] == 0
