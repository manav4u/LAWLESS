
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lawless.optimization.durable_campaign_anchor import (
    DurableAnchorError,
    DurableCampaignAnchor,
    PendingOperationError,
    UNIT_CONVENTION,
    canonical,
    elapsed_to_units,
    record_hash,
    sha256_bytes,
    validate_evidence,
    validate_timing_record,
)


MANIFEST = "1" * 64
SCHEDULE = "2" * 64


def ledger(
    campaign="campaign-test",
    version=0,
    reserved=0,
    actual=0,
    candidates=0,
):
    return {
        "campaign_id": campaign,
        "manifest_sha256": MANIFEST,
        "schedule_sha256": SCHEDULE,
        "compute_limit_units": 10_000_000,
        "candidate_limit": 100,
        "version": version,
        "cumulative_reserved_units": reserved,
        "cumulative_actual_units": actual,
        "cumulative_candidates": candidates,
        "reservations": [],
        "usages": [],
        "previous_hash": None,
    }


def record(
    digest,
    version,
    previous,
    reserved=0,
    actual=0,
    candidates=0,
):
    return {
        "campaign_id": "campaign-test",
        "version": version,
        "ledger_sha256": digest,
        "previous_anchor_sha256": (
            None if previous is None else record_hash(previous)
        ),
        "cumulative_reserved_units": reserved,
        "cumulative_actual_units": actual,
        "cumulative_candidates": candidates,
    }


def adapter(path):
    return DurableCampaignAnchor(
        path,
        "campaign-test",
        MANIFEST,
        SCHEDULE,
        10_000_000,
        100,
    )


def create(path):
    a = adapter(path)
    initial = ledger()
    a.initialize(initial)
    return a


def test_initialization_and_c11_inner_hash(tmp_path):
    a = create(tmp_path)
    head = a._read_head()
    inner = ledger()
    digest = sha256_bytes(canonical(inner))
    assert head["record"]["ledger_sha256"] == digest
    assert a.read("campaign-test") == head["record"]


def test_prepared_operation_is_not_committed_or_promoted(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    new = ledger(version=1, reserved=5, candidates=1)
    digest = sha256_bytes(canonical(new))
    proposed = record(digest, 1, current, reserved=5, candidates=1)

    a.prepare_operation("reserve-001", proposed, new)

    # Ordinary read must refuse rather than promote.
    with pytest.raises(PendingOperationError):
        a.read("campaign-test")

    head = a._read_head()
    assert head["record"]["version"] == 0
    assert head["record"]["cumulative_reserved_units"] == 0


def test_matching_retry_completes_prepared_operation(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    new = ledger(version=1, reserved=5, candidates=1)
    digest = sha256_bytes(canonical(new))
    proposed = record(digest, 1, current, reserved=5, candidates=1)

    a.prepare_operation("reserve-001", proposed, new)
    result = a.complete_prepared_operation(
        "reserve-001", 0, proposed, new
    )
    assert result == proposed
    assert a.read("campaign-test") == proposed


def test_wrong_operation_id_cannot_complete(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    new = ledger(version=1, reserved=5, candidates=1)
    digest = sha256_bytes(canonical(new))
    proposed = record(digest, 1, current, reserved=5, candidates=1)

    a.prepare_operation("reserve-001", proposed, new)
    with pytest.raises(DurableAnchorError):
        a.complete_prepared_operation(
            "different-operation", 0, proposed, new
        )
    assert a._read_head()["record"]["version"] == 0


def test_substituted_ledger_cannot_complete(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    prepared = ledger(version=1, reserved=5, candidates=1)
    digest = sha256_bytes(canonical(prepared))
    proposed = record(digest, 1, current, reserved=5, candidates=1)
    a.prepare_operation("reserve-001", proposed, prepared)

    substituted = ledger(version=1, reserved=9, candidates=1)
    with pytest.raises(DurableAnchorError):
        a.complete_prepared_operation(
            "reserve-001", 0, proposed, substituted
        )
    assert a._read_head()["record"]["version"] == 0


def test_head_commit_survives_fresh_process_reconciliation(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    new = ledger(version=1, reserved=7, candidates=1)
    digest = sha256_bytes(canonical(new))
    proposed = record(digest, 1, current, reserved=7, candidates=1)

    a.prepare_operation("reserve-002", proposed, new)
    a.complete_prepared_operation("reserve-002", 0, proposed, new)

    script = """
import sys
from lawless.optimization.durable_campaign_anchor import DurableCampaignAnchor
p=sys.argv[1]
a=DurableCampaignAnchor(p,'campaign-test',%r,%r,10000000,100)
x=a.reconcile_committed_head()
assert x['version']==1
assert x['cumulative_reserved_units']==7
""" % (MANIFEST, SCHEDULE)
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
    )


def test_fresh_process_does_not_promote_prepared_operation(tmp_path):
    create(tmp_path)
    script = """
import sys
from lawless.optimization.durable_campaign_anchor import (
 DurableCampaignAnchor, canonical, sha256_bytes, record_hash
)
p=sys.argv[1]
a=DurableCampaignAnchor(p,'campaign-test',%r,%r,10000000,100)
cur=a.read('campaign-test')
new={
 'campaign_id':'campaign-test','manifest_sha256':%r,
 'schedule_sha256':%r,'compute_limit_units':10000000,
 'candidate_limit':100,'version':1,
 'cumulative_reserved_units':8,'cumulative_actual_units':0,
 'cumulative_candidates':1,'reservations':[],'usages':[],
 'previous_hash':None
}
digest=sha256_bytes(canonical(new))
rec={'campaign_id':'campaign-test','version':1,
 'ledger_sha256':digest,'previous_anchor_sha256':record_hash(cur),
 'cumulative_reserved_units':8,'cumulative_actual_units':0,
 'cumulative_candidates':1}
a.prepare_operation('reserve-fresh',rec,new)
""" % (MANIFEST, SCHEDULE, MANIFEST, SCHEDULE)
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
    )

    fresh = adapter(tmp_path)
    with pytest.raises(PendingOperationError):
        fresh.read("campaign-test")
    assert fresh._read_head()["record"]["version"] == 0


def test_fresh_process_explicit_retry_completion(tmp_path):
    create(tmp_path)
    prepare_script = """
import sys
from lawless.optimization.durable_campaign_anchor import (
 DurableCampaignAnchor, canonical, sha256_bytes, record_hash
)
p=sys.argv[1]
a=DurableCampaignAnchor(p,'campaign-test',%r,%r,10000000,100)
cur=a.read('campaign-test')
new={'campaign_id':'campaign-test','manifest_sha256':%r,
 'schedule_sha256':%r,'compute_limit_units':10000000,
 'candidate_limit':100,'version':1,
 'cumulative_reserved_units':4,'cumulative_actual_units':0,
 'cumulative_candidates':1,'reservations':[],'usages':[],
 'previous_hash':None}
digest=sha256_bytes(canonical(new))
rec={'campaign_id':'campaign-test','version':1,
 'ledger_sha256':digest,'previous_anchor_sha256':record_hash(cur),
 'cumulative_reserved_units':4,'cumulative_actual_units':0,
 'cumulative_candidates':1}
a.prepare_operation('reserve-retry',rec,new)
""" % (MANIFEST, SCHEDULE, MANIFEST, SCHEDULE)
    subprocess.run(
        [sys.executable, "-c", prepare_script, str(tmp_path)],
        check=True,
    )

    completion_script = """
import sys
from lawless.optimization.durable_campaign_anchor import (
 DurableCampaignAnchor, canonical, sha256_bytes, record_hash
)
p=sys.argv[1]
a=DurableCampaignAnchor(p,'campaign-test',%r,%r,10000000,100)
head=a._read_head()
cur=head['record']
new={'campaign_id':'campaign-test','manifest_sha256':%r,
 'schedule_sha256':%r,'compute_limit_units':10000000,
 'candidate_limit':100,'version':1,
 'cumulative_reserved_units':4,'cumulative_actual_units':0,
 'cumulative_candidates':1,'reservations':[],'usages':[],
 'previous_hash':None}
digest=sha256_bytes(canonical(new))
rec={'campaign_id':'campaign-test','version':1,
 'ledger_sha256':digest,'previous_anchor_sha256':record_hash(cur),
 'cumulative_reserved_units':4,'cumulative_actual_units':0,
 'cumulative_candidates':1}
a.complete_prepared_operation('reserve-retry',0,rec,new)
assert a.read('campaign-test')['version']==1
""" % (MANIFEST, SCHEDULE, MANIFEST, SCHEDULE)
    subprocess.run(
        [sys.executable, "-c", completion_script, str(tmp_path)],
        check=True,
    )


def test_convention_mismatch_rejected(tmp_path):
    a = create(tmp_path)
    new = ledger(version=1)
    new["usages"] = [{
        "reservation_id": "r",
        "actual_units": 1,
        "terminal_status": "returned",
        "measurement_source": "x",
        "unit_convention": "future-convention",
    }]
    with pytest.raises(DurableAnchorError):
        a._validate_usage_convention(new)


def test_legacy_usage_without_convention_is_not_reinterpreted(tmp_path):
    a = create(tmp_path)
    legacy = ledger()
    legacy["usages"] = [{
        "reservation_id": "legacy-r",
        "actual_units": 12,
        "terminal_status": "returned",
        "measurement_source": "legacy",
    }]
    a._validate_usage_convention(legacy)
    assert "unit_convention" not in legacy["usages"][0]


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.000001, 1),
        (0.000002, 2),
        (0.0000011, 2),
        (0.1, 100001),
        (1.0, 1000000),
        (123456789.0, 123456789000000),
    ],
)
def test_conversion(value, expected):
    assert elapsed_to_units(value) == expected


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 0.0, -0.1],
)
def test_invalid_elapsed_rejected(value):
    with pytest.raises(ValueError):
        elapsed_to_units(value)


def test_float_product_inexact_uses_exact_float_ceiling():
    from decimal import Decimal, ROUND_CEILING

    value = 0.1
    units = elapsed_to_units(value)

    expected = int(
        (Decimal.from_float(value) * Decimal(1_000_000))
        .to_integral_value(rounding=ROUND_CEILING)
    )

    assert units == expected
    assert units == 100001


def test_timing_evidence_digest_and_convention(tmp_path):
    sample = {
        "candidate_id": "candidate-001",
        "elapsed_seconds": 0.0000011,
        "ended_epoch": 1.1,
        "error": None,
        "generation": 0,
        "method": "GA",
        "phase": "search",
        "seed": 11,
        "started_epoch": 1.0,
        "status": "returned",
    }
    path = tmp_path / "timing.jsonl"
    raw = canonical(sample) + b"\n"
    path.write_bytes(raw)
    digest = sha256_bytes(raw)

    evidence = validate_evidence(
        path, 1, digest, "candidate-001", "search",
        "GA", 11, 0, "returned",
    )
    assert evidence["actual_units"] == 2
    assert evidence["unit_convention"] == UNIT_CONVENTION
    assert evidence["measurement_source"]


def test_error_episode_measured_usage_not_zero(tmp_path):
    sample = {
        "candidate_id": "candidate-002",
        "elapsed_seconds": 0.000002,
        "ended_epoch": 1.2,
        "error": {"type": "RuntimeError", "message": "failure"},
        "generation": None,
        "method": "CMA-ES",
        "phase": "heldout",
        "seed": 101,
        "started_epoch": 1.0,
        "status": "error",
    }
    assert validate_timing_record(sample) == 2


def test_evidence_tampering_rejected(tmp_path):
    sample = {
        "candidate_id": "candidate-001",
        "elapsed_seconds": 0.000001,
        "ended_epoch": 1.1,
        "error": None,
        "generation": 0,
        "method": "GA",
        "phase": "search",
        "seed": 11,
        "started_epoch": 1.0,
        "status": "returned",
    }
    path = tmp_path / "timing.jsonl"
    raw = canonical(sample) + b"\n"
    path.write_bytes(raw)
    digest = sha256_bytes(raw)
    path.write_bytes(raw.replace(b"candidate-001", b"candidate-002"))
    with pytest.raises(DurableAnchorError):
        validate_evidence(
            path, 1, digest, "candidate-001", "search",
            "GA", 11, 0, "returned",
        )


def test_real_subprocess_lock_contention(tmp_path):
    a = create(tmp_path)
    acquired = tmp_path / "acquired"
    release = tmp_path / "release"

    holder_script = """
import sys,time
from pathlib import Path
from lawless.optimization.durable_campaign_anchor import _FileLock
p=Path(sys.argv[1]); acquired=Path(sys.argv[2]); release=Path(sys.argv[3])
with _FileLock(p):
 acquired.write_text('yes')
 while not release.exists(): time.sleep(.02)
"""
    holder = subprocess.Popen(
        [
            sys.executable, "-c", holder_script,
            str(a.lock_path), str(acquired), str(release),
        ]
    )
    deadline = time.monotonic() + 5
    while not acquired.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert acquired.exists()

    contender_script = """
import sys
from pathlib import Path
from lawless.optimization.durable_campaign_anchor import _FileLock
p=Path(sys.argv[1]); out=Path(sys.argv[2])
with _FileLock(p):
 out.write_text('yes')
"""
    contender = subprocess.Popen(
        [
            sys.executable, "-c", contender_script,
            str(a.lock_path), str(tmp_path / "contender-acquired"),
        ]
    )
    time.sleep(0.3)
    assert not (tmp_path / "contender-acquired").exists()

    release.write_text("release")
    holder.wait(timeout=5)
    contender.wait(timeout=5)
    assert (tmp_path / "contender-acquired").exists()


def test_real_subprocess_conflicting_cas_rejected(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    proposed_ledger = ledger(version=1, reserved=5, candidates=1)
    digest = sha256_bytes(canonical(proposed_ledger))
    proposed = record(digest, 1, current, reserved=5, candidates=1)
    a.prepare_operation("reserve-conflict", proposed, proposed_ledger)

    script = """
import sys
from lawless.optimization.durable_campaign_anchor import DurableCampaignAnchor
p=sys.argv[1]
a=DurableCampaignAnchor(p,'campaign-test',%r,%r,10000000,100)
try:
 a.complete_prepared_operation('wrong-id',0,%r,%r)
except Exception:
 raise SystemExit(3)
raise SystemExit(0)
""" % (MANIFEST, SCHEDULE, proposed, proposed_ledger)
    # Expected rejection is the subprocess's successful outcome.
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
    )
    assert result.returncode == 3
    assert a._read_head()["record"]["version"] == 0


def test_head_advance_is_commit_point_and_counters_once(tmp_path):
    a = create(tmp_path)
    current = a.read("campaign-test")
    new = ledger(version=1, reserved=100, candidates=1)
    digest = sha256_bytes(canonical(new))
    proposed = record(digest, 1, current, reserved=100, candidates=1)
    a.prepare_operation("reserve-once", proposed, new)
    a.complete_prepared_operation("reserve-once", 0, proposed, new)

    committed = a.read("campaign-test")
    assert committed["cumulative_reserved_units"] == 100

    a.reconcile_committed_head()
    assert a.read("campaign-test")["cumulative_reserved_units"] == 100


def test_incomplete_journal_tail_fails_closed(tmp_path):
    a = create(tmp_path)
    with a.journal_path.open("ab") as stream:
        stream.write(b'{"partial":')
        stream.flush()
        os.fsync(stream.fileno())
    with pytest.raises(DurableAnchorError):
        a.read("campaign-test")


# C12 Increment 2: historical chain validation repair tests.


def _create_committed_chain(path, operation_count=3):
    a = create(path)
    current = a.read("campaign-test")

    for version in range(1, operation_count + 1):
        reserved = version * 10
        actual = version * 2
        candidates = version

        new = ledger(
            version=version,
            reserved=reserved,
            actual=actual,
            candidates=candidates,
        )
        digest = sha256_bytes(canonical(new))
        proposed = record(
            digest,
            version,
            current,
            reserved=reserved,
            actual=actual,
            candidates=candidates,
        )

        operation_id = f"chain-operation-{version}"
        a.prepare_operation(operation_id, proposed, new)
        a.complete_prepared_operation(
            operation_id, version - 1, proposed, new
        )
        current = proposed

    return a


def _rewrite_historical_chain(a, entries, head, broken_anchor_position=None):
    """
    Recompute entry hashes and journal links after adversarial record
    mutations. Rebuild anchor predecessor hashes except at the designated
    broken position, so each fixture is hash-consistent internally.
    """
    previous_journal_hash = None
    previous_record = None

    for position, entry in enumerate(entries):
        entry["previous_journal_hash"] = previous_journal_hash

        rec = entry["record"]

        if position == 0:
            rec["previous_anchor_sha256"] = None
        elif position != broken_anchor_position:
            rec["previous_anchor_sha256"] = record_hash(previous_record)

        entry["snapshot_sha256"] = rec["ledger_sha256"]
        entry["entry_hash"] = record_hash({
            key: value for key, value in entry.items()
            if key != "entry_hash"
        })

        previous_journal_hash = entry["entry_hash"]
        previous_record = rec

    head["journal_hash"] = entries[-1]["entry_hash"]
    head["record"] = entries[-1]["record"]
    head["snapshot_sha256"] = entries[-1]["snapshot_sha256"]

    a.journal_path.write_bytes(
        b"".join(canonical(entry) + b"\n" for entry in entries)
    )
    a._write_head(head)


def _mutated_chain_fixture(path, mutate, broken_anchor_position=None):
    a = _create_committed_chain(path, operation_count=3)
    entries = a._read_journal()
    head = a._read_head()

    mutate(entries)

    _rewrite_historical_chain(
        a,
        entries,
        head,
        broken_anchor_position=broken_anchor_position,
    )
    return a


def test_historical_version_skip_rejected(tmp_path):
    def mutate(entries):
        entries[1]["record"]["version"] = 2

    a = _mutated_chain_fixture(tmp_path, mutate)

    with pytest.raises(DurableAnchorError):
        a.read("campaign-test")


def test_historical_version_regression_rejected(tmp_path):
    def mutate(entries):
        entries[2]["record"]["version"] = 1

    a = _mutated_chain_fixture(tmp_path, mutate)

    with pytest.raises(DurableAnchorError):
        a.read("campaign-test")


def test_historical_previous_anchor_mismatch_rejected(tmp_path):
    def mutate(entries):
        entries[2]["record"]["previous_anchor_sha256"] = "0" * 64

    a = _mutated_chain_fixture(
        tmp_path,
        mutate,
        broken_anchor_position=2,
    )

    with pytest.raises(DurableAnchorError):
        a.read("campaign-test")


@pytest.mark.parametrize(
    "counter",
    [
        "cumulative_reserved_units",
        "cumulative_actual_units",
        "cumulative_candidates",
    ],
)
def test_historical_counter_regression_rejected(tmp_path, counter):
    def mutate(entries):
        entries[2]["record"][counter] = 0

    a = _mutated_chain_fixture(tmp_path, mutate)

    with pytest.raises(DurableAnchorError):
        a.read("campaign-test")


def test_valid_multi_operation_chain_recovers_in_fresh_process(tmp_path):
    a = _create_committed_chain(tmp_path, operation_count=3)
    committed = a.read("campaign-test")

    assert committed["version"] == 3
    assert committed["cumulative_reserved_units"] == 30
    assert committed["cumulative_actual_units"] == 6
    assert committed["cumulative_candidates"] == 3

    script = """
import sys
from lawless.optimization.durable_campaign_anchor import DurableCampaignAnchor

p = sys.argv[1]
a = DurableCampaignAnchor(p, 'campaign-test', %r, %r, 10000000, 100)
record = a.read('campaign-test')
assert record['version'] == 3
assert record['cumulative_reserved_units'] == 30
assert record['cumulative_actual_units'] == 6
assert record['cumulative_candidates'] == 3
""" % (MANIFEST, SCHEDULE)

    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
    )


def test_valid_committed_ledger_reconciliation_in_fresh_process(tmp_path):
    a = _create_committed_chain(tmp_path, operation_count=3)
    committed = a.read("campaign-test")

    assert committed["version"] == 3

    script = """
import sys
from lawless.optimization.durable_campaign_anchor import DurableCampaignAnchor

p = sys.argv[1]
a = DurableCampaignAnchor(p, 'campaign-test', %r, %r, 10000000, 100)
ledger = a.reconcile_committed_head()
assert ledger['version'] == 3
assert ledger['cumulative_reserved_units'] == 30
assert ledger['cumulative_actual_units'] == 6
assert ledger['cumulative_candidates'] == 3
assert a.read('campaign-test')['version'] == 3
""" % (MANIFEST, SCHEDULE)

    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
    )

# C12 Increment 3 Delivery 1: committed-state reads with a pending tail.


def test_read_committed_allow_pending_returns_head_without_promotion(
    tmp_path,
):
    a = create(tmp_path)
    committed = a.read("campaign-test")

    proposed_ledger = ledger(
        version=1,
        reserved=5,
        candidates=1,
    )
    digest = sha256_bytes(canonical(proposed_ledger))
    proposed = record(
        digest,
        1,
        committed,
        reserved=5,
        candidates=1,
    )

    a.prepare_operation(
        "read-pending-001",
        proposed,
        proposed_ledger,
    )

    result = a.read_committed_allow_pending("campaign-test")

    assert result == committed
    assert result["version"] == 0
    assert a._read_head()["record"] == committed

    # The pending successor remains present and is not promoted.
    entries = a._read_journal()
    assert len(entries) == 2
    assert entries[-1]["operation_id"] == "read-pending-001"
    assert entries[-1]["record"] == proposed


def test_strict_read_still_rejects_pending_after_tolerant_read(tmp_path):
    a = create(tmp_path)
    committed = a.read("campaign-test")

    proposed_ledger = ledger(
        version=1,
        reserved=6,
        candidates=1,
    )
    digest = sha256_bytes(canonical(proposed_ledger))
    proposed = record(
        digest,
        1,
        committed,
        reserved=6,
        candidates=1,
    )

    a.prepare_operation(
        "strict-read-pending-001",
        proposed,
        proposed_ledger,
    )

    assert a.read_committed_allow_pending("campaign-test") == committed

    with pytest.raises(PendingOperationError):
        a.read("campaign-test")

    assert a._read_head()["record"] == committed


def test_fresh_process_tolerant_read_does_not_promote_pending(tmp_path):
    a = create(tmp_path)
    committed = a.read("campaign-test")

    proposed_ledger = ledger(
        version=1,
        reserved=7,
        candidates=1,
    )
    digest = sha256_bytes(canonical(proposed_ledger))
    proposed = record(
        digest,
        1,
        committed,
        reserved=7,
        candidates=1,
    )

    a.prepare_operation(
        "fresh-tolerant-read-001",
        proposed,
        proposed_ledger,
    )

    script = """
import sys
from lawless.optimization.durable_campaign_anchor import (
    DurableCampaignAnchor,
    PendingOperationError,
)

path = sys.argv[1]
anchor = DurableCampaignAnchor(
    path, 'campaign-test', %r, %r, 10000000, 100
)

record = anchor.read_committed_allow_pending('campaign-test')
assert record['version'] == 0
assert record['cumulative_reserved_units'] == 0
assert anchor._read_head()['record'] == record

try:
    anchor.read('campaign-test')
except PendingOperationError:
    pass
else:
    raise AssertionError('strict read accepted pending operation')

assert anchor._read_head()['record'] == record
entries = anchor._read_journal()
assert len(entries) == 2
assert entries[-1]['operation_id'] == 'fresh-tolerant-read-001'
""" % (MANIFEST, SCHEDULE)

    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
    )

    # The independent process did not advance the commit point.
    assert a._read_head()["record"] == committed
    with pytest.raises(PendingOperationError):
        a.read("campaign-test")


def test_tolerant_read_does_not_allow_reconciliation_with_pending(tmp_path):
    a = create(tmp_path)
    committed = a.read("campaign-test")

    proposed_ledger = ledger(
        version=1,
        reserved=8,
        candidates=1,
    )
    digest = sha256_bytes(canonical(proposed_ledger))
    proposed = record(
        digest,
        1,
        committed,
        reserved=8,
        candidates=1,
    )

    a.prepare_operation(
        "reconcile-pending-001",
        proposed,
        proposed_ledger,
    )

    assert a.read_committed_allow_pending("campaign-test") == committed

    with pytest.raises(PendingOperationError):
        a.reconcile_committed_head()

    assert a._read_head()["record"] == committed


def test_timing_record_rejects_elapsed_mismatch():
    record = dict(
        candidate_id="candidate-1",
        phase="search",
        method="GA",
        seed=11,
        generation=0,
        started_epoch=1000.0,
        ended_epoch=8200.0,
        elapsed_seconds=0.001,
        status="returned",
        error=None,
    )

    with pytest.raises(ValueError, match="elapsed_seconds disagrees"):
        validate_timing_record(record)
