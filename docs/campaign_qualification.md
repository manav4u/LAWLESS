# LAWLESS Campaign Qualification Record

## Qualification Status

**Qualified for P6 preview only — NOT authorized for P6 execution.**

The C13–C14 campaign recovery, finalization, accounting, and assurance increments were integrated on `experiments/c9-recovery`. All reported CI and assurance gates passed. This record documents demonstrated behavior and remaining limitations; it does not grant further execution authorization.

## Landed Increments

| Increment | Commit | Result |
|---|---|---|
| C13a | `4302ebc` | Landed |
| C13b-1 | `ec07f9e` | Landed |
| C13b-2 | `8b9b8a5` | Landed |
| C14.1 | `d3fa2ae` | Landed; crash-recovery defect fixed |
| C14.2-4 | `f38f8aa` | Landed; test/fixture corrections only, no production changes |

All increments are on `experiments/c9-recovery`. Main and production remain untouched.

## Verification Results

### CI and test suite

- Full suite: **1,687 tests collected**
- Duplicate node IDs: **0**
- Failed tests: **0**
- Passed + skipped: **1,687**
- Execution: 8 parallel file groups
- One OOM-killed group was rerun individually.
- CI for `f38f8aa`: run `46734372741`, success.

### Recovery probes

| Probe | Result |
|---|---|
| Probe 2a | 10/10 passed |
| Probe 2b | 14/14 passed |

### Assurance coverage

- `tests/test_campaign_finalization_assurance.py` — 10 crash-matrix tests.
- `tests/test_campaign_accounting_invariants.py` — accounting invariants.
- `tests/test_campaign_concurrency_fs.py` — filesystem/concurrency assurance.
- `tests/optimization/test_pilot_runner_campaign_assurance.py` — pilot-runner campaign assurance.
- `tests/test_campaign_lifecycle.py` — lifecycle coverage.
- `tests/optimization/test_pilot_runner_campaign.py` — campaign pilot-runner coverage.

C14.1 exposed and fixed a real crash-recovery defect: a crash after durable-head replacement but before pending-marker cleanup. The fix landed in `d3fa2ae` with a regression test.

C14.2-4 identified no further production defects. Changes in that increment were test-fixture corrections only.

## Guarantees Demonstrated

Subject to the tested paths and injected crash points:

- Durable-anchor commitment is the authoritative finalization commit point.
- Recovery recognizes commitment after durable-head replacement, including the tested marker-cleanup crash window.
- Finalization evidence is prepared and verified before commitment under the implemented protocol.
- Campaign accounting and finalization invariants have automated coverage.
- Filesystem/concurrency assurance exercises the tested scenarios.
- The pilot-runner campaign path has assurance coverage.
- Legacy reduced-schedule `finish()` compatibility is retained; such calls do not emit production evidence.
- The implemented failure handling fails closed in the documented orphan-marker scenario.

These are test-demonstrated guarantees, not a claim of exhaustive crash, filesystem, or distributed-concurrency correctness.

## Known Limitations and Residual Risks

1. **Orphan pending marker:** A crash before journal append can leave an orphan pending marker. The system fails closed; manual repair is required. This limitation is accepted and documented for now. Scope was not expanded before the P6 preview.
2. **Concurrent sessions:** Concurrent sessions operating on one campaign can retain stale in-memory ledgers. The durable anchor is authoritative; reopen the campaign to refresh.
3. **Persistent storage:** `campaign_root` must reside on persistent storage. For Colab, use persistent Drive storage rather than ephemeral runtime storage.
4. **Crash coverage:** Assurance covers injected crash points and tested scenarios, not every possible failure timing, storage failure, or real-world crash condition.
5. **Environment:** Qualification is constrained to free Colab; no new accounts or paid infrastructure are authorized.

## Release Gates and Authorization

| Gate | Status |
|---|---|
| P0 freeze | Frozen at `d82d8e1d910285b4d95ca7a64ad71d4a2437a883` under `p0-validated` |
| C13a–C14.2-4 | Landed; reported CI and assurance gates green |
| Main / production | Untouched |
| Free Colab only | Required |
| P6 preview | Awaiting preview findings |
| P6 execution | **NOT AUTHORIZED** |

**Next authorization condition:** P6 remains gated until preview findings are reviewed and the user explicitly approves proceeding. This qualification record is not that approval.
