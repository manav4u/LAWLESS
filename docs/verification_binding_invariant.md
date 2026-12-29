# Verification report binding invariant

Every consumer that accepts a verification report must bind that report to the identity
of the subject it verifies. A report that does not name its subject is refused exactly
like a report that names a different one: both fail, with the reason named.

## Why this exists

A report says `valid: true` about *something*. Read on its own, that flag is satisfied by
a genuine report about a different manifest, experiment, receipt or package. Four holes
of this shape were found and closed on 29 Dec 2026:

- `3f1a1e0` the C4 gate accepted any valid C2 report, not the one for the manifest it was authorizing.
- `0d76001` the evidence package accepted any valid C2 report for the package it was auditing.
- `74695ec` the execution receipt accepted any valid C2 report, not the one about the manifest in the receipt.
- `829bb0f` producers hashed manifests with `ensure_ascii=False` while the package hashed with `ensure_ascii=True`, so the binding held only for ASCII manifests.

## The pattern to copy

Identity comes from one place: `lawless/optimization/canonical.py` (`canonical_bytes`,
`canonical_sha256` - sorted keys, compact separators, `ensure_ascii=False`,
`allow_nan=False`, UTF-8). Never hash a manifest with a local `json.dumps`; two spellings
of the same content make a genuine report look forged.

A producer writes `manifest_identity` into the report beside `valid: true`. A consumer:

1. reads the report and requires `valid is True`;
2. requires the identity field to be present - missing is a refusal with its own message, never a pass;
3. requires it to equal the identity the consumer computed from the subject it holds.

## Existing bindings

| Consumer | Report | Bound to | Refusal |
| --- | --- | --- | --- |
| `experiment_gate._report_ok` | C2 comparison report | C1 manifest in the evidence directory | `c2_validation_failed`: "missing manifest_identity" / "manifest_identity mismatch" |
| `evidence_package._audit` | C2 report, C3 provenance, C4 authorization, C4 gate decision, C5 receipt | C1 manifest in the package | `C2/C3/C4/C5 manifest identity mismatch` (and "C2 manifest identity is missing") |
| `execution_receipt.verify_execution_receipt` | C2 comparison report, C3 provenance | manifest hash carried by the receipt | `c2_manifest_identity_mismatch`, `manifest_identity_mismatch` |
| `acceptance.verify_acceptance_decision` | acceptance verification anchor | decision record hash | "Decision record integrity mismatch" |

A consumer that checks a report for `valid` alone reintroduces the defect. Bind it the
same way, and treat a missing binding exactly like a wrong one.
