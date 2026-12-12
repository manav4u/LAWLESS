# LAWLESS Drive-Free Snapshot, Restore, and Resume Preflight

## Purpose

This runbook describes the offline workflow for preserving a LAWLESS
run root, verifying its snapshot, restoring it into a staging directory,
and checking the restored root before any separately authorized resume.

The workflow uses:

- Python standard library
- Existing LAWLESS dependencies
- `scripts.run_snapshot`
- `lawless.optimization.resume_preflight`

It does not require Google Drive, Colab, a GPU, network access, or
execution of the experiment runner.

## Important safety boundaries

1. A snapshot is a copy of an existing run root. It cannot recover
   files that were never durably written.
2. Snapshot verification does not authorize an experiment resume.
3. Restore must target a new or empty staging directory.
4. Never restore directly over an existing durable run.
5. Do not modify the original run root while creating a snapshot.
6. A successful preflight is a read-only validation report, not
   authorization to resume.
7. Continue through the existing owner-controlled authorization and
   orchestrator workflow only after the owner approves.

The interrupted S1 Colab session described in the project handoff
has no known snapshot. This workflow cannot reconstruct its lost
kernel state. The durable `runs/c19` copy remains a separate
preservation boundary.

---

## 1. Snapshot CLI

Run commands from the repository root.

### Create

```bash
python -m scripts.run_snapshot create RUN_ROOT OUT_DIR \
    --app-commit COMMIT \
    --runner-sha256 SHA256
```

Arguments:

- `RUN_ROOT`: existing run directory to snapshot.
- `OUT_DIR`: directory receiving the archive and manifest. It must be outside
  `RUN_ROOT`, so that a later snapshot of the same run does not inventory the
  earlier archive and manifest as run data.
- `--app-commit`: exact application Git commit represented by the run.
- `--runner-sha256`: lowercase SHA-256 digest of the runner source
  represented by the run.

The checkpoint must exist at:

```text
S1/evidence/checkpoint.json
```

This is the default checkpoint path used by snapshot creation.

The checkpoint is validated using the project's `read_checkpoint`
implementation before publication.

The output directory receives a numbered archive and its sidecar:

```text
snapshot-000001.tar.gz
snapshot-000001.manifest.json
```

The number increases according to existing snapshot archive names.

The manifest records:

- Snapshot format version
- Snapshot identifier
- Archive filename, size, and SHA-256
- Application commit
- Runner SHA-256
- Checkpoint path and SHA-256
- Per-file relative paths, sizes, SHA-256 digests, and modes

Successful output is JSON with status `created`.

### Verify

```bash
python -m scripts.run_snapshot verify ARCHIVE MANIFEST
```

Verification checks:

- Manifest readability and format version
- Manifest structure and file inventory
- Archive filename agreement
- Archive size and SHA-256
- Archive member paths and uniqueness
- Absence of unexpected archive members
- Absence of non-regular archive members and links
- Every member's size and SHA-256
- Presence and validity of the checkpoint

Verification does not extract files into the run directory.

Successful output is JSON with status `verified`.

### Restore

```bash
python -m scripts.run_snapshot restore ARCHIVE MANIFEST STAGING_DIR
```

The staging directory must either:

- Not exist, or
- Already exist and be empty.

A non-empty staging directory is rejected.

Restore verifies the snapshot before writing files. It then reconstructs
the archived files, checks their sizes and hashes, restores their modes,
and validates the checkpoint again.

On failure, restore attempts to remove files it created. If it created
the staging directory, it also attempts to remove that directory.
Cleanup is best-effort; inspect the staging directory after a failure.

Successful output is JSON with status `restored`.

---

Both CLIs also accept -h and --help to display their argparse usage and available options.

## 2. Exit codes and failure modes

### `scripts.run_snapshot`

| Exit code | Meaning |
|---|---|
| `0` | Requested create, verify, or restore operation succeeded |
| `1` | Caught `OSError`, `ValueError`, or `RuntimeError` |
| `2` | Argparse usage error or unreachable unsupported-command fallback |

For caught operational errors, the CLI prints:

```text
run-snapshot: ERROR
```

to standard error, with `ERROR` replaced by the exception message.

Argparse handles missing arguments, invalid command syntax, and
`--help` itself.

Important failure conditions include:

| Operation | Failure condition |
|---|---|
| Create | Missing or invalid run root |
| Create | Symlink or non-regular file in run root |
| Create | Empty run root |
| Create | Missing or invalid checkpoint |
| Create | Invalid application commit or runner digest |
| Create | Snapshot publication collision or filesystem failure |
| Verify | Missing, malformed, or unsupported manifest |
| Verify | Archive/manifest filename mismatch |
| Verify | Archive size or digest mismatch |
| Verify | Unsafe, duplicate, missing, or unexpected member |
| Verify | Symlink, hard link, or other non-regular member |
| Verify | Member size or digest mismatch |
| Verify | Invalid checkpoint |
| Restore | Staging directory is a symlink |
| Restore | Staging target is not a directory |
| Restore | Staging directory is non-empty |
| Restore | Any verification or extraction failure |

The CLI catches only `OSError`, `ValueError`, and `RuntimeError`.
Do not assume every possible programming or unexpected exception
will be converted into exit code 1.

### `lawless.optimization.resume_preflight`

Invocation:

```bash
python -m lawless.optimization.resume_preflight RUN_ROOT \
    --expected-app-commit COMMIT \
    --expected-checkpoint-sha256 SHA256
```

Exit codes:

| Exit code | Meaning |
|---|---|
| `0` | Every requested preflight check passed |
| `1` | At least one preflight check failed |
| `2` | Argparse usage error |

A successful process invocation prints a JSON report containing:

```json
{
  "ok": true,
  "run_root": "...",
  "checks": [],
  "failed_checks": []
}
```

The actual report contains individual check records.

A failed preflight still prints its JSON report and returns exit code 1.

The preflight checks:

- Run-root availability and symlink components
- Checkout marker validity and expected commit
- Checkpoint existence and regular-file status
- Checkpoint SHA-256
- Checkpoint validity through `read_checkpoint`
- Any additional required files
- Any paths explicitly required to be absent

Default paths:

```text
.checkout_commit
S1/evidence/checkpoint.json
```

Optional arguments:

- `--expect-file PATH`: require a relative file to exist.
- `--expect-absent PATH`: require a relative path not to exist.
- `--checkpoint-path PATH`: override the checkpoint path.
- `--marker-path PATH`: override the checkout marker path.

The two repeatable path arguments can each be supplied multiple times.

Preflight is read-only. It does not repair a marker, rewrite a
checkpoint, delete unexpected files, or authorize a resume.

---

## 3. End-to-end example

The following example uses shell variables to avoid accidentally
mixing archive, manifest, and staging paths.

Set the paths for the run being preserved:

```bash
RUN_ROOT="/path/to/existing/run-root"
SNAPSHOT_DIR="/path/to/snapshots"
STAGING_DIR="/path/to/restored-staging"
RUNNER_FILE="/path/to/the/runner/source.py"
```

Calculate the runner digest using Python:

```bash
RUNNER_SHA256="$(python -c \
'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
"$RUNNER_FILE")"
```

Select the exact application commit represented by the run:

```bash
APP_COMMIT="YOUR_EXACT_COMMIT"
```

Do not substitute the current HEAD automatically unless it is
known to be the commit represented by the run.

Create the snapshot:

```bash
python -m scripts.run_snapshot create "$RUN_ROOT" "$SNAPSHOT_DIR" \
    --app-commit "$APP_COMMIT" \
    --runner-sha256 "$RUNNER_SHA256"
```

Set the actual archive and manifest paths printed by the command:

```bash
ARCHIVE="$SNAPSHOT_DIR/snapshot-000001.tar.gz"
MANIFEST="$SNAPSHOT_DIR/snapshot-000001.manifest.json"
```

Use the actual generated sequence number, not necessarily `000001`.

Verify:

```bash
python -m scripts.run_snapshot verify "$ARCHIVE" "$MANIFEST"
```

Only continue if verification exits with code 0.

Restore into a separate staging directory:

```bash
python -m scripts.run_snapshot restore \
    "$ARCHIVE" "$MANIFEST" "$STAGING_DIR"
```

Only continue if restore exits with code 0.

Read the expected commit and checkpoint digest from the verified
manifest:

```bash
APP_COMMIT="$(python -c \
'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["app_commit"])' \
"$MANIFEST")"

CHECKPOINT_SHA256="$(python -c \
'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["checkpoint_sha256"])' \
"$MANIFEST")"
```

Run read-only preflight:

```bash
python -m lawless.optimization.resume_preflight "$STAGING_DIR" \
    --expected-app-commit "$APP_COMMIT" \
    --expected-checkpoint-sha256 "$CHECKPOINT_SHA256"
```

The command must exit with code 0 before the restored root is
considered to have passed preflight.

Additional required and absent files can be checked explicitly:

```bash
python -m lawless.optimization.resume_preflight "$STAGING_DIR" \
    --expected-app-commit "$APP_COMMIT" \
    --expected-checkpoint-sha256 "$CHECKPOINT_SHA256" \
    --expect-file "S1/evidence/checkpoint.json" \
    --expect-absent "PATH/THAT/MUST/NOT/EXIST"
```

Remove the example absent-path argument if no such constraint applies.

### After preflight

A clean report establishes only that the configured checks passed.

It does not establish:

- That the original Colab process is recoverable
- That every orchestrator persistence artifact is present
- That a resume authorization is valid
- That the restored run is safe to launch
- That the orchestrator will accept the restored state

The owner must separately inspect the required persistence artifacts,
confirm the intended application and runner versions, and approve
the existing authorization and resume procedure.

Do not start an experiment merely because preflight returned zero.

---

## 4. Operational recommendations

- Keep the archive and manifest together.
- Preserve the original run root until the restored copy has been
  independently verified.
- Do not manually edit a manifest to make verification pass.
- Do not reuse a non-empty staging directory.
- Keep the application commit and runner digest associated with the
  run rather than substituting current source versions.
- Preserve verification output alongside operational evidence if
  required by the owner.
- Treat any partial restore failure as requiring inspection before
  retrying.
- Never interpret a successful snapshot as proof that an interrupted
  kernel's volatile state was preserved.

## 5. Offline validation

Run the CLI documentation synchronization test:

```bash
pytest -q tests/test_run_snapshot_cli_docs.py
```

The test compares documented option strings against the actual
snapshot argparse definitions and the resume-preflight argparse
help output.

No snapshot creation, restoration, experiment execution, GPU use,
network access, or Colab session is required.
