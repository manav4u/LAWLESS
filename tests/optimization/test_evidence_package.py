import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from lawless.optimization.evidence_package import (
    REQUIRED,
    _json_bytes,
    create_evidence_package,
    verify_evidence_package,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ep_identity(manifest):
    return sha(_json_bytes(manifest))


def write_json(path, value):
    path.write_bytes(_json_bytes(value) + b"\n")
    return path


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    c1 = {
        "schema_version": 1,
        "seeds": [11, 12],
        "methods": ["ga", "es", "cmaes"],
    }
    identity = sha(_json_bytes(c1))
    auth = {
        "schema_version": 1,
        "authorized": True,
        "experiment_manifest_sha256": identity,
        "checkout_commit": "abc123",
        "max_candidate_evaluations": 30,
    }
    auth_path = write_json(root / "authorization.json", auth)
    docs = {
        "c1_manifest": c1,
        "c1_summary": {"results": []},
        "c1_metrics": {"generations": []},
        "c2_report": {"valid": True, "manifest_identity": identity},
        "c3_provenance": {
            "schema_version": 1,
            "experiment": {"manifest_sha256": identity},
            "git": {
                "commit": "abc123",
                "branch": "controllers/test",
            },
            "verified": True,
        },
        "c4_authorization": auth,
        "c4_gate_decision": {
            "authorized": True,
            "checkout_commit": "abc123",
            "experiment_manifest_sha256": identity,
            "authorized_candidate_evaluations": 30,
        },
        "c5_receipt": {
            "schema_version": 1,
            "experiment_manifest_sha256": identity,
            "authorization_sha256": sha(auth_path.read_bytes()),
            "checkout": {
                "commit": "abc123",
                "branch": "controllers/test",
            },
            "authorized_candidate_evaluations": 30,
            "consumed_candidate_evaluations": 24,
            "terminal_status": "completed",
        },
        "c5_verification_report": {
            "valid": True,
            "terminal_status": "completed",
        },
    }
    artifacts = {}
    for key in REQUIRED:
        if key in docs:
            value = docs[key]
        else:
            value = "generation,fitness\n0,0.5\n"
        path = root / f"{key}.{'json' if isinstance(value, dict) else 'csv'}"
        artifacts[key] = (
            write_json(path, value)
            if isinstance(value, dict)
            else path
        )
        if not isinstance(value, dict):
            path.write_text(value, encoding="utf-8")

    report_path = artifacts["c5_verification_report"]
    report_doc = json.loads(Path(report_path).read_text())
    report_doc["receipt_sha256"] = sha(
        Path(artifacts["c5_receipt"]).read_bytes()
    )
    write_json(report_path, report_doc)

    return root, artifacts


def test_complete_package_passes_and_zip_matches_inventory(
    tmp_path, evidence
):
    root, artifacts = evidence
    output = create_evidence_package(
        root, artifacts, tmp_path / "package"
    )
    assert output["verification"]["valid"] is True

    manifest = json.loads(
        Path(output["package_manifest"]).read_text()
    )
    assert set(manifest["inventory"]) == set(REQUIRED)
    assert manifest["manifest_sha256"]
    assert manifest["report_sha256"]

    disk_report = Path(output["verification_report"]).read_bytes()

    with zipfile.ZipFile(output["zip_path"]) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert "package_manifest.json" in names
        assert "package_verification_report.json" in names

        for item in manifest["inventory"].values():
            assert sha(archive.read(item["path"])) == item["sha256"]

        embedded_report = archive.read(
            "package_verification_report.json"
        )
        embedded_manifest = json.loads(
            archive.read("package_manifest.json")
        )

    assert embedded_report == disk_report
    assert embedded_manifest == manifest
    assert sha(embedded_report) == manifest["report_sha256"]

    report = verify_evidence_package(
        root, output["package_manifest"], output["zip_path"]
    )
    assert report["valid"] is True


def test_tampered_package_manifest_identity_rejected(
    tmp_path, evidence
):
    root, artifacts = evidence
    output = create_evidence_package(
        root, artifacts, tmp_path / "package"
    )
    manifest_path = Path(output["package_manifest"])
    manifest = json.loads(manifest_path.read_text())
    manifest["manifest_sha256"] = "0" * 64
    write_json(manifest_path, manifest)

    report = verify_evidence_package(
        root, manifest_path, output["zip_path"]
    )

    assert report["valid"] is False
    assert "package manifest identity mismatch" in report["errors"]


def test_tampered_zip_member_detected(tmp_path, evidence):
    root, artifacts = evidence
    output = create_evidence_package(
        root, artifacts, tmp_path / "package"
    )
    zip_path = Path(output["zip_path"])
    tampered_zip = zip_path.with_name("tampered.zip")

    with zipfile.ZipFile(zip_path, "r") as source:
        members = {
            name: source.read(name)
            for name in source.namelist()
        }

    members["c2_report.json"] = b'{"valid":false}\n'

    with zipfile.ZipFile(
        tampered_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in members.items():
            archive.writestr(name, data)

    report = verify_evidence_package(
        root, output["package_manifest"], tampered_zip
    )

    assert report["valid"] is False
    assert "ZIP content hash mismatch: c2_report" in report["errors"]


def test_swapped_embedded_report_detected(tmp_path, evidence):
    root, artifacts = evidence
    output = create_evidence_package(
        root, artifacts, tmp_path / "package"
    )
    zip_path = Path(output["zip_path"])
    tampered_zip = zip_path.with_name("swapped_report.zip")

    with zipfile.ZipFile(zip_path, "r") as source:
        members = {
            name: source.read(name)
            for name in source.namelist()
        }

    members["package_verification_report.json"] = (
        _json_bytes({
            "valid": True,
            "errors": [],
            "schema_version": 1,
        })
        + b"\n"
    )

    with zipfile.ZipFile(
        tampered_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in members.items():
            archive.writestr(name, data)

    report = verify_evidence_package(
        root, output["package_manifest"], tampered_zip
    )

    assert report["valid"] is False
    assert (
        "ZIP verification report hash mismatch"
        in report["errors"]
    )


def test_missing_required_artifact_rejected(tmp_path, evidence):
    root, artifacts = evidence
    artifacts.pop("c1_metrics")
    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_duplicate_source_path_rejected(tmp_path, evidence):
    root, artifacts = evidence
    artifacts["c1_metrics"] = artifacts["c1_summary"]
    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_path_traversal_rejected():
    from lawless.optimization.evidence_package import _safe_relative

    with pytest.raises(ValueError):
        _safe_relative("../outside.json")


@pytest.mark.parametrize("stage,field,value", [
    (
        "c3_provenance",
        "experiment",
        {"manifest_sha256": "wrong"},
    ),
    ("c4_authorization", "checkout_commit", "different"),
    ("c4_authorization", "max_candidate_evaluations", 20),
    ("c5_receipt", "consumed_candidate_evaluations", 31),
    ("c5_receipt", "terminal_status", "unknown"),
    (
        "c5_receipt",
        "checkout",
        {"commit": "different", "branch": "controllers/test"},
    ),
    (
        "c5_receipt",
        "checkout",
        {"commit": "abc123", "branch": "other"},
    ),
    ("c5_receipt", "checkout", "abc123"),
])
def test_cross_stage_inconsistency_rejected(
    tmp_path, evidence, stage, field, value
):
    root, artifacts = evidence
    path = Path(artifacts[stage])
    doc = json.loads(path.read_text())
    doc[field] = value
    write_json(path, doc)

    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_missing_checkout_object_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(Path(artifacts["c5_receipt"]).read_text())
    doc.pop("checkout")
    write_json(artifacts["c5_receipt"], doc)

    with pytest.raises(ValueError) as excinfo:
        create_evidence_package(root, artifacts, tmp_path / "out")

    assert "C5 checkout missing or invalid" in str(excinfo.value)


def test_receipt_from_the_real_producer_packages(tmp_path):
    import subprocess

    from lawless.optimization import execution_receipt as receipts

    repo = tmp_path / "repo"
    repo.mkdir()
    for command in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "runner@example.com"],
        ["git", "config", "user.name", "runner"],
    ):
        subprocess.run(command, cwd=repo, check=True)
    (repo / "README.md").write_text("evidence package probe\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()

    root = repo / "S1" / "evidence"
    root.mkdir(parents=True)
    c1 = {"schema_version": 1, "seeds": [11], "methods": ["ga"]}
    identity = sha(_json_bytes(c1))
    write_json(root / "manifest.json", c1)
    write_json(root / "authorization.json", {
        "schema_version": 1,
        "authorized": True,
        "experiment_manifest_sha256": identity,
        "checkout_commit": commit,
        "max_candidate_evaluations": 30,
    })
    write_json(root / "gate_decision.json", {
        "authorized": True,
        "checkout_commit": commit,
        "experiment_manifest_sha256": identity,
        "authorized_candidate_evaluations": 30,
    })
    write_json(root / "c2.json", {
        "valid": True,
        "manifest_identity": ep_identity(c1),
    })
    write_json(root / "c3.json", {
        "schema_version": 1,
        "experiment": {"manifest_sha256": identity},
        "git": {"commit": commit, "branch": branch},
        "verified": True,
    })
    write_json(root / "summary.json", {"results": []})
    write_json(root / "metrics.json", {"generations": []})
    (root / "summary.csv").write_text("a,b\n")
    (root / "metrics.csv").write_text("a,b\n")

    receipts.create_execution_receipt(
        repo_root=repo,
        evidence_dir=root,
        authorization_path=root / "authorization.json",
        artifact_paths=[
            "manifest.json", "summary.json", "metrics.json",
            "summary.csv", "metrics.csv",
        ],
        consumed_budget=24,
        started_utc="2026-12-28T09:00:00Z",
        ended_utc="2026-12-28T10:00:00Z",
        terminal_status="failed",
        receipt_path=root / "execution_receipt.json",
    )
    write_json(root / "c5_verification_report.json", {
        "valid": True,
        "receipt_sha256": sha(
            (root / "execution_receipt.json").read_bytes()
        ),
        "terminal_status": "failed",
    })

    artifacts = {
        "c1_manifest": root / "manifest.json",
        "c1_summary": root / "summary.json",
        "c1_metrics": root / "metrics.json",
        "c1_summary_csv": root / "summary.csv",
        "c1_metrics_csv": root / "metrics.csv",
        "c2_report": root / "c2.json",
        "c3_provenance": root / "c3.json",
        "c4_authorization": root / "authorization.json",
        "c4_gate_decision": root / "gate_decision.json",
        "c5_receipt": root / "execution_receipt.json",
        "c5_verification_report": root / "c5_verification_report.json",
    }

    output = create_evidence_package(root, artifacts, tmp_path / "out")

    assert output["verification"]["valid"] is True
    assert Path(output["zip_path"]).is_file()


def test_c2_manifest_identity_mismatch_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(Path(artifacts["c2_report"]).read_text())
    doc["manifest_identity"] = "0" * 64
    write_json(artifacts["c2_report"], doc)

    with pytest.raises(ValueError) as excinfo:
        create_evidence_package(root, artifacts, tmp_path / "out")

    assert "C2 manifest identity mismatch" in str(excinfo.value)


def test_c2_manifest_identity_missing_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(Path(artifacts["c2_report"]).read_text())
    doc.pop("manifest_identity")
    write_json(artifacts["c2_report"], doc)

    with pytest.raises(ValueError) as excinfo:
        create_evidence_package(root, artifacts, tmp_path / "out")

    assert "C2 manifest identity is missing" in str(excinfo.value)


def test_c5_report_from_another_receipt_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(
        Path(artifacts["c5_verification_report"]).read_text()
    )
    doc["receipt_sha256"] = "0" * 64
    write_json(artifacts["c5_verification_report"], doc)

    with pytest.raises(ValueError) as excinfo:
        create_evidence_package(root, artifacts, tmp_path / "out")

    assert "C5 verification report receipt identity mismatch" in str(
        excinfo.value
    )


def test_c5_report_without_receipt_identity_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(
        Path(artifacts["c5_verification_report"]).read_text()
    )
    doc.pop("receipt_sha256")
    write_json(artifacts["c5_verification_report"], doc)

    with pytest.raises(ValueError) as excinfo:
        create_evidence_package(root, artifacts, tmp_path / "out")

    assert "C5 verification report receipt identity is missing" in str(
        excinfo.value
    )


def test_failed_stage_reports_rejected(tmp_path, evidence):
    root, artifacts = evidence
    write_json(artifacts["c2_report"], {"valid": False})

    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_unexpected_schema_version_rejected(tmp_path, evidence):
    root, artifacts = evidence
    doc = json.loads(Path(artifacts["c5_receipt"]).read_text())
    doc["schema_version"] = 99
    write_json(artifacts["c5_receipt"], doc)

    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_modified_inventory_file_detected(tmp_path, evidence):
    root, artifacts = evidence
    output = create_evidence_package(
        root, artifacts, tmp_path / "out"
    )
    Path(artifacts["c1_summary"]).write_text(
        '{"tampered":true}'
    )

    report = verify_evidence_package(
        root, output["package_manifest"], output["zip_path"]
    )

    assert report["valid"] is False


@pytest.mark.parametrize(
    "key",
    ["c3_provenance", "c5_verification_report"],
)
def test_failed_provenance_or_receipt_audit_rejected(
    tmp_path, evidence, key
):
    root, artifacts = evidence
    write_json(artifacts[key], {"valid": False})

    with pytest.raises(ValueError):
        create_evidence_package(root, artifacts, tmp_path / "out")


def test_creation_preserves_original_evidence(tmp_path, evidence):
    root, artifacts = evidence
    before = {
        key: Path(path).read_bytes()
        for key, path in artifacts.items()
    }

    create_evidence_package(root, artifacts, tmp_path / "out")

    assert before == {
        key: Path(path).read_bytes()
        for key, path in artifacts.items()
    }


def _audit_documents(root, manifest):
    from lawless.optimization import evidence_package as ep
    from lawless.optimization.validate_compare import _manifest_identity

    identity = _manifest_identity(manifest)
    write_json(root / "manifest.json", manifest)
    write_json(root / "c2.json", {
        "valid": True,
        "manifest_identity": identity,
    })
    write_json(root / "c3.json", {
        "schema_version": 1,
        "experiment": {"manifest_sha256": identity},
        "git": {"commit": "abc123", "branch": "main"},
        "verified": True,
    })
    write_json(root / "authorization.json", {
        "schema_version": 1,
        "authorized": True,
        "experiment_manifest_sha256": identity,
        "checkout_commit": "abc123",
        "max_candidate_evaluations": 30,
    })
    write_json(root / "gate_decision.json", {
        "authorized": True,
        "checkout_commit": "abc123",
        "experiment_manifest_sha256": identity,
        "authorized_candidate_evaluations": 30,
    })
    write_json(root / "receipt.json", {
        "schema_version": 1,
        "experiment_manifest_sha256": identity,
        "authorization_sha256": sha(
            (root / "authorization.json").read_bytes()
        ),
        "checkout": {"commit": "abc123", "branch": "main"},
        "authorized_candidate_evaluations": 30,
        "consumed_candidate_evaluations": 5,
        "terminal_status": "failed",
    })
    write_json(root / "verification.json", {
        "valid": True,
        "receipt_sha256": sha((root / "receipt.json").read_bytes()),
        "terminal_status": "failed",
    })
    write_json(root / "summary.json", {})
    write_json(root / "metrics.json", {})
    (root / "summary.csv").write_text("a,b\n")
    (root / "metrics.csv").write_text("a,b\n")

    paths = {
        "c1_manifest": "manifest.json",
        "c1_summary": "summary.json",
        "c1_metrics": "metrics.json",
        "c1_summary_csv": "summary.csv",
        "c1_metrics_csv": "metrics.csv",
        "c2_report": "c2.json",
        "c3_provenance": "c3.json",
        "c4_authorization": "authorization.json",
        "c4_gate_decision": "gate_decision.json",
        "c5_receipt": "receipt.json",
        "c5_verification_report": "verification.json",
    }
    entries = {
        key: {"path": name, "sha256": ep._file_sha(root / name)}
        for key, name in paths.items()
    }
    return ep._audit(root, entries)


def test_non_ascii_manifest_identity_agrees_with_the_producer(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()

    errors, _ = _audit_documents(
        root, {"schema_version": 1, "experiment": "caf\u00e9"}
    )

    assert errors == []


def test_ascii_manifest_identity_is_unchanged(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    manifest = {"schema_version": 1, "experiment": "cafe"}

    errors, _ = _audit_documents(root, manifest)

    assert errors == []
    assert ep_identity(manifest) == sha(_json_bytes(manifest))
