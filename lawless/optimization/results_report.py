from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import os
import tempfile
from pathlib import Path

from lawless.optimization.comparison_orchestrator import (
    SCHEMA_VERSION as COMPARISON_SCHEMA_VERSION,
    verify_comparison_evidence,
)
from lawless.optimization.gpu_validation import verify_report


REPORT_SCHEMA_VERSION = 1

OUTPUT_FILES = (
    "results.csv",
    "report.md",
    "heldout_scores.svg",
    "best_fitness.svg",
)

MANIFEST_NAME = "results_manifest.json"

COMPARISON_INPUT_FILES = (
    "results.json",
    "summary.json",
    "metrics.json",
    "evidence_manifest.json",
)

CSV_FIELDS = (
    "method",
    "status",
    "generations_completed",
    "best_fitness",
    "heldout_score",
    "best_vector",
    "error",
)


def _canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _safe_number(value):
    if value is None:
        return None

    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric result")

    if not isinstance(value, (int, float)):
        raise ValueError("Result contains a nonnumeric metric")

    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Result contains a non-finite metric")

    return value


def _load_json(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _validate_comparison(root):
    root = Path(root).resolve()

    verification = verify_comparison_evidence(root)

    if not isinstance(verification, dict):
        raise ValueError("Comparison evidence verifier returned invalid data")

    if verification.get("valid") is not True:
        raise ValueError(
            "Comparison evidence is unverified: "
            + "; ".join(
                str(item)
                for item in verification.get("failures", [])
            )
        )

    results_path = root / "results.json"
    summary_path = root / "summary.json"
    metrics_path = root / "metrics.json"
    manifest_path = root / "evidence_manifest.json"

    results = _load_json(results_path)
    summaries = _load_json(summary_path)
    metrics = _load_json(metrics_path)
    evidence_manifest = _load_json(manifest_path)

    if not isinstance(results, dict):
        raise ValueError("Invalid comparison results")

    if results.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        raise ValueError("Unsupported comparison results schema")

    schedule = results.get("schedule")
    schedule_manifest = results.get("schedule_manifest")

    if not isinstance(schedule, dict):
        raise ValueError("Comparison schedule is missing")

    if not isinstance(schedule_manifest, dict):
        raise ValueError("Comparison schedule manifest is missing")

    if schedule_manifest.get("schedule") != schedule:
        raise ValueError("Comparison schedule manifest mismatch")

    if not isinstance(summaries, list):
        raise ValueError("Invalid comparison summary")

    if summaries != results.get("summaries"):
        raise ValueError("Summary and results disagree")

    if not isinstance(metrics, list):
        raise ValueError("Invalid comparison metrics")

    if not isinstance(results.get("receipts"), list):
        raise ValueError("Invalid comparison receipts")

    if metrics != [
        {
            "method": item["method"],
            "phase": item["phase"],
            "generation": item["generation"],
            "candidate_index": item["candidate_index"],
            "seed": item["seed"],
            "success": item["success"],
            "steps": item["steps"],
        }
        for item in results["receipts"]
    ]:
        raise ValueError("Metrics and receipts disagree")

    expected_methods = schedule.get("methods")

    if (
        not isinstance(expected_methods, list)
        or len(expected_methods) != len(set(expected_methods))
        or [item.get("method") for item in summaries]
        != expected_methods
    ):
        raise ValueError("Comparison method inventory mismatch")

    for item in summaries:
        if not isinstance(item, dict):
            raise ValueError("Invalid method summary")

        if item.get("status") not in ("completed", "failed", "running", "pending"):
            raise ValueError("Invalid method status")

        generations = item.get("generations_completed")

        if (
            isinstance(generations, bool)
            or not isinstance(generations, int)
            or generations < 0
        ):
            raise ValueError("Invalid completed generation count")

        _safe_number(item.get("best_fitness"))
        _safe_number(item.get("heldout_score"))

        vector = item.get("best_vector")

        if vector is not None:
            if not isinstance(vector, list):
                raise ValueError("Invalid best vector")

            for value in vector:
                _safe_number(value)

        if item.get("error") is not None and not isinstance(
            item["error"], str
        ):
            raise ValueError("Invalid method error")

    input_files = {}

    for filename in COMPARISON_INPUT_FILES:
        input_files[filename] = _sha256(
            (root / filename).read_bytes()
        )

    if not isinstance(evidence_manifest, dict):
        raise ValueError("Invalid evidence manifest")

    return {
        "root": root,
        "results": results,
        "summaries": summaries,
        "metrics": metrics,
        "schedule": schedule,
        "schedule_manifest": schedule_manifest,
        "input_files": input_files,
        "evidence_manifest": evidence_manifest,
    }


def _validate_gpu_report(gpu_report):
    if gpu_report is None:
        return None

    if isinstance(gpu_report, (str, Path)):
        path = Path(gpu_report).resolve()

        if path.is_symlink() or not path.is_file():
            raise ValueError("GPU report path is missing or unsafe")

        raw = path.read_bytes()

        try:
            report = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid GPU report JSON") from exc

        source_hash = _sha256(raw)

    elif isinstance(gpu_report, dict):
        report = dict(gpu_report)
        source_hash = _sha256(_canonical(report))

    else:
        raise TypeError("gpu_report must be a path, dictionary, or None")

    try:
        valid = verify_report(report)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("GPU report verification failed") from exc

    if valid is not True:
        raise ValueError("GPU report failed integrity verification")

    if not isinstance(report.get("methods"), dict):
        raise ValueError("GPU report has invalid methods")

    if not isinstance(report.get("equivalence"), dict):
        raise ValueError("GPU report has invalid equivalence data")

    return {
        "report": report,
        "sha256": source_hash,
        "report_sha256": report["report_sha256"],
    }


def _csv_output(summaries):
    stream = io.StringIO(newline="")

    writer = csv.DictWriter(
        stream,
        fieldnames=CSV_FIELDS,
        lineterminator="\n",
    )

    writer.writeheader()

    for item in summaries:
        vector = item.get("best_vector")

        writer.writerow({
            "method": item["method"],
            "status": item["status"],
            "generations_completed": item["generations_completed"],
            "best_fitness": (
                ""
                if item.get("best_fitness") is None
                else repr(float(item["best_fitness"]))
            ),
            "heldout_score": (
                ""
                if item.get("heldout_score") is None
                else repr(float(item["heldout_score"]))
            ),
            "best_vector": (
                ""
                if vector is None
                else json.dumps(
                    vector,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            ),
            "error": item.get("error") or "",
        })

    return stream.getvalue().encode("utf-8")


def _svg_chart(title, summaries, field):
    width = 900
    height = 420
    left = 90
    right = 35
    top = 75
    bottom = 95

    values = [
        _safe_number(item.get(field))
        for item in summaries
    ]

    available = [
        value for value in values if value is not None
    ]

    if available:
        low = min(0.0, min(available))
        high = max(1.0, max(available))

        if high == low:
            high = low + 1.0
    else:
        low = 0.0
        high = 1.0

    plot_width = width - left - right
    plot_height = height - top - bottom

    def y_position(value):
        return (
            top
            + (high - value) / (high - low) * plot_height
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="35" text-anchor="middle" '
        f'font-family="sans-serif" font-size="20">'
        f'{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" '
        f'x2="{left}" y2="{height - bottom}" '
        f'stroke="#333"/>',
        f'<line x1="{left}" y1="{height - bottom}" '
        f'x2="{width - right}" y2="{height - bottom}" '
        f'stroke="#333"/>',
        f'<text x="22" y="{height / 2}" '
        f'transform="rotate(-90 22 {height / 2})" '
        f'text-anchor="middle" font-family="sans-serif" '
        f'font-size="13">{html.escape(field)}</text>',
    ]

    count = max(1, len(summaries))
    slot = plot_width / count
    bar_width = min(65.0, slot * 0.55)
    zero_y = y_position(0.0)

    for index, item in enumerate(summaries):
        center = left + slot * (index + 0.5)
        value = values[index]

        if value is not None:
            current_y = y_position(value)
            bar_y = min(current_y, zero_y)
            bar_height = max(1.0, abs(zero_y - current_y))

            parts.append(
                f'<rect x="{center - bar_width / 2:.3f}" '
                f'y="{bar_y:.3f}" width="{bar_width:.3f}" '
                f'height="{bar_height:.3f}" '
                f'fill="#3978a8"/>'
            )

            label = format(value, ".6g")
        else:
            label = "N/A"

        parts.append(
            f'<text x="{center:.3f}" '
            f'y="{height - bottom + 23}" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-size="12">{html.escape(item["method"])}</text>'
        )

        parts.append(
            f'<text x="{center:.3f}" '
            f'y="{max(top - 8, y_position(value) - 8) if value is not None else top + 18:.3f}" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-size="11">{html.escape(label)}</text>'
        )

    parts.append("</svg>")
    return ("\n".join(parts) + "\n").encode("utf-8")


def _markdown_escape(value):
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def _format_metric(value):
    if value is None:
        return "N/A"

    return format(float(value), ".8g")


def _build_markdown(comparison, gpu, source_commits):
    results = comparison["results"]
    schedule = comparison["schedule"]
    schedule_manifest = comparison["schedule_manifest"]
    summaries = comparison["summaries"]

    lines = [
        "# Comparison Results Report",
        "",
        "## Executive summary",
        "",
        (
            f"The experiment evaluated {len(summaries)} optimizer "
            f"methods over {schedule['generations']} generations, "
            f"with a population of {schedule['population']}."
        ),
        "",
        "| Method | Status | Generations | Best fitness | Held-out score |",
        "|---|---|---:|---:|---:|",
    ]

    for item in summaries:
        lines.append(
            "| "
            + " | ".join([
                _markdown_escape(item["method"]),
                _markdown_escape(item["status"]),
                str(item["generations_completed"]),
                _format_metric(item.get("best_fitness")),
                _format_metric(item.get("heldout_score")),
            ])
            + " |"
        )

    lines.extend([
        "",
        "## Experiment configuration",
        "",
        f"- Methods: {', '.join(schedule['methods'])}",
        f"- Search seeds: `{json.dumps(schedule['search_seeds'])}`",
        f"- Held-out seeds: `{json.dumps(schedule['heldout_seeds'])}`",
        f"- Generations: {schedule['generations']}",
        f"- Population: {schedule['population']}",
        f"- Sigma: {schedule['sigma']}",
        f"- Random seed: {schedule['seed']}",
        f"- Candidate budget per method: {schedule_manifest['candidate_budget']}",
        f"- Total candidate evaluations: {schedule_manifest['total_candidate_evaluations']}",
        f"- Episode budget: {schedule_manifest['episode_budget']}",
        "",
        "## Input provenance",
        "",
        f"- Comparison schema: `{results['schema_version']}`",
        f"- Schedule SHA-256: `{_sha256(_canonical(schedule_manifest))}`",
        f"- Evidence manifest SHA-256: "
        f"`{comparison['input_files']['evidence_manifest.json']}`",
        "",
        "| Evidence file | SHA-256 |",
        "|---|---|",
    ])

    for filename, digest in sorted(comparison["input_files"].items()):
        lines.append(f"| `{filename}` | `{digest}` |")

    lines.extend([
        "",
        "### Producer commit references",
        "",
    ])

    if source_commits:
        for name, commit in sorted(source_commits.items()):
            lines.append(f"- {name}: `{commit}`")
    else:
        lines.append(
            "- No producer commit IDs were embedded in the input "
            "evidence. Exact content hashes above identify the "
            "verified inputs; commit attribution was not supplied."
        )

    lines.extend([
        "",
        "## GPU validation",
        "",
    ])

    if gpu is None:
        lines.append(
            "No GPU validation report was supplied. No CPU/CUDA "
            "equivalence or GPU performance conclusion is made."
        )
    else:
        report = gpu["report"]
        lines.extend([
            f"- Overall status: `{report.get('status', 'unknown')}`",
            f"- Equivalence: `{report['equivalence'].get('status', 'unknown')}`",
            f"- CUDA available: `{report.get('environment', {}).get('cuda_available', 'unknown')}`",
            f"- GPU report SHA-256: `{gpu['sha256']}`",
            f"- GPU report internal SHA-256: `{gpu['report_sha256']}`",
            "",
            "| Method | CPU status | CPU time (s) | CUDA status | CUDA time (s) |",
            "|---|---|---:|---|---:|",
        ])

        for method, devices in sorted(report["methods"].items()):
            cpu = devices.get("cpu", {})
            cuda = devices.get("cuda", {})

            lines.append(
                "| "
                + " | ".join([
                    _markdown_escape(method),
                    _markdown_escape(cpu.get("status", "missing")),
                    _format_metric(cpu.get("wall_time_seconds")),
                    _markdown_escape(cuda.get("status", "missing")),
                    _format_metric(cuda.get("wall_time_seconds")),
                ])
                + " |"
            )

    lines.extend([
        "",
        "## Limitations and interpretation",
        "",
        "- Held-out scores are empirical results for the supplied seeds, not guarantees of generalization.",
        "- Best fitness and held-out score are different measurements and should not be treated as interchangeable.",
        "- Failed or incomplete methods remain in the report; missing metrics are shown as N/A.",
        "- Runtime measurements depend on hardware, software versions, system load, and execution environment.",
        "- GPU validation is a separate bounded validation experiment, not proof that every comparison result is GPU-equivalent.",
        "- CUDA being skipped means GPU equivalence was not established.",
        "- These reports do not establish statistical significance or superiority outside the measured configuration.",
        "- Input hashes establish integrity, not authorship or trusted execution.",
        "",
        "## Method errors",
        "",
    ])

    errors = [
        item for item in summaries if item.get("error")
    ]

    if errors:
        for item in errors:
            lines.append(
                f"- **{_markdown_escape(item['method'])}:** "
                f"{_markdown_escape(item['error'])}"
            )
    else:
        lines.append("No method errors were recorded.")

    lines.extend([
        "",
        "## Generated artifacts",
        "",
        "- `results.csv`: one row per optimizer method.",
        "- `heldout_scores.svg`: held-out score comparison.",
        "- `best_fitness.svg`: best fitness comparison.",
        f"- `{MANIFEST_NAME}`: SHA-256 inventory of generated outputs.",
        "",
    ])

    return ("\n".join(lines)).encode("utf-8")


def build_results_report(
    evidence_dir,
    output_dir,
    *,
    gpu_report=None,
    source_commits=None,
):
    """Build deterministic results artifacts from verified evidence."""

    comparison = _validate_comparison(evidence_dir)
    gpu = _validate_gpu_report(gpu_report)

    if source_commits is None:
        source_commits = {}

    if not isinstance(source_commits, dict):
        raise TypeError("source_commits must be a dictionary")

    normalized_commits = {}

    for name, commit in source_commits.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(commit, str)
            or not commit.strip()
            or "\n" in name
            or "\n" in commit
        ):
            raise ValueError("Invalid producer commit reference")

        normalized_commits[name] = commit

    summaries = comparison["summaries"]

    outputs = {
        "results.csv": _csv_output(summaries),
        "report.md": _build_markdown(
            comparison,
            gpu,
            normalized_commits,
        ),
        "heldout_scores.svg": _svg_chart(
            "Held-out score by method",
            summaries,
            "heldout_score",
        ),
        "best_fitness.svg": _svg_chart(
            "Best fitness by method",
            summaries,
            "best_fitness",
        ),
    }

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    for filename in OUTPUT_FILES:
        _atomic_write(output / filename, outputs[filename])

    input_reference = {
        "comparison_files": comparison["input_files"],
        "schedule_sha256": _sha256(
            _canonical(comparison["schedule_manifest"])
        ),
        "gpu_report_sha256": (
            gpu["sha256"] if gpu is not None else None
        ),
        "gpu_internal_sha256": (
            gpu["report_sha256"] if gpu is not None else None
        ),
        "source_commits": normalized_commits,
    }

    manifest = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "input_reference": input_reference,
        "files": [
            {
                "path": filename,
                "sha256": _sha256(outputs[filename]),
            }
            for filename in OUTPUT_FILES
        ],
    }

    _atomic_write(
        output / MANIFEST_NAME,
        _json_bytes(manifest),
    )

    verification = verify_results_report(output, evidence_dir)

    if verification["valid"] is not True:
        raise RuntimeError(
            "Generated results report failed verification: "
            + "; ".join(verification["failures"])
        )

    return {
        "output_dir": output,
        "files": list(OUTPUT_FILES),
        "manifest": output / MANIFEST_NAME,
        "verification": verification,
    }


def _is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _reference_shape_failures(reference):
    """Refuse a missing or malformed input_reference block."""
    if reference is None:
        return ["missing input_reference"]

    if not isinstance(reference, dict) or set(reference) != {
        "comparison_files",
        "schedule_sha256",
        "gpu_report_sha256",
        "gpu_internal_sha256",
        "source_commits",
    }:
        return ["invalid input_reference"]

    files = reference["comparison_files"]

    if (
        not isinstance(files, dict)
        or set(files) != set(COMPARISON_INPUT_FILES)
        or any(not _is_digest(digest) for digest in files.values())
    ):
        return ["invalid input_reference"]

    if not _is_digest(reference["schedule_sha256"]):
        return ["invalid input_reference"]

    for key in ("gpu_report_sha256", "gpu_internal_sha256"):
        if reference[key] is not None and not _is_digest(reference[key]):
            return ["invalid input_reference"]

    commits = reference["source_commits"]

    if not isinstance(commits, dict):
        return ["invalid input_reference"]

    for name, commit in commits.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(commit, str)
            or not commit.strip()
        ):
            return ["invalid input_reference"]

    return []


def _reference_binding_failures(reference, evidence_dir):
    """Recompute the subject the report names from the evidence itself."""
    failures = []
    root = Path(evidence_dir).resolve()

    for filename in COMPARISON_INPUT_FILES:
        try:
            actual = _sha256((root / filename).read_bytes())
        except OSError:
            failures.append(f"input file unreadable: {filename}")
            continue
        if actual != reference["comparison_files"][filename]:
            failures.append(f"input file hash mismatch: {filename}")

    try:
        results = _load_json(root / "results.json")
        schedule_manifest = results["schedule_manifest"]
        actual_schedule = _sha256(_canonical(schedule_manifest))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        failures.append("input schedule unreadable")
    else:
        if actual_schedule != reference["schedule_sha256"]:
            failures.append("input schedule hash mismatch")

    return failures


def verify_results_report(output_dir, evidence_dir=None):
    """Verify the output inventory, every output SHA-256, and the binding to the
    evidence the report declares in input_reference."""

    root = Path(output_dir).resolve()
    reference_verified = None

    try:
        manifest_path = root / MANIFEST_NAME

        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("Results manifest missing or unsafe")

        manifest = _load_json(manifest_path)

        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != REPORT_SCHEMA_VERSION
            or not isinstance(manifest.get("files"), list)
        ):
            raise ValueError("Invalid results manifest")

        seen = set()

        for item in manifest["files"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid results manifest entry")

            relative = item.get("path")
            digest = item.get("sha256")

            if (
                not isinstance(relative, str)
                or not relative
                or relative in seen
                or Path(relative).is_absolute()
                or "\\" in relative
                or ".." in Path(relative).parts
                or relative not in OUTPUT_FILES
            ):
                raise ValueError("Unsafe or unexpected output path")

            seen.add(relative)

            path = root / relative

            if path.is_symlink() or not path.is_file():
                raise ValueError("Output file missing or unsafe")

            if (
                not _is_digest(digest)
                or _sha256(path.read_bytes()) != digest
            ):
                raise ValueError(f"Output hash mismatch: {relative}")

        actual = {
            path.name
            for path in root.iterdir()
        }

        if actual != set(OUTPUT_FILES) | {MANIFEST_NAME}:
            raise ValueError("Output inventory mismatch")

        if any(
            path.is_symlink() or not path.is_file()
            for path in root.iterdir()
        ):
            raise ValueError("Output file missing or unsafe")

        if seen != set(OUTPUT_FILES):
            raise ValueError("Output inventory mismatch")

        reference = manifest.get("input_reference")
        reference_failures = _reference_shape_failures(reference)

        if reference_failures:
            return {
                "valid": False,
                "files_verified": len(seen),
                "input_reference_verified": None,
                "failures": reference_failures,
            }

        if evidence_dir is not None:
            reference_failures = _reference_binding_failures(
                reference, evidence_dir
            )
            if reference_failures:
                return {
                    "valid": False,
                    "files_verified": len(seen),
                    "input_reference_verified": False,
                    "failures": reference_failures,
                }
            reference_verified = True

        return {
            "valid": True,
            "files_verified": len(seen),
            "input_reference_verified": reference_verified,
            "failures": [],
        }

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        return {
            "valid": False,
            "files_verified": 0,
            "input_reference_verified": None,
            "failures": [str(exc)],
        }
