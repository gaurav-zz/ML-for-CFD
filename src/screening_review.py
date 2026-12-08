"""Review frozen development estimates and external evidence without running a model."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath


# This CSV is pinned by screening-shortlist-demo-v1's pre-reference freeze receipt.
CACHE_SHA256 = "dab16d7a4bdd265b3caa9d443bf04a41e751533b07ff958259db53d1573882ab"
CAL_CASES = ("cal2263m_clean", "cal1215j_clean", "cal4014l_clean")
EXTERNAL_GATES = (
    "Establish model-input conditions and coefficient-frame compatibility; do not infer Mach or Ncrit.",
    "Clear strict full-source geometry identity before claiming unseen status.",
)
OTHER_CASES = {
    "e387_e_clean": ("parked", "Reopen only with new evidence binding the NASA source case to the measured E387 (E)."),
    "dawn_one_hale_03mod": ("backup", "Obtain the exact analyzed Kulfan geometry and converged machine-readable XFOIL rows."),
    "selig_s9104": ("excluded", "Historical only; do not substitute NeuralFoil estimates for the author polar."),
}


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _schema_one(payload):
    return isinstance(payload, dict) and type(payload.get("schema_version")) is int and payload["schema_version"] == 1


def _cached_rows(contents):
    if hashlib.sha256(contents).hexdigest() != CACHE_SHA256:
        raise ValueError("Expected the exact frozen screening-shortlist-demo-v1 candidates.csv bytes")
    rows = {}
    for row in csv.DictReader(io.StringIO(contents.decode("utf-8"), newline="")):
        key = (row["cell_id"], row["geometry_id"])
        if key in rows or row["partition"] != "audit":
            raise ValueError("Ambiguous frozen development row or non-audit partition")
        rows[key] = row
    return rows


def _artifact_pointers(evidence):
    allowed = ("coordinate_table", "lift_moment_run")
    if not isinstance(evidence, dict):
        return None
    pointers = {}
    for name in allowed:
        if name not in evidence:
            continue
        item = evidence[name]
        if not isinstance(item, dict) or not _nonempty(item.get("path")):
            return None
        path, digest, n_rows = PurePosixPath(item["path"]), item.get("sha256"), item.get("n_rows")
        if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in item["path"] or not (
            isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
            and type(n_rows) is int and n_rows > 0
        ):
            return None
        pointers[name] = {"path": item["path"], "sha256": digest, "n_rows": n_rows}
    return pointers


def review_batch(payload, *, cached_csv=None, cal_receipt=None):
    """Keep cache evidence, external preparation and failures in distinct result rows."""
    if not _schema_one(payload) or set(payload) != {"schema_version", "requests"} or not (
        isinstance(payload["requests"], list) and payload["requests"]
    ):
        raise ValueError("Expected schema_version=1 and a nonempty requests list")
    cache, cache_error = {}, None
    if cached_csv is not None:
        try:
            cache = _cached_rows(cached_csv)
        except ValueError as error:
            cache_error = str(error)

    cal_items, cal_hash, cal_error = [], None, None
    if cal_receipt is not None:
        cal_hash = hashlib.sha256(cal_receipt).hexdigest()
        try:
            receipt = json.loads(cal_receipt)
            if not _schema_one(receipt) or not isinstance(receipt.get("cases"), list):
                raise ValueError("Invalid CAL receipt schema")
            cal_items = receipt["cases"]
        except (ValueError, UnicodeError):
            cal_error = "Provide a valid schema_version=1 CAL reference batch receipt."

    requests = payload["requests"]
    ids = Counter(request["request_id"] for request in requests if isinstance(request, dict) and _nonempty(request.get("request_id")))
    results = []
    for position, request in enumerate(requests):
        request_id = request.get("request_id") if isinstance(request, dict) else None
        row = {"position": position, "request_id": request_id if _nonempty(request_id) else None,
               "status": "invalid_request", "cached_estimate": None, "reference_confirmation_required": True,
               "novelty_qualified": False, "automatic_simulation_approved": False}
        results.append(row)
        if not _nonempty(request_id) or ids[request_id] != 1:
            row["blockers"] = ["Supply a unique nonempty request_id for each object."]
            continue
        kind = request.get("kind")
        if kind == "cached_development":
            if set(request) != {"request_id", "kind", "cell_id", "geometry_id"} or not all(
                _nonempty(request[key]) for key in ("cell_id", "geometry_id")
            ):
                row["blockers"] = ["Supply a frozen cell_id and geometry_id with no condition overrides."]
                continue
            row.update(kind=kind, cell_id=request["cell_id"], geometry_id=request["geometry_id"])
            saved = cache.get((row["cell_id"], row["geometry_id"]))
            if saved is None:
                row.update(status="reference_needed", blockers=[cache_error or (
                    "Supply the frozen candidates.csv." if cached_csv is None else
                    "No exact frozen cell/geometry row; use matching evidence or refer for review.")])
                continue
            row.update(status="cached_development_estimate", blockers=["Development only; confirm with a qualified reference."],
                       cached_estimate={"conditions": {**{key: float(saved[key]) for key in ("Alpha", "Re", "Ncrit")}, "Mach": None},
                                        **{key: float(saved[f"predicted_{key}"]) for key in ("Cl", "Cd", "Cm")},
                                        "signed_LD": float(saved["predicted_score"]), "historical_cell_rank": int(saved["predicted_rank"]),
                                        "evidence": "frozen_within_corpus_out_of_fold_prediction_not_reference_truth",
                                        "new_rank_assigned": False})
            continue
        if kind != "external_reference" or set(request) != {"request_id", "kind", "case_id"} or not _nonempty(request["case_id"]):
            row["blockers"] = ["Use cached_development with exact frozen IDs or external_reference with a case_id."]
            continue
        case = request["case_id"]
        row.update(kind=kind, case_id=case)
        if case not in CAL_CASES:
            status, reason = OTHER_CASES.get(case, ("out_of_scope", "No evidence is registered for this exact case ID."))
            row.update(status=status, blockers=[reason])
            continue
        matches = [item for item in cal_items if isinstance(item, dict) and item.get("case_id") == case]
        item = matches[0] if len(matches) == 1 else {}
        blockers = item.get("blockers")
        prepared = item.get("status") == "prepared"
        pointers = _artifact_pointers(item.get("evidence"))
        if ((prepared or item.get("status") == "blocked") and isinstance(blockers, list)
                and all(_nonempty(reason) for reason in blockers) and pointers is not None
                and (not prepared or len(pointers) == 2)):
            reasons = blockers if prepared or blockers else ["Review the failed batch case."]
            row.update(status="reference_review" if prepared else "reference_preparation_failed", blockers=[*reasons, *EXTERNAL_GATES],
                       preparation_evidence={"receipt_sha256": cal_hash, "case_id": case, "reported_status": item["status"],
                                             "reported_artifacts": pointers, "artifact_files_checked_by_cli": False})
        else:
            reason = cal_error or ("CAL receipt case is ambiguous or malformed." if matches else
                                   "No CAL preparation evidence for this case; supply the batch receipt.")
            row.update(status="reference_pending", blockers=[reason, *EXTERNAL_GATES])

    return {"schema_version": 1, "status": "complete_review_only", "results": results,
            "counts": dict(Counter(row["status"] for row in results)),
            "input_sha256": {"cached_candidates": hashlib.sha256(cached_csv).hexdigest() if cached_csv is not None else None,
                             "cal_reference_batch": cal_hash},
            "verified_unseen_cases": 0, "qualified_confidence": False, "automatic_simulation_approved": False,
            "inference_calls": 0, "model_fits": 0, "solver_runs": 0}


def demo_requests():
    cached = {"kind": "cached_development", "geometry_id": "mh116-il - MH 116  9.84%"}
    return {"schema_version": 1, "requests": [
        {**cached, "request_id": "development-example", "cell_id": "fold_0_alpha_4"},
        {**cached, "request_id": "cache-miss", "cell_id": "fold_0_alpha_7"},
        *({"kind": "external_reference", "request_id": case, "case_id": case} for case in CAL_CASES),
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--cached-candidates", type=Path)
    parser.add_argument("--cal-reference-batch", type=Path)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file (default: stdout).")
    args = parser.parse_args()
    try:
        report = review_batch(demo_requests() if args.demo else json.loads(args.requests.read_bytes()),
                              cached_csv=args.cached_candidates.read_bytes() if args.cached_candidates else None,
                              cal_receipt=args.cal_reference_batch.read_bytes() if args.cal_reference_batch else None)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        else:
            print(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
