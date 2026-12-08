"""Private, full-source geometry identity screening; never a downloader or solver.

Candidate JSON: {"schema_version": 1, "candidates": [{"candidate_id": "...",
"name": "...", "aliases": [], "geometry": {"format": "inline", "upper": [],
"lower": []}, "geometry_source_url": null, "reference_sources": [],
"online_search": {"status": "proposed", "queries": []},
"license_status": "unknown", "notes": "..."}]}. Alternatively geometry is
{"format": "selig", "path": "relative.dat"} (or explicit "lednicer"), or absent.
Metadata is evidence as supplied, not verified permission, aerodynamic accuracy,
or global novelty.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit
import zipfile

import numpy as np

from src.data.loaders import _is_number, _oriented_surfaces, REQUIRED_POLAR_FIELDS
from src.geometry.representation import _interpolate, cosine_spacing, normalize_surfaces

EXPECTED_SHA256 = "6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39"
EXPECTED_COUNT = 825
STATIONS, EXACT, NEAR = 201, 1e-6, 1e-3
LE_GAP, TE_GAP, WRAP = 1e-3, 5e-2, 1e-3
GENERIC = {"", "airfoil", "foil", "profile", "unknown", "unnamed", "untitled", "none",
           "null", "na", "naca", "test", "candidate", "custom", "new", "default",
           "coordinates", "airfoilcoordinates", "data", "section", "aerofoil"}


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _alias(text):
    text = re.sub(r"\.(dat|txt|json)$", "", text.strip().casefold())
    text = "".join(character for character in text if character.isalnum())
    return text if text not in GENERIC else ""


def _aliases(*values):
    return sorted({alias for value in values for part in (value, value.split(" - ")[0])
                   if (alias := _alias(part))})


def _profile(upper, lower):
    surfaces = []
    for value in (upper, lower):
        points = np.asarray(value)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or points.dtype.kind not in "iuf":
            raise ValueError("Geometry must contain numeric (n, 2) arrays")
        points = points.astype(float)
        points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("Geometry needs >2 finite distinct points per branch")
        surfaces.append(points)
    upper, lower, swapped = _oriented_surfaces(dict(
        xss=surfaces[0][:, 0], yss=surfaces[0][:, 1],
        xps=surfaces[1][:, 0], yps=surfaces[1][:, 1]))
    upper, lower = normalize_surfaces(upper, lower)
    if not all(np.isfinite(surface).all() for surface in (upper, lower)):
        raise ValueError("Nonfinite normalized geometry")
    if np.linalg.norm(upper[0] - lower[0]) > LE_GAP or np.linalg.norm(upper[-1] - lower[-1]) > TE_GAP:
        raise ValueError("Unresolved leading/trailing endpoint gap")
    wrapped = False
    for surface in (upper, lower):
        x = surface[:, 0]
        backward = np.diff(x) < -1e-12
        if x.min() < -WRAP or x.max() > 1 + WRAP or np.any(backward & (np.maximum(x[:-1], x[1:]) > WRAP)):
            raise ValueError("Ambiguous folded surface outside wrapped nose")
        ordered = surface[np.argsort(x, kind="stable")]
        if np.any((np.diff(ordered[:, 0]) == 0) & (np.abs(np.diff(ordered[:, 1])) > 1e-12)):
            raise ValueError("Ambiguous duplicate abscissa")
        wrapped |= bool(backward.any())
    profile = np.array([_interpolate(surface, cosine_spacing(STATIONS)) for surface in (upper, lower)])
    if not np.isfinite(profile).all() or not np.isfinite(np.mean(profile[0] - profile[1])):
        raise ValueError("Nonfinite interpolated geometry")
    normalized_swap = bool(np.mean(profile[0] - profile[1]) < 0)
    if normalized_swap:
        profile = profile[::-1].copy()
    zero_thickness = bool(np.allclose(profile[0], profile[1], rtol=0, atol=1e-12))
    if abs(float(np.mean(profile[0] - profile[1]))) <= 1e-12 and not zero_thickness:
        raise ValueError("Ambiguous or degenerate upper/lower orientation")
    crossings = int(np.sum(profile[0] < profile[1]))
    return profile, {"loader_surfaces_swapped": swapped, "normalized_surfaces_swapped": normalized_swap,
                     "upper_points": len(upper), "lower_points": len(lower),
                      "wrapped_nose": wrapped, "zero_thickness_identity_profile": zero_thickness,
                      "crossing_stations": crossings,
                     "would_clip_stations": crossings, "identity_clipped": False,
                      "profile_sha256": hashlib.sha256(profile.astype("<f8").tobytes()).hexdigest()}


def endpoint_diagnostics(document):
    """Measure supplied branch endpoints without closing or repairing their gaps.

    These measurements describe the coordinate representation, not whether the
    physical airfoil or its source force/moment conventions are valid.
    """
    for x, y in (("xss", "yss"), ("xps", "yps")):
        points = np.column_stack((document[x], document[y]))
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()):
            raise ValueError("Endpoint diagnostics require finite numeric source surfaces")
    upper, lower, swapped = _oriented_surfaces(document)
    upper, lower = [surface.astype(float) for surface in (upper, lower)]
    # Match normalization's endpoint orientation, but retain raw first/last evidence below.
    oriented = [surface[::-1] if surface[0, 0] > surface[-1, 0] else surface for surface in (upper, lower)]
    leading, trailing = (oriented[0][0] + oriented[1][0]) / 2, (oriented[0][-1] + oriented[1][-1]) / 2
    chord = float(np.linalg.norm(trailing - leading))
    if not np.isfinite(chord) or chord <= 0:
        raise ValueError("Invalid source chord for endpoint diagnostics")
    normalized = normalize_surfaces(upper, lower)
    if not all(np.isfinite(surface).all() for surface in normalized):
        raise ValueError("Nonfinite normalized endpoint diagnostics")
    result = {"source_chord_length": chord, "loader_surfaces_swapped": swapped,
              "assumed_json_chord_rotation_degrees": float(np.degrees(np.arctan2(
                  trailing[1] - leading[1], trailing[0] - leading[0]))),
              "leading_midpoint_x": float(leading[0]), "leading_midpoint_y": float(leading[1]),
              "trailing_midpoint_x": float(trailing[0]), "trailing_midpoint_y": float(trailing[1]),
              "normalized_leading_gap": float(np.linalg.norm(normalized[0][0] - normalized[1][0])),
              "normalized_trailing_gap": float(np.linalg.norm(normalized[0][-1] - normalized[1][-1])),
              "identity_limits_changed": False, "source_coordinates_modified": False,
              "physical_geometry_qualified": False}
    for side, raw, transformed in zip(("ss", "ps"), (upper, lower), normalized):
        result.update({f"{side}_point_count": len(raw), f"{side}_raw_first_x": float(raw[0, 0]),
                       f"{side}_raw_min_x": float(raw[:, 0].min()),
                       f"{side}_raw_max_x": float(raw[:, 0].max()),
                       f"{side}_raw_first_y": float(raw[0, 1]), f"{side}_raw_last_x": float(raw[-1, 0]),
                       f"{side}_raw_last_y": float(raw[-1, 1]),
                       f"{side}_normalized_min_x": float(transformed[:, 0].min()),
                       f"{side}_normalized_max_x": float(transformed[:, 0].max()),
                       f"{side}_backward_x_steps": int((np.diff(transformed[:, 0]) < -1e-12).sum())})
    result["over_leading_identity_gap_limit"] = result["normalized_leading_gap"] > LE_GAP
    result["over_trailing_identity_gap_limit"] = result["normalized_trailing_gap"] > TE_GAP
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite endpoint diagnostics")
    return result


def parse_selig(text):
    """Parse a TE->LE->TE contour; reject Lednicer counts rather than guess."""
    header, rows = "", []
    for line in text.lstrip("\ufeff").splitlines():
        line = re.split(r"[#!;]", line, maxsplit=1)[0].strip()
        if not line:
            continue
        try:
            row = [float(token) for token in line.split()]
        except ValueError:
            if rows or header:
                raise ValueError("Unexpected nonnumeric Selig line") from None
            header = line
            continue
        if len(row) != 2 or not all(np.isfinite(row)):
            raise ValueError("Selig coordinates require two finite numbers")
        if not rows and all(number > 2 and number.is_integer() for number in row):
            raise ValueError("Lednicer counts are unsupported")
        rows.append(row)
    points = np.asarray(rows, dtype=float)
    if len(points) < 5:
        raise ValueError("Insufficient Selig contour")
    points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
    span = float(np.ptp(points[:, 0]))
    if span <= 0:
        raise ValueError("Zero Selig chord")
    if np.array_equal(points[0], points[-1]) and abs(points[-2, 0] - points[0, 0]) <= span * 1e-6:
        points = points[:-1]  # Explicit closing duplicate after a distinct lower TE.
    leading = int(np.argmin(points[:, 0]))
    if leading < 2 or len(points) - leading < 3:
        raise ValueError("Selig needs >2 points on each TE->LE->TE branch")
    return points[:leading + 1], points[leading:], header


def parse_lednicer(text: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Parse explicit branch counts and preserve every row, endpoint and point order.

    Accept one optional nonnumeric header and blank separators, not comments,
    contour conversion, endpoint repair, or automatic Selig interpretation.
    """
    header, counts, rows = "", None, []
    for line in text.lstrip("\ufeff").splitlines():
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        try:
            row = [float(token) for token in tokens]
        except ValueError:
            if counts is not None or header:
                raise ValueError("Unexpected nonnumeric Lednicer line") from None
            header = line
            continue
        if len(row) != 2 or not all(np.isfinite(row)):
            raise ValueError("Lednicer counts and coordinates require two finite numbers")
        if counts is None:
            # Do not round fractional declared counts into integers through float parsing.
            declared = [Decimal(token) for token in tokens]
            if any(value < 3 or value != value.to_integral_value() for value in declared):
                raise ValueError("Lednicer requires two integral branch counts >=3")
            counts = tuple(int(value) for value in declared)
        else:
            rows.append(row)
            if len(rows) > sum(counts):
                raise ValueError("Lednicer coordinate row count does not match declared branches")
    if counts is None:
        raise ValueError("Missing explicit Lednicer branch counts")
    if len(rows) != sum(counts):
        raise ValueError("Lednicer coordinate row count does not match declared branches")
    return np.asarray(rows[:counts[0]], dtype=float), np.asarray(rows[counts[0]:], dtype=float), header


def _source(archive_path, expected_sha256, expected_count=EXPECTED_COUNT):
    actual = _sha(archive_path)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) or actual != expected_sha256.lower():
        raise ValueError("Archive SHA256 mismatch")
    inventory, profiles, ids = [], [], set()
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for info in members:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename or ":" in info.filename:
                raise ValueError("Unsafe ZIP member path")
        members = sorted((info for info in members if not info.is_dir() and info.filename.lower().endswith(".json")),
                         key=lambda info: info.filename)
        if expected_count <= 0 or len(members) != expected_count:
            raise ValueError("Source JSON membership count mismatch")
        for info in members:
            source_id = PurePosixPath(info.filename).stem
            if not source_id.strip() or source_id.casefold() in ids:
                raise ValueError("Duplicate or blank source JSON ID")
            ids.add(source_id.casefold())
            raw = archive.read(info)
            document = json.loads(raw)
            if (not isinstance(document, dict) or not {"name", "xss", "yss", "xps", "yps", "polars"} <= document.keys()
                    or not isinstance(document["name"], str) or not document["name"].strip()
                    or not isinstance(document["polars"], list) or not all(isinstance(p, dict) for p in document["polars"])):
                raise ValueError("Invalid source document schema")
            usable = sum(all(_is_number(p.get(key)) for key in REQUIRED_POLAR_FIELDS) for p in document["polars"])
            record = dict(source_id=source_id, name=document["name"], member=info.filename,
                          aliases=_aliases(source_id, document["name"]), raw_member_sha256=hashlib.sha256(raw).hexdigest(),
                          usable_polars=usable, no_usable_polars=usable == 0, geometry_status="unresolved", profile_index=None)
            stage = "source_arrays"
            try:
                upper = np.column_stack((document["xss"], document["yss"]))
                lower = np.column_stack((document["xps"], document["yps"]))
                stage = "identity_profile"
                profile, quality = _profile(upper, lower)
            except (ValueError, TypeError, IndexError, OverflowError) as error:
                record.update(geometry_error=str(error), geometry_failure_stage=stage)
                try:
                    record["endpoint_diagnostics"] = endpoint_diagnostics(document)
                except (ValueError, TypeError, IndexError, OverflowError) as diagnostic_error:
                    record.update(endpoint_diagnostics_error=str(diagnostic_error),
                                  endpoint_diagnostics_failure_stage="endpoint_measurement")
            else:
                record.update(quality, geometry_status="resolved", profile_index=len(profiles))
                profiles.append(profile)
            inventory.append(record)
    return inventory, np.asarray(profiles, dtype=float).reshape(-1, 2, STATIONS), actual


def _candidate_geometry(candidate, base):
    geometry = candidate.get("geometry") or {}
    if geometry.get("format") == "inline" and "path" not in geometry:
        upper, lower = geometry.get("upper"), geometry.get("lower")
        provenance = {"geometry_input_sha256": hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()}
    elif geometry.get("format") in {"selig", "lednicer"} and isinstance(geometry.get("path"), str) and not {"upper", "lower"} & geometry.keys():
        path = (base / geometry["path"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError("Geometry path must be a file within the candidate JSON directory")
        raw = path.read_bytes()
        parser = parse_selig if geometry["format"] == "selig" else parse_lednicer
        upper, lower, header = parser(raw.decode("utf-8-sig"))
        provenance = {"geometry_input_sha256": hashlib.sha256(raw).hexdigest(), "geometry_header": header}
    else:
        raise ValueError("Missing geometry or unsupported explicit format (use inline, selig or lednicer)")
    profile, quality = _profile(upper, lower)
    return profile, {**provenance, **quality}


def _reference_status(candidate):
    consulted = []
    for ref in candidate.get("reference_sources", []):
        if not isinstance(ref, dict) or not isinstance(ref.get("url"), str):
            continue
        try:
            url = urlsplit(ref["url"])
            if url.scheme in {"http", "https"} and url.hostname and not re.search(r"\s", ref["url"]):
                consulted.append(ref)
        except ValueError:
            continue
    if any(ref.get("status") == "available" for ref in consulted):
        return "reference_available"
    search = candidate.get("online_search") or {}
    if consulted and (search.get("status") == "references_found_require_reconciliation" or
                      any(isinstance(ref.get("status"), str) and ref["status"].startswith("available_")
                          for ref in consulted)):
        return "reference_found_unqualified"
    queries = search.get("queries")
    if (search.get("status") == "completed" and isinstance(queries, list) and queries
            and all(isinstance(q, str) and q.strip() for q in queries)
            and isinstance(search.get("required_conditions"), dict) and search["required_conditions"]
            and isinstance(search.get("no_suitable_data_reason"), str) and search["no_suitable_data_reason"].strip()
            and any(ref.get("status") in {"consulted", "no_suitable_data"} for ref in consulted)):
        return "data_search_recordedNoSuitable"
    return "not_established"


def _screen(candidate, base, inventory, profiles):
    aliases = _aliases(candidate["candidate_id"], candidate.get("name", ""), *candidate.get("aliases", []))
    alias_hits = [row["source_id"] for row in inventory if set(aliases) & set(row["aliases"])]
    unresolved_count = sum(row["profile_index"] is None for row in inventory)
    result = dict(candidate=candidate, candidate_id=candidate["candidate_id"], alias_hits=alias_hits,
                  novelty_status="novelty_unresolved", match_kind=None, nearest=[], positive_hits=[],
                  automatic_simulation_approved=False, qualified_novelty=False, manual_review_required=True,
                  reference_data_verified=False, redistribution_permission_claimed=False,
                  unresolved_source_count=unresolved_count,
                  comparison_coverage={"source_count": len(inventory),
                                       "comparable_source_count": len(inventory) - unresolved_count,
                                       "compared_source_count": 0, "source_geometry_complete": unresolved_count == 0,
                                       "comparison_complete": False, "evidence_only": True})
    try:
        profile, quality = _candidate_geometry(candidate, base)
        result.update(quality, geometry_status="resolved")
    except (ValueError, TypeError, IndexError, OverflowError, OSError) as error:
        result.update(geometry_status="unresolved", geometry_error=str(error))
    else:
        distances = []
        for row in inventory:
            if row["profile_index"] is None:
                continue
            source = profiles[row["profile_index"]]
            direct, reflected = float(np.max(np.abs(profile - source))), float(np.max(np.abs(profile + source[::-1])))
            if not np.isfinite([direct, reflected]).all():
                raise ValueError("Nonfinite profile comparison")
            distances.append(dict(source_id=row["source_id"], direct_distance=direct, reflected_distance=reflected,
                                  distance=min(direct, reflected), transform="direct" if direct <= reflected else "reflected"))
        distances.sort(key=lambda row: (row["distance"], row["source_id"]))
        result["comparison_coverage"].update(compared_source_count=len(distances),
                                             comparison_complete=bool(inventory) and len(distances) == len(inventory))
        result["nearest"] = distances[:3]
        result["positive_hits"] = [{**row, "hit": "exact" if row["distance"] <= EXACT else "near"}
                                   for row in distances if row["distance"] <= NEAR]
        exact_ids = {row["source_id"] for row in distances if row["distance"] <= EXACT}
        unverified = {row["source_id"] for row in inventory if row["profile_index"] is None} & set(alias_hits)
        result["alias_geometry_unverified"] = bool(unverified)
        result["alias_geometry_inconsistent"] = bool(set(alias_hits) - exact_ids - unverified)
        if alias_hits or exact_ids:
            result.update(novelty_status="in_dataset", match_kind="alias" if alias_hits else
                          ("transformed_equivalent" if distances[0]["transform"] == "reflected" else "exact_geometry"))
        elif result["positive_hits"]:
            result["novelty_status"] = "near_duplicate_refer"
        elif inventory and len(profiles) == len(inventory):
            result["novelty_status"] = "provisional_geometry_novelty"
        result["manual_review_required"] = (result["novelty_status"] != "in_dataset"
                                            or result["alias_geometry_inconsistent"] or bool(unverified))
    reference = result["data_search_status"] = _reference_status(candidate)
    status = result["novelty_status"]
    solver = "blocked_unverified_novelty"
    if status == "in_dataset":
        solver = "in_dataset_no_project_simulation"
    elif status == "provisional_geometry_novelty":
        solver = {"reference_available": "existing_data_first",
                  "reference_found_unqualified": "existing_data_requires_reconciliation",
                  "data_search_recordedNoSuitable": "requires_user_budget_and_physics_approval"}.get(reference, "blocked_reference_search_incomplete")
    result["solver_status"] = solver
    return result


def _run_registry(archive, candidates, output_dir, expected_sha256, expected_count=EXPECTED_COUNT):
    output, candidates = Path(output_dir), Path(candidates).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Registry output directory must be fresh")
    payload = json.loads(candidates.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1 or not isinstance(payload.get("candidates"), list):
        raise ValueError("Expected schema_version=1 and candidates list")
    json.dumps(payload, allow_nan=False)
    ids = set()
    for record in payload["candidates"]:
        if (not isinstance(record, dict) or not isinstance(record.get("candidate_id"), str) or not record["candidate_id"].strip()
                or record["candidate_id"].casefold() in ids or not isinstance(record.get("name", ""), str)
                or not isinstance(record.get("aliases", []), list) or not all(isinstance(a, str) for a in record.get("aliases", []))
                or not isinstance(record.get("reference_sources", []), list)
                or any(record.get(key) is not None and not isinstance(record[key], dict) for key in ("online_search", "geometry"))):
            raise ValueError("Invalid or duplicate candidate record")
        ids.add(record["candidate_id"].casefold())
    inventory, profiles, archive_sha = _source(archive, expected_sha256, expected_count)
    plan = dict(schema_version=1, archive_sha256=archive_sha, candidates_sha256=_sha(candidates),
                expected_count=expected_count, stations=STATIONS, exact_chord=EXACT, near_chord=NEAR,
                leading_gap_chord=LE_GAP, trailing_gap_chord=TE_GAP, wrapped_nose_chord=WRAP,
                metric="max absolute raw upper/lower ordinate delta, direct and reflected; nearest K=3",
                normalization="loader orientation; shared rigid normalize_surfaces; cosine_spacing/_interpolate; no clipping",
                limits="Predeclared engineering identity screens, not label-optimized or physical accuracy bounds; supplied corpus only",
                distribution="private/local profiles only; no archive or polars redistribution; metadata is unverified",
                code_sha256={str(path.name): _sha(path) for path in
                             (Path(__file__), Path(__file__).with_name("loaders.py"), Path(__file__).parents[1] / "geometry/representation.py")})
    output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save("frozen_plan.json", plan)
    results = [_screen(record, candidates.parent, inventory, profiles) for record in payload["candidates"]]
    report = dict(schema_version=1, status="complete", archive_sha256=archive_sha,
                  pinned_current_archive=archive_sha == EXPECTED_SHA256, source_count=len(inventory),
                  source_membership_complete=True, source_geometry_complete=len(profiles) == len(inventory),
                  no_polars_count=sum(row["no_usable_polars"] for row in inventory),
                  unresolved_source_count=len(inventory) - len(profiles), source_inventory=inventory, candidates=results,
                  automatic_simulation_approved=False, qualified_novelty=False, frozen_plan_sha256=_sha(output / "frozen_plan.json"))
    np.savez_compressed(output / "source_profiles.npz", x=cosine_spacing(STATIONS), profiles=profiles,
                        source_ids=np.asarray([r["source_id"] for r in inventory if r["profile_index"] is not None], dtype=str))
    for name, rows, fields in (("source_inventory.csv", inventory, sorted({key for row in inventory for key in row})),
                               ("candidate_summary.csv", results, ["candidate_id", "novelty_status", "match_kind", "geometry_status",
                                "data_search_status", "solver_status", "automatic_simulation_approved", "manual_review_required", "alias_hits", "nearest",
                                "comparison_coverage", "unresolved_source_count"])):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()} for row in rows)
    save("registry.json", report)
    save("hashes.json", {path.name: _sha(path) for path in sorted(output.iterdir()) if path.is_file()})
    return report


def run_registry(archive, candidates, output_dir, *, expected_sha256=EXPECTED_SHA256):
    """Inventory all 825 source documents and write private replay artifacts."""
    return _run_registry(archive, candidates, output_dir, expected_sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive", "candidates", "output-dir"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    args = parser.parse_args()
    run_registry(args.archive, args.candidates, args.output_dir, expected_sha256=args.expected_sha256)


if __name__ == "__main__":
    main()
