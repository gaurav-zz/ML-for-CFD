"""Synthetic/pure registry checks, intended for cloud execution only."""

import copy
import csv
import hashlib
import json
import sys
import zipfile

import numpy as np
import pytest

from src.data import reference_registry as rr
from src.geometry.representation import _interpolate, cosine_spacing, normalize_surfaces


def surfaces(thickness=0.06, camber=0.015):
    x = np.linspace(0, 1, 21)
    bump = 4 * x * (1 - x)
    return np.column_stack((x, (camber + thickness) * bump)), np.column_stack((x, (camber - thickness) * bump))


def document(upper=None, lower=None, **updates):
    if upper is None:
        upper, lower = surfaces()
    return {"name": "REF-17 - Reference section", "xss": upper[:, 0].tolist(), "yss": upper[:, 1].tolist(),
            "xps": lower[:, 0].tolist(), "yps": lower[:, 1].tolist(),
            "polars": [{"alpha": 0, "Re": 1e6, "Cl": 0.4, "Cd": 0.01}], **updates}


def candidate(upper=None, lower=None, **updates):
    if upper is None:
        upper, lower = surfaces()
    return {"candidate_id": "proposal-9", "name": "Proposed section", "aliases": [],
            "geometry": {"format": "inline", "upper": upper.tolist(), "lower": lower.tolist()},
            "geometry_source_url": None, "reference_sources": [], "online_search": {"status": "proposed", "queries": []},
            "license_status": "unknown", "notes": "Unverified proposal", **updates}


def make_archive(tmp_path, members=None):
    path = tmp_path / "source.zip"
    members = members if members is not None else {"json/ref17.json": document()}
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, json.dumps(content))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), len(members)


def run(tmp_path, records, members=None):
    archive, digest, count = make_archive(tmp_path, members)
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps({"schema_version": 1, "candidates": records}), encoding="utf-8")
    return rr._run_registry(archive, path, tmp_path / "registry", digest, count)


@pytest.fixture(autouse=True)
def forbid_network_extraction_and_processed_loader(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Registry must not fetch, extract, or use the 818-only loader")
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    monkeypatch.setattr("src.data.loaders.urlopen", forbidden)
    monkeypatch.setattr("src.data.loaders.load_dataset_tables", forbidden)
    monkeypatch.setattr(zipfile.ZipFile, "extract", forbidden)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", forbidden)


@pytest.mark.parametrize("degrees", [-15, 0, 15])
@pytest.mark.parametrize("reverse,swap,reflect", [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_rigid_transform_order_surface_swap_and_reflection(tmp_path, degrees, reverse, swap, reflect):
    upper, lower = surfaces()
    if reflect:
        upper, lower = lower * [1, -1], upper * [1, -1]
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    upper, lower = [points @ rotation * 7.25 + [3.8, -4.2] for points in (upper, lower)]
    if reverse:
        upper, lower = upper[::-1], lower[::-1]
    if swap:
        upper, lower = lower, upper
    result = run(tmp_path, [candidate(upper, lower)])["candidates"][0]
    assert result["novelty_status"] == "in_dataset"
    assert result["match_kind"] == ("transformed_equivalent" if reflect else "exact_geometry")
    assert result["positive_hits"][0]["distance"] <= rr.EXACT
    assert result["solver_status"] == "in_dataset_no_project_simulation"
    assert result["automatic_simulation_approved"] is False


@pytest.mark.parametrize("field,value", [("candidate_id", "REF17.JSON"), ("name", "ref-17.dat"),
                                        ("aliases", ["REF-17 - Reference Section"]), ("aliases", ["rEf17"])])
def test_alias_conservative_even_when_shape_inconsistent(tmp_path, field, value):
    result = run(tmp_path, [candidate(*surfaces(0.12), **{field: value})])["candidates"][0]
    assert result["novelty_status"] == "in_dataset"
    assert result["alias_hits"] == ["ref17"]
    assert result["alias_geometry_inconsistent"] and result["manual_review_required"]
    assert not result["positive_hits"]


@pytest.mark.parametrize("alias", ["", "Airfoil", "UNKNOWN.DAT", "NACA", "airfoil coordinates", "test"])
def test_generic_aliases_cannot_match(tmp_path, alias):
    record = candidate(*surfaces(0.12), name=alias, aliases=[alias])
    result = run(tmp_path, [record], {"json/ref17.json": document(name=alias or "Unknown")})["candidates"][0]
    assert result["alias_hits"] == []
    assert result["novelty_status"] == "provisional_geometry_novelty"


@pytest.mark.parametrize("delta,status", [(0, "in_dataset"), (1e-6, "in_dataset"),
                                         (1.0001e-6, "near_duplicate_refer"), (1e-3, "near_duplicate_refer"),
                                         (1.0001e-3, "provisional_geometry_novelty")])
def test_exact_inclusive_and_near_inclusive_boundaries(monkeypatch, tmp_path, delta, status):
    monkeypatch.setattr(rr, "_candidate_geometry", lambda *args: (np.zeros((2, 201)), {}))
    inventory = [{"source_id": "ref", "aliases": [], "profile_index": 0}]
    result = rr._screen(candidate(), tmp_path, inventory, np.full((1, 2, 201), delta))
    assert result["novelty_status"] == status
    assert result["nearest"][0]["direct_distance"] == delta
    assert result["nearest"][0]["reflected_distance"] == delta
    assert result["automatic_simulation_approved"] is False
    if status == "near_duplicate_refer":
        assert result["manual_review_required"] and result["solver_status"] == "blocked_unverified_novelty"


def test_every_source_compared_and_top_three_recorded(tmp_path):
    members = {f"json/source{i}.json": document(*surfaces(0.03 + i * 0.01), name=f"Section {i}") for i in range(5)}
    result = run(tmp_path, [candidate(*surfaces(0.07))], members)["candidates"][0]
    assert result["novelty_status"] == "in_dataset"
    assert result["nearest"][0]["source_id"] == "source4"
    assert len(result["nearest"]) == 3
    assert result["positive_hits"][0]["source_id"] == "source4"
    assert result["unresolved_source_count"] == 0
    assert result["comparison_coverage"] == {"source_count": 5, "comparable_source_count": 5,
                                             "compared_source_count": 5, "source_geometry_complete": True,
                                             "comparison_complete": True, "evidence_only": True}


def test_no_polars_seven_are_still_source_members(tmp_path):
    invalid_polars = [[], [{}], [{"alpha": 1, "Re": 1e6}], [{"alpha": True, "Re": 1, "Cl": 0, "Cd": 0}],
                      [{"alpha": 0, "Re": 1, "Cl": "bad", "Cd": 0}], [{"alpha": 0, "Re": None, "Cl": 0, "Cd": 0}], []]
    members = {"json/ref17.json": document()}
    members.update({f"json/raw-only-{i}.json": document(*surfaces(0.08 + i * 0.01), name=f"Raw only {i}", polars=p)
                    for i, p in enumerate(invalid_polars)})
    report = run(tmp_path, [candidate(*surfaces(0.14))], members)
    assert report["source_count"] == 8 and report["no_polars_count"] == 7
    assert report["source_geometry_complete"] and report["source_membership_complete"]
    assert report["candidates"][0]["novelty_status"] == "in_dataset"
    assert report["candidates"][0]["positive_hits"][0]["source_id"] == "raw-only-6"


def test_crossing_ordinates_remain_raw_not_clipped(tmp_path):
    upper, lower = surfaces()
    lower[8:12, 1] = upper[8:12, 1] + 0.004
    profile, quality = rr._profile(upper, lower)
    normalized = normalize_surfaces(upper, lower)
    expected = np.array([_interpolate(branch, cosine_spacing(201)) for branch in normalized])
    np.testing.assert_array_equal(profile, expected)
    assert np.any(profile[0] - profile[1] < 0)
    assert quality["crossing_stations"] == quality["would_clip_stations"] > 0
    assert quality["identity_clipped"] is False
    report = run(tmp_path, [candidate(upper, lower)], {"json/crossed.json": document(upper, lower)})
    assert report["candidates"][0]["novelty_status"] == "in_dataset"
    with np.load(tmp_path / "registry/source_profiles.npz", allow_pickle=False) as replay:
        np.testing.assert_array_equal(replay["profiles"][0], expected)


def test_coincident_surface_identity_is_retained_without_physical_qualification(tmp_path):
    upper, lower = surfaces(thickness=0., camber=0.)
    report = run(tmp_path, [candidate(upper, lower)], {"json/flat.json": document(upper, lower)})
    assert report["source_geometry_complete"] is True
    assert report["source_inventory"][0]["zero_thickness_identity_profile"] is True
    assert report["candidates"][0]["novelty_status"] == "in_dataset"
    assert report["candidates"][0]["automatic_simulation_approved"] is False


@pytest.mark.parametrize("broken", [{"xss": []}, {"yss": [0]}, {"xss": "invalid"}, {"yss": [None] * 21}])
def test_unresolved_source_inventory_blocks_unmatched_only(tmp_path, broken):
    members = {"json/good.json": document(), "json/bad.json": document(name="Broken reference", **broken)}
    report = run(tmp_path, [candidate(), candidate(*surfaces(0.12), candidate_id="unmatched"),
                            candidate(*surfaces(0.11), candidate_id="alias", aliases=["bad"])], members)
    assert report["source_count"] == 2 and report["unresolved_source_count"] == 1
    assert not report["source_geometry_complete"]
    assert len(report["source_inventory"]) == 2
    exact, unmatched, alias = report["candidates"]
    assert exact["novelty_status"] == alias["novelty_status"] == "in_dataset"
    assert unmatched["novelty_status"] == "novelty_unresolved"
    assert unmatched["solver_status"] == "blocked_unverified_novelty"
    assert alias["alias_geometry_unverified"] and alias["manual_review_required"]
    bad = next(row for row in report["source_inventory"] if row["source_id"] == "bad")
    assert bad["geometry_status"] == "unresolved" and bad["profile_index"] is None
    assert bad["geometry_failure_stage"] in {"source_arrays", "identity_profile"}
    assert "endpoint_diagnostics" not in bad
    assert bad["endpoint_diagnostics_failure_stage"] == "endpoint_measurement"
    assert bad["endpoint_diagnostics_error"]
    for result in (exact, unmatched, alias):
        assert result["unresolved_source_count"] == 1
        assert result["comparison_coverage"] == {"source_count": 2, "comparable_source_count": 1,
                                                 "compared_source_count": 1, "source_geometry_complete": False,
                                                 "comparison_complete": False, "evidence_only": True}
        assert result["automatic_simulation_approved"] is result["qualified_novelty"] is False


def test_source_swap_is_recorded(tmp_path):
    upper, lower = surfaces()
    report = run(tmp_path, [candidate()], {"json/swapped.json": document(lower, upper)})
    assert report["source_inventory"][0]["loader_surfaces_swapped"] is True


def test_endpoint_diagnostics_measure_gaps_without_repairing_or_qualifying():
    upper, lower = surfaces()
    upper[0, 1], lower[0, 1] = .003, -.003
    source = document(upper, lower)
    original = copy.deepcopy(source)
    measured = rr.endpoint_diagnostics(source)
    assert source == original
    assert measured["normalized_leading_gap"] == pytest.approx(.006)
    assert measured["over_leading_identity_gap_limit"]
    assert not measured["identity_limits_changed"]
    assert not measured["source_coordinates_modified"]
    assert not measured["physical_geometry_qualified"]
    with pytest.raises(ValueError, match="endpoint gap"):
        rr._profile(upper, lower)


@pytest.mark.parametrize("scale", [.1, 10.])
def test_endpoint_gap_ratios_are_scale_invariant(scale):
    upper, lower = surfaces()
    upper[-1, 1], lower[-1, 1] = .008, -.008
    expected = rr.endpoint_diagnostics(document(upper, lower))
    actual = rr.endpoint_diagnostics(document(upper * scale, lower * scale))
    for key in ("normalized_leading_gap", "normalized_trailing_gap"):
        assert actual[key] == pytest.approx(expected[key])


@pytest.mark.parametrize("reverse_upper,reverse_lower", [(True, False), (False, True), (True, True)])
def test_endpoint_diagnostics_preserve_raw_order_and_measure_oriented_gaps(reverse_upper, reverse_lower):
    upper, lower = surfaces()
    upper[0, 1], lower[0, 1] = .003, -.003
    upper[-1, 1], lower[-1, 1] = .008, -.008
    expected = rr.endpoint_diagnostics(document(upper, lower))
    upper = upper[::-1] if reverse_upper else upper
    lower = lower[::-1] if reverse_lower else lower
    source = document(upper, lower)
    original = copy.deepcopy(source)
    actual = rr.endpoint_diagnostics(source)
    assert source == original
    for key in ("normalized_leading_gap", "normalized_trailing_gap", "source_chord_length",
                "assumed_json_chord_rotation_degrees"):
        assert actual[key] == pytest.approx(expected[key])
    for side, raw in (("ss", upper), ("ps", lower)):
        assert actual[f"{side}_raw_first_x"] == raw[0, 0]
        assert actual[f"{side}_raw_first_y"] == raw[0, 1]
        assert actual[f"{side}_raw_last_x"] == raw[-1, 0]
        assert actual[f"{side}_raw_last_y"] == raw[-1, 1]


@pytest.mark.parametrize("le_upper,le_lower,te_upper,te_lower", [(.00536, 0., 0., 0.),
                         (0., 0., .10990, -.12402), (0., 0., .04237, -.04239)])
def test_unresolved_source_endpoint_evidence_does_not_repair_promote_or_change_profiles(
        tmp_path, monkeypatch, le_upper, le_lower, te_upper, te_lower):
    upper, lower = surfaces()
    upper[0, 1], lower[0, 1] = le_upper, le_lower
    upper[-1, 1], lower[-1, 1] = te_upper, te_lower
    members = {"json/good.json": document(), "json/native.json": document(upper, lower, name="Native reference")}
    records = [candidate(), candidate(*surfaces(.12), candidate_id="unmatched"),
               candidate(*surfaces(.11), candidate_id="alias", aliases=["native"])]
    original_members, original_records = copy.deepcopy(members), copy.deepcopy(records)
    original_diagnostics = rr.endpoint_diagnostics
    def immutable_diagnostics(source):
        original = copy.deepcopy(source)
        measured = original_diagnostics(source)
        assert source == original
        return measured
    monkeypatch.setattr(rr, "endpoint_diagnostics", immutable_diagnostics)
    report = run(tmp_path, records, members)
    assert members == original_members and records == original_records
    bad = next(row for row in report["source_inventory"] if row["source_id"] == "native")
    assert bad["geometry_status"] == "unresolved" and bad["profile_index"] is None
    assert bad["geometry_failure_stage"] == "identity_profile"
    assert "endpoint gap" in bad["geometry_error"]
    measured = bad["endpoint_diagnostics"]
    assert measured == original_diagnostics(original_members["json/native.json"])
    assert measured["over_leading_identity_gap_limit"] == (le_upper != le_lower)
    assert measured["over_trailing_identity_gap_limit"] == (te_upper != te_lower)
    assert measured["identity_limits_changed"] is measured["source_coordinates_modified"] is False
    assert measured["physical_geometry_qualified"] is False
    exact, unmatched, alias = report["candidates"]
    assert exact["novelty_status"] == alias["novelty_status"] == "in_dataset"
    assert alias["alias_geometry_unverified"] and alias["manual_review_required"]
    assert unmatched["novelty_status"] == "novelty_unresolved"
    assert unmatched["solver_status"] == "blocked_unverified_novelty"
    assert all(result["unresolved_source_count"] == 1 for result in report["candidates"])
    assert all(not result["comparison_coverage"]["comparison_complete"] for result in report["candidates"])
    expected, quality = rr._profile(*surfaces())
    good = next(row for row in report["source_inventory"] if row["source_id"] == "good")
    assert good["profile_sha256"] == quality["profile_sha256"]
    with np.load(tmp_path / "registry/source_profiles.npz", allow_pickle=False) as replay:
        np.testing.assert_array_equal(replay["profiles"][0], expected)
        assert replay["source_ids"].tolist() == ["good"]
    plan = json.loads((tmp_path / "registry/frozen_plan.json").read_text())
    assert (plan["leading_gap_chord"], plan["trailing_gap_chord"], plan["wrapped_nose_chord"]) == (1e-3, 5e-2, 1e-3)
    with (tmp_path / "registry/source_inventory.csv").open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["source_id"] == "native")
        assert row["geometry_failure_stage"] == "identity_profile"
        assert json.loads(row["endpoint_diagnostics"]) == measured
    with (tmp_path / "registry/candidate_summary.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
        assert all(row["unresolved_source_count"] == "1" for row in summary)
        assert all(json.loads(row["comparison_coverage"])["compared_source_count"] == 1 for row in summary)


@pytest.mark.parametrize("stage", ["_profile", "endpoint_diagnostics"])
def test_unexpected_source_or_diagnostic_exceptions_propagate(tmp_path, monkeypatch, stage):
    upper, lower = surfaces()
    upper[0, 1] = .00536
    archive, digest, count = make_archive(tmp_path, {"json/native.json": document(upper, lower)})
    def unexpected(*args, **kwargs):
        raise RuntimeError("Unexpected implementation failure")
    monkeypatch.setattr(rr, stage, unexpected)
    with pytest.raises(RuntimeError, match="Unexpected implementation failure"):
        rr._source(archive, digest, count)


def test_folded_unresolved_source_still_has_endpoint_evidence(tmp_path):
    upper, lower = surfaces()
    upper[10, 0] = .2
    archive, digest, count = make_archive(tmp_path, {"json/folded.json": document(upper, lower)})
    inventory, profiles, _ = rr._source(archive, digest, count)
    record = inventory[0]
    assert record["geometry_status"] == "unresolved" and record["profile_index"] is None
    assert record["geometry_failure_stage"] == "identity_profile" and "folded" in record["geometry_error"]
    measured = record["endpoint_diagnostics"]
    assert measured["normalized_leading_gap"] == measured["normalized_trailing_gap"] == 0.
    assert not measured["over_leading_identity_gap_limit"] and not measured["over_trailing_identity_gap_limit"]
    assert measured["ss_backward_x_steps"] == 1
    assert profiles.shape == (0, 2, 201)


def test_all_unresolved_sources_preserved_with_empty_safe_replay(tmp_path):
    report = run(tmp_path, [candidate()], {"json/bad.json": document(xss=[])})
    assert report["source_count"] == report["unresolved_source_count"] == 1
    assert report["candidates"][0]["novelty_status"] == "novelty_unresolved"
    result = report["candidates"][0]
    assert result["unresolved_source_count"] == 1
    assert result["comparison_coverage"]["comparable_source_count"] == 0
    assert result["comparison_coverage"]["compared_source_count"] == 0
    assert not result["comparison_coverage"]["comparison_complete"]
    with np.load(tmp_path / "registry/source_profiles.npz", allow_pickle=False) as replay:
        assert replay["profiles"].shape == (0, 2, 201)
        assert replay["source_ids"].size == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_geometry_is_unresolved(value):
    upper, lower = surfaces()
    upper[10, 1] = value
    with pytest.raises(ValueError, match="finite"):
        rr._profile(upper, lower)


@pytest.mark.parametrize("gap,valid", [(0.0005, True), (0.003, False)])
def test_leading_edge_gap_tolerance(gap, valid):
    upper, lower = surfaces()
    upper[0, 1], lower[0, 1] = gap / 2, -gap / 2
    if valid:
        assert rr._profile(upper, lower)[0].shape == (2, 201)
    else:
        with pytest.raises(ValueError, match="endpoint gap"):
            rr._profile(upper, lower)


def selig_text(upper, lower, duplicate_le=False, close=False):
    points = np.vstack((upper[::-1], lower if duplicate_le else lower[1:]))
    if close:
        points = np.vstack((points, points[0]))
    return "Named Selig section\n# Coordinates\n" + "\n".join(f"{x:.16g} {y:.16g} ! point" for x, y in points)


@pytest.mark.parametrize("duplicate_le,close", [(False, False), (True, False), (True, True)])
def test_selig_comments_duplicate_le_and_closing_te(tmp_path, duplicate_le, close):
    upper, lower = surfaces()
    upper[-1, 1], lower[-1, 1] = 0.002, -0.002
    text = selig_text(upper, lower, duplicate_le, close)
    parsed_upper, parsed_lower, header = rr.parse_selig(text)
    assert header == "Named Selig section"
    np.testing.assert_allclose(rr._profile(parsed_upper, parsed_lower)[0], rr._profile(upper, lower)[0], atol=1e-15)
    (tmp_path / "explicit.dat").write_text(text, encoding="utf-8")
    result = run(tmp_path, [candidate(geometry={"format": "selig", "path": "explicit.dat"})],
                 {"json/ref.json": document(upper, lower)})["candidates"][0]
    assert result["novelty_status"] == "in_dataset" and result["geometry_header"] == header
    assert result["geometry_input_sha256"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("text", ["Lednicer\n21 21\n0 0", "Header\n1 0\n0 0\n1 0", "Header\n1 nan",
                                 "Header\n1 0\nnot a point", "Header\n1 0 3"])
def test_ambiguous_or_invalid_selig_rejected(text):
    with pytest.raises(ValueError):
        rr.parse_selig(text)


def lednicer_text(upper, lower, header="Native branch section"):
    branches = ["\n".join(f"{x:.17g} {y:.17g}" for x, y in branch) for branch in (upper, lower)]
    return (header + "\n" if header else "") + f"{len(upper)}.0 {len(lower)}.0\n\n" + "\n\n".join(branches) + "\n"


@pytest.mark.parametrize("header", ["", "Native branch section"])
@pytest.mark.parametrize("reverse_upper,reverse_lower", [(False, False), (True, False), (False, True), (True, True)])
def test_lednicer_preserves_separate_endpoints_duplicates_and_original_order(header, reverse_upper, reverse_lower):
    upper = np.array([[0., .00536], [.3, .07], [.3, .07], [1., .02]])
    lower = np.array([[0., 0.], [.2, -.02], [.6, -.03], [1., -.04], [1., -.04]])
    upper = upper[::-1] if reverse_upper else upper
    lower = lower[::-1] if reverse_lower else lower
    original_upper, original_lower = upper.copy(), lower.copy()
    text = "\ufeff\n" + lednicer_text(upper, lower, header)
    parsed_upper, parsed_lower, parsed_header = rr.parse_lednicer(text)
    assert parsed_header == header
    assert parsed_upper.dtype.kind == parsed_lower.dtype.kind == "f"
    np.testing.assert_array_equal(parsed_upper, original_upper)
    np.testing.assert_array_equal(parsed_lower, original_lower)
    np.testing.assert_array_equal(upper, original_upper)
    np.testing.assert_array_equal(lower, original_lower)
    assert (len(parsed_upper), len(parsed_lower)) == (4, 5)


@pytest.mark.parametrize("counts", ["3 3", "3. 3.", "3e0 3.0"])
def test_lednicer_accepts_exact_integral_counts(counts):
    upper = np.array([[0., .00536], [.5, .1], [1., .01]])
    lower = np.array([[0., 0.], [.5, -.1], [1., -.01]])
    rows = "\n".join(f"{x:.17g} {y:.17g}" for x, y in np.vstack((upper, lower)))
    parsed_upper, parsed_lower, header = rr.parse_lednicer(counts + "\n" + rows)
    assert header == ""
    np.testing.assert_array_equal(parsed_upper, upper)
    np.testing.assert_array_equal(parsed_lower, lower)


@pytest.mark.parametrize("text,message", [("", "Missing explicit"), ("Header", "Missing explicit"),
    ("Header\nOther header\n3 3", "nonnumeric"), ("3", "two finite"), ("3 3 3", "two finite"),
    ("2 3", "integral"), ("3 2", "integral"), ("-3 3", "integral"), ("3.5 3", "integral"),
    ("3.0000000000000000001 3", "integral"), ("nan 3", "two finite"), ("3 inf", "two finite"),
    ("Header\n1 0\n0 0\n1 0", "integral"), ("3 3\n0", "two finite"), ("3 3\n0 0 0", "two finite"),
    ("3 3\n0 nan", "two finite"), ("3 3\ninf 0", "two finite"), ("3 3\n0 -inf", "two finite"),
    ("3 3\nnot a point", "nonnumeric"), ("3 3\n0 0 # point", "nonnumeric")])
def test_lednicer_rejects_invalid_counts_coordinates_and_format_ambiguity(text, message):
    with pytest.raises(ValueError, match=message):
        rr.parse_lednicer(text)


@pytest.mark.parametrize("counts,row_count", [("3 3", 0), ("3 3", 5), ("3 3", 7), ("3 4", 6)])
def test_lednicer_rejects_missing_or_extra_declared_rows(counts, row_count):
    with pytest.raises(ValueError, match="row count"):
        rr.parse_lednicer(counts + "\n" + "\n".join(["0 0"] * row_count))


def test_explicit_lednicer_candidate_preserves_checksum_input_and_identity(tmp_path):
    upper, lower = surfaces()
    text = "\ufeff" + lednicer_text(upper, lower)
    path = tmp_path / "native.dat"
    path.write_text(text, encoding="utf-8")
    record = candidate(geometry={"format": "lednicer", "path": "native.dat"})
    original = copy.deepcopy(record)
    result = run(tmp_path, [record])["candidates"][0]
    assert result["novelty_status"] == "in_dataset" and result["match_kind"] == "exact_geometry"
    assert result["geometry_header"] == "Native branch section"
    assert result["geometry_input_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert result["candidate"] == original and record == original
    assert path.read_bytes() == text.encode()
    assert result["automatic_simulation_approved"] is result["qualified_novelty"] is False


def test_native_separate_le_is_not_artificially_resolved_by_lednicer_parser(tmp_path):
    upper, lower = surfaces()
    upper[0, 1], lower[0, 1] = .00536, 0.
    text = lednicer_text(upper, lower)
    parsed_upper, parsed_lower, _ = rr.parse_lednicer(text)
    np.testing.assert_array_equal(parsed_upper[0], [0., .00536])
    np.testing.assert_array_equal(parsed_lower[0], [0., 0.])
    with pytest.raises(ValueError, match="endpoint gap"):
        rr._profile(parsed_upper, parsed_lower)
    # A converted contour drops the native lower LE; it is not original-branch evidence.
    _, converted_lower, _ = rr.parse_selig(selig_text(upper, lower))
    np.testing.assert_array_equal(converted_lower[0], upper[0])
    (tmp_path / "native.dat").write_text(text, encoding="utf-8")
    record = candidate(geometry={"format": "lednicer", "path": "native.dat"}, aliases=["ref17"])
    original = copy.deepcopy(record)
    result = run(tmp_path, [record])["candidates"][0]
    assert result["candidate"] == original and record == original
    assert result["geometry_status"] == "unresolved" and "endpoint gap" in result["geometry_error"]
    assert result["novelty_status"] == "novelty_unresolved"
    assert result["solver_status"] == "blocked_unverified_novelty"
    assert result["comparison_coverage"]["comparable_source_count"] == 1
    assert result["comparison_coverage"]["compared_source_count"] == 0
    assert not result["comparison_coverage"]["comparison_complete"]
    assert result["automatic_simulation_approved"] is result["qualified_novelty"] is False


@pytest.mark.parametrize("format", ["selig", "lednicer"])
def test_explicit_geometry_formats_never_fall_back(tmp_path, format):
    text = lednicer_text(*surfaces()) if format == "selig" else selig_text(*surfaces())
    (tmp_path / "wrong-format.dat").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Lednicer"):
        rr._candidate_geometry(candidate(geometry={"format": format, "path": "wrong-format.dat"}), tmp_path)


def test_wrapped_nose_allowed_but_folded_or_ambiguous_points_rejected():
    upper, lower = surfaces()
    wrapped = np.insert(upper, 1, [-0.0002, 0.0003], axis=0)
    assert rr._profile(wrapped, lower)[1]["wrapped_nose"]
    folded = upper.copy()
    folded[10, 0] = 0.2
    with pytest.raises(ValueError, match="folded"):
        rr._profile(folded, lower)
    duplicate = np.insert(upper, 5, [upper[5, 0], upper[5, 1] + 0.002], axis=0)
    with pytest.raises(ValueError, match="duplicate abscissa"):
        rr._profile(duplicate, lower)
    upper[-1, 1] = 0.1
    with pytest.raises(ValueError, match="endpoint gap"):
        rr._profile(upper, lower)


@pytest.mark.parametrize("geometry", [None, {}, {"format": "lednicer", "path": "never.dat"},
                                     {"upper": [[0, 0]], "lower": [[0, 0]]}, {"format": "pickle", "path": "never.pkl"},
                                     {"format": "inline", "upper": [[0, 0], [1, 0]], "lower": []}])
def test_missing_invalid_or_unsupported_geometry_never_qualifies_even_with_alias(tmp_path, geometry):
    result = run(tmp_path, [candidate(geometry=geometry, aliases=["ref17"])])["candidates"][0]
    assert result["novelty_status"] == "novelty_unresolved"
    assert result["solver_status"] == "blocked_unverified_novelty"
    assert result["alias_hits"] == ["ref17"]
    assert not result["automatic_simulation_approved"]
    assert result["unresolved_source_count"] == 0
    assert result["comparison_coverage"]["comparable_source_count"] == 1
    assert result["comparison_coverage"]["compared_source_count"] == 0
    assert not result["comparison_coverage"]["comparison_complete"]


@pytest.mark.parametrize("format", ["selig", "lednicer"])
def test_no_candidate_path_escape_or_symlink_escape(tmp_path, format):
    base = tmp_path / "inputs"
    base.mkdir()
    (tmp_path / "outside.dat").write_text(selig_text(*surfaces()), encoding="utf-8")
    (base / "link.dat").symlink_to(tmp_path / "outside.dat")
    for name in ("../outside.dat", str(tmp_path / "outside.dat"), "link.dat"):
        with pytest.raises(ValueError, match="within the candidate"):
            rr._candidate_geometry(candidate(geometry={"format": format, "path": name}), base)


def no_data_candidate():
    return candidate(*surfaces(0.12), reference_sources=[{"url": "https://example.org/research", "kind": "catalog",
                     "conditions": {"Re": "unknown"}, "status": "consulted"}],
                     online_search={"status": "completed", "queries": ["section force polars"],
                     "required_conditions": {"Re": 200000, "Mach": 0}, "no_suitable_data_reason": "Only unmatched conditions found"})


@pytest.mark.parametrize("missing", ["status", "queries", "required_conditions", "no_suitable_data_reason", "source_urls"])
def test_no_data_claim_requires_all_documentation(tmp_path, missing):
    record = no_data_candidate()
    if missing == "source_urls":
        record["reference_sources"] = []
    else:
        record["online_search"].pop(missing)
    result = run(tmp_path, [record])["candidates"][0]
    assert result["novelty_status"] == "provisional_geometry_novelty"
    assert result["data_search_status"] == "not_established"
    assert result["solver_status"] == "blocked_reference_search_incomplete"
    assert not result["automatic_simulation_approved"]


def test_documented_search_still_requires_explicit_budget_physics_approval(tmp_path):
    result = run(tmp_path, [no_data_candidate()])["candidates"][0]
    assert result["data_search_status"] == "data_search_recordedNoSuitable"
    assert result["solver_status"] == "requires_user_budget_and_physics_approval"
    assert result["automatic_simulation_approved"] is False
    assert result["qualified_novelty"] is False


def test_found_but_unqualified_references_are_not_treated_as_missing_data(tmp_path):
    record = candidate(*surfaces(0.12), reference_sources=[{
        "url": "https://example.org/author-polars", "kind": "published_plot",
        "status": "available_requires_geometry_reconciliation"}], online_search={
        "status": "references_found_require_reconciliation", "queries": ["author polar data"]})
    result = run(tmp_path, [record])["candidates"][0]
    assert result["novelty_status"] == "provisional_geometry_novelty"
    assert result["data_search_status"] == "reference_found_unqualified"
    assert result["solver_status"] == "existing_data_requires_reconciliation"
    assert result["reference_data_verified"] is False
    assert result["automatic_simulation_approved"] is False


@pytest.mark.parametrize("url", ["file:///secret", "https://[broken", "http://", "https://example.org/bad url"])
def test_invalid_reference_url_is_not_evidence(url):
    record = no_data_candidate()
    record["reference_sources"][0]["url"] = url
    assert rr._reference_status(record) == "not_established"


def test_public_reference_and_unknown_license_metadata_preserved(tmp_path):
    record = no_data_candidate()
    record["reference_sources"].append({"url": "https://example.org/polar", "kind": "experimental",
        "status": "available", "conditions": {"Re": [200000, 300000], "Mach": "unknown", "Cm_origin": None},
        "license_status": "unknown", "sweep": "upsweep only", "notes": ["Do not merge rounded Re"]})
    record["notes"] = {"proposed": True, "raw_vs_analyzed_geometry": "unverified"}
    record["automatic_simulation_approved"] = True  # Preserved proposal cannot override derived decisions.
    original = copy.deepcopy(record)
    result = run(tmp_path, [record])["candidates"][0]
    assert result["candidate"] == original and record == original
    assert result["data_search_status"] == "reference_available"
    assert result["solver_status"] == "existing_data_first"
    assert result["candidate"]["license_status"] == "unknown"
    assert result["automatic_simulation_approved"] is False
    assert result["reference_data_verified"] is result["redistribution_permission_claimed"] is False


@pytest.mark.parametrize("kind", ["hash", "count", "duplicate", "traversal", "absolute", "windows", "schema", "json", "not_zip"])
def test_source_integrity_failures_rejected_without_output(tmp_path, kind):
    members = {"json/ref.json": document()}
    if kind == "duplicate":
        members["other/REF.json"] = document()
    elif kind in {"traversal", "absolute", "windows"}:
        members = {{"traversal": "../ref.json", "absolute": "/ref.json", "windows": "C:\\ref.json"}[kind]: document()}
    elif kind == "schema":
        members["json/ref.json"].pop("polars")
    archive, digest, count = make_archive(tmp_path, members)
    if kind == "hash":
        digest = "0" * 64
    elif kind == "count":
        count += 1
    elif kind == "json":
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("json/ref.json", "{invalid")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    elif kind == "not_zip":
        archive.write_bytes(b"not zip")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps({"schema_version": 1, "candidates": [candidate()]}), encoding="utf-8")
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        rr._run_registry(archive, path, tmp_path / "registry", digest, count)
    assert not (tmp_path / "registry").exists()


def test_fresh_output_plan_hashes_and_nonobject_replay(tmp_path, monkeypatch):
    original_screen = rr._screen
    def check_plan(*args):
        assert (tmp_path / "registry/frozen_plan.json").is_file()
        return original_screen(*args)
    monkeypatch.setattr(rr, "_screen", check_plan)
    report = run(tmp_path, [candidate()])
    output = tmp_path / "registry"
    hashes = json.loads((output / "hashes.json").read_text())
    assert set(hashes) == {"registry.json", "candidate_summary.csv", "source_inventory.csv", "source_profiles.npz", "frozen_plan.json"}
    assert all(hashlib.sha256((output / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())
    plan = json.loads((output / "frozen_plan.json").read_text())
    assert (plan["stations"], plan["exact_chord"], plan["near_chord"]) == (201, 1e-6, 1e-3)
    assert report["frozen_plan_sha256"] == hashes["frozen_plan.json"]
    with np.load(output / "source_profiles.npz", allow_pickle=False) as replay:
        assert replay["profiles"].shape == (1, 2, 201)
        assert replay["source_ids"].tolist() == ["ref17"]
        assert all(replay[key].dtype.kind != "O" for key in replay.files)
        fingerprint = hashlib.sha256(replay["profiles"][0].astype("<f8").tobytes()).hexdigest()
        assert fingerprint == report["source_inventory"][0]["profile_sha256"]
    with (output / "source_inventory.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream))[0]["source_id"] == "ref17"
    assert '"Cl"' not in (output / "registry.json").read_text()
    before = (output / "registry.json").read_bytes()
    with pytest.raises(FileExistsError):
        rr._run_registry(tmp_path / "missing.zip", tmp_path / "candidates.json", output, "0" * 64, 1)
    assert (output / "registry.json").read_bytes() == before


def test_existing_empty_output_also_rejected(tmp_path):
    output = tmp_path / "empty"
    output.mkdir()
    with pytest.raises(FileExistsError):
        rr.run_registry(tmp_path / "missing.zip", tmp_path / "missing.json", output)


@pytest.mark.parametrize("payload", [{"schema_version": 2, "candidates": []}, {"schema_version": True, "candidates": []},
                                    {"schema_version": 1, "candidates": [candidate(), candidate()]},
                                    {"schema_version": 1, "candidates": [{"candidate_id": "bad", "aliases": "name"}]}])
def test_candidate_schema_failures_precede_archive_read(tmp_path, payload):
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        rr._run_registry(tmp_path / "missing.zip", path, tmp_path / "registry", "0" * 64, 1)


def test_cli_pins_count_and_default_hash(monkeypatch):
    calls = []
    monkeypatch.setattr(rr, "_run_registry", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["registry", "--archive", "a.zip", "--candidates", "c.json", "--output-dir", "fresh"])
    rr.main()
    assert calls == [("a.zip", "c.json", "fresh", rr.EXPECTED_SHA256)]
    assert rr.EXPECTED_COUNT == 825
    assert rr.EXPECTED_SHA256 == "6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39"
    monkeypatch.setattr(sys, "argv", ["registry", "--archive", "a.zip", "--candidates", "c.json", "--output-dir", "fresh", "--expected-count", "818"])
    with pytest.raises(SystemExit):
        rr.main()
