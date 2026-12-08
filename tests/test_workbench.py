"""Fit-free regression checks for inputs, frozen weights, and mixed batches."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src import screening
from src.geometry.naca import designated_section, generate_naca4
from src.geometry.representation import sample_profile
from src.workbench import model
from src.workbench.batch import predict_sections
from src.workbench.inputs import coordinate_surfaces, image_surfaces


@pytest.fixture
def pinned():
    if not model.BUNDLE_PATH.exists() and Path("/kaggle/working").is_dir():
        pytest.skip("The Kaggle training source snapshot deliberately excludes weights.")
    return model.load_pinned_model()


def coordinate_text(points):
    return "\n".join(" ".join(map(str, p)) for p in points)


def sketch(style="filled", fmt="PNG"):
    upper, lower = generate_naca4("2412", 121)
    points = [(round(20 + 720*x), round(100 - 720*y)) for x, y in np.vstack((upper[::-1], lower))]
    image = Image.new("RGB", (760, 200), "white")
    draw = ImageDraw.Draw(image)
    if style == "open":
        draw.line(points[15:-15], "black", width=3)
    elif style == "outline":
        draw.line([*points, points[0]], "black", width=3)
    else:
        draw.polygon(points, "black")
    if style == "annotated":
        draw.line([(20, 170), (740, 170)], "black", width=2)
    buf = io.BytesIO()
    image.save(buf, fmt)
    return buf.getvalue()


def batch(sections, angles=(5,)):
    return {"sections": sections, "angles": list(angles), "reynolds": 200000, "ncrit": 9}


@pytest.mark.parametrize("fmt", ["Selig", "Lednicer", "Paired coordinates"])
def test_coordinate_conventions_give_the_same_symmetric_section(fmt):
    upper, lower = generate_naca4("0012", 81)
    if fmt == "Selig":
        text = "NACA 0012\n" + coordinate_text(np.vstack((upper[::-1], lower[1:])))
    elif fmt == "Lednicer":
        text = "NACA 0012\n81. 81.\n" + coordinate_text(upper) + "\n\n" + coordinate_text(lower)
    else:
        text = "x,y_upper,y_lower\n" + coordinate_text(np.column_stack((upper, lower[:, 1]))).replace(" ", ",")
    top, bottom, actual = coordinate_surfaces(text)
    assert actual == fmt
    np.testing.assert_allclose(sample_profile(top, bottom).thickness, sample_profile(upper, lower).thickness)


@pytest.mark.parametrize("text", ["4 4\n0 0\n1 0", "x,y\n0,,0", "x,y\n0,0\nNaN,0\n1,0"])
def test_bad_coordinates_are_rejected(text):
    with pytest.raises(ValueError):
        coordinate_surfaces(text)


@pytest.mark.parametrize("style,fmt", [("filled", "PNG"), ("outline", "PNG"), ("filled", "JPEG")])
def test_sketch_preserves_aspect_camber_sign_and_nose(style, fmt):
    upper, lower, kind = image_surfaces(sketch(style, fmt))
    assert kind == "Digitized sketch"
    np.testing.assert_array_equal(upper[0], lower[0])
    profile = sample_profile(upper, lower)
    assert profile.clipped_stations == 0
    assert profile.thickness.max() == pytest.approx(.12, abs=.004)
    assert profile.camber.max() == pytest.approx(.02, abs=.005)


@pytest.mark.parametrize("style", ["open", "annotated"])
def test_ambiguous_sketch_is_referred(style):
    with pytest.raises(ValueError):
        image_surfaces(sketch(style))


def test_mixed_batch_with_duplicate_names_preserves_all_rows_and_units(pinned):
    sections = [{"name": "same", "kind": "example", "code": "0012"},
                {"name": "same", "kind": "image", "data": base64.b64encode(sketch()).decode()},
                {"name": "bad", "kind": "coordinates", "text": "only a header"}]
    result = predict_sections(batch(sections, [0, 5]))
    assert result["model"]["source_sha256"] == model.SOURCE_SHA256
    assert [len(s["profile"] or []) for s in result["sections"]] == [50, 50, 0]
    rows = result["rows"]
    assert [(r["section_id"], r["Alpha"]) for r in rows] == [(i, a) for i in "123" for a in (0, 5)]
    assert rows[0]["Cl"] == rows[0]["Cm"] == 0
    # Independently recorded from the original joblib on the generated 81-station NACA 0012.
    np.testing.assert_allclose([rows[1][k] for k in screening.TARGETS], [.5735392, .01857524, .00136038], atol=4e-6)
    assert rows[1]["signed_LD"] == pytest.approx(rows[1]["Cl"] / rows[1]["Cd"])
    assert all(r["model"] == "pinned_cpu_huber" and r["reference_confirmation_required"] for r in rows[:4])
    assert all(r["status"] == "geometry_referral" and r["Cd"] is None and "header" in r["note"] for r in rows[4:])
    json.dumps(result, allow_nan=False)


def test_drawing_batch_matches_single_and_marks_extrapolation(pinned):
    upper, lower = generate_naca4("2412", 81)
    section = {"name": "cambered", "kind": "drawn", "upper": upper.tolist(), "lower": lower.tolist()}
    rows = predict_sections(batch([section], [5, 30, 1e100]))["rows"]
    solo = predict_sections(batch([section]))["rows"][0]
    np.testing.assert_allclose([rows[0][k] for k in screening.TARGETS], [solo[k] for k in screening.TARGETS], atol=3e-6)
    assert rows[0]["input_format"] == "Drawn sketch"
    assert rows[1]["status"] == "surrogate_estimate" and "Outside training range" in rows[1]["note"]
    assert rows[2]["status"] == "numerical_referral" and rows[2]["Cl"] is None


@pytest.mark.parametrize("override", [{"angles": []}, {"angles": [True]}, {"angles": [1, 1]}, {"reynolds": -1},
                                      {"ncrit": 0}, {"Mach": .3}])
def test_invalid_shared_flow_settings_are_visible(override):
    with pytest.raises(ValueError):
        predict_sections({**batch([{"kind": "example"}]), **override})


def test_cli_pinned_model_is_opt_in_and_exact_cache_hit_skips_loading(tmp_path, monkeypatch):
    upper, lower = generate_naca4("0012", 81)
    geometry = {"geometry_id": "g", "geometry": {"format": "inline", "upper": upper.tolist(), "lower": lower.tolist()}}
    request = {"geometry_id": "g", "request_id": "r", "query_id": "q", "Alpha": 5., "Re": 2e5, "Ncrit": 9., "Mach": 0.}
    data = {"schema_version": 1, "conventions": screening.CONVENTIONS, "geometries": [geometry], "requests": [request]}
    file = tmp_path / "requests.json"
    file.write_text(json.dumps(data))
    assert screening.run_screening(file, tmp_path / "uncached")["results"][0]["status"] == "reference_needed"
    _, info = screening.prepare_geometry(geometry, tmp_path)
    rec = {"geometry_sha256": info["geometry_sha256"], "conventions": screening.CONVENTIONS,
           **{key: request[key] for key in screening.CONDITIONS}, "Cl": 1., "Cd": .02, "Cm": 0.,
           "kind": "synthetic_fixture", "reference_id": "check", "source_url": "https://example.org/test"}
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"schema_version": 1, "records": [rec]}))
    monkeypatch.setattr(model, "load_pinned_model", lambda: pytest.fail("A reference hit loaded the model"))
    result = screening.run_screening(file, tmp_path / "cached", references=refs, pinned_model=True)
    assert result["models_loaded"] == 0 and result["results"][0]["status"] == "cached_reference"


# Mid-chord ordinates from independent published PDAS NACA456 samplnx.zip outputs.
# The example named 67-021.out explicitly specifies 15% thickness in its input/output.
@pytest.mark.parametrize("code,top,bottom", [
    ("23012", .064076, -.041830), ("23112", .062647, -.043285),
    ("63-206", .038250, -.016186), ("64-010", .045834, -.045834),
    ("65-010", .048089, -.048089), ("66-021", .104297, -.104297),
    ("67-015", .074969, -.074969), ("63A010", .046109, -.046109),
    ("64A410", .073417, -.020227), ("65A010", .048618, -.048618),
])
def test_nominal_naca_sections_match_published_midchord_ordinates(code, top, bottom):
    upper, lower, _ = designated_section(code)
    actual = [np.interp(.5, s[:, 0], s[:, 1]) for s in (upper, lower)]
    np.testing.assert_allclose(actual, [top, bottom], atol=3e-5, rtol=0)


def test_six_series_notation_and_loading():
    upper, lower, _ = designated_section("NACA 63(2)-215 a=0.6")
    for alias in ("632215 a=.6", "63₂–215 a = .6"):
        top, bottom, _ = designated_section(alias)
        np.testing.assert_array_equal([upper, lower], [top, bottom])
    uniform = designated_section("63-215")[0]
    assert abs(upper[:, 1] - uniform[:, 1]).max() > .001
    assert designated_section("63012")[2] == "NACA 5-digit"
    assert designated_section("63-012")[2].startswith("NACA 6-series")


@pytest.mark.parametrize("code", ["999999", "21000", "21112", "66A410", "64A410 a=0.6", "63-212 a=2", "0012 MOD"])
def test_undefined_naca_designations_are_referred(code):
    with pytest.raises(ValueError):
        designated_section(code)


def test_chord_and_speed_resolve_to_same_model_inputs(pinned):
    sections = [{"kind": "naca", "name": code, "code": code} for code in ("2412", "23012", "63-212", "64A410")]
    payload = batch(sections, [-6, 0, 12])
    direct = predict_sections(payload)["rows"]
    del payload["reynolds"]
    physical = predict_sections({**payload, "chord_m": .3, "speed_m_s": 10., "kinematic_viscosity_m2_s": .000015})["rows"]
    assert len(physical) == 12
    for row, ref in zip(physical, direct):
        assert row["status"] == "surrogate_estimate" and row["Re"] == pytest.approx(200000) and row["chord_m"] == .3
        np.testing.assert_array_equal([row[k] for k in screening.TARGETS], [ref[k] for k in screening.TARGETS])


def test_nominal_geometry_outside_training_range_stays_an_unqualified_estimate(pinned):
    rows = predict_sections(batch([{"kind": "naca", "code": code} for code in ("0012", "6412")]))["rows"]
    assert rows[0]["outside_training_geometry_features"] == ""
    assert "thickness_001" in rows[1]["outside_training_geometry_features"].split(", ")
    assert "outside the training range" in rows[1]["note"]
    assert all(r["status"] == "surrogate_estimate" and not r["qualified_confidence"] for r in rows)
