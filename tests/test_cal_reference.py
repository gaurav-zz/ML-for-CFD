"""CAL reference preparation checks, including optional private cloud originals."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

from src.data import cal_reference as cal


CASE = cal.CASES[1]


def _synthetic_export(case):
    header = (f"Airfoil: {case.airfoil}\nBuilder: {case.builder}\nComment: Clean\n"
              f"Number of Reynolds #'s:\n{case.blocks}\n")
    blocks = []
    for index in range(case.blocks):
        selected = index == 1
        run = case.run_id if selected else f"bb{index}.dat"
        reynolds = case.average_re_token if selected else str(60000 + index)
        rows = ["-0.00 .20 -.0300", "1.01 .30 -.0391", "-0.00 .10 -.0400"] * 19 if selected else ["9.99 .90 .1000"]
        blocks.append(f"Average Reynolds #:\n{reynolds}\nNumber of angles of attack:\n{len(rows)}\n"
                      "alpha / Cl / Cm\n" + "\n".join(rows) + "\n"
                      f"Tabulated from data in file {run} & reduced using program C10.20\n")
    return header + "\n".join(blocks) + f"File {case.export_name} created using program clcm dist V1.1 on 03-Apr-2012 10:53:35\n"


def _synthetic_report(case):
    return (f"{case.airfoil} Clean 4.99 178\n"
            f"({case.builder}) 4.100 200,000 OTHER_DRAG 200,000 {case.run_id[:-4].upper()}\n")


def _word(token, x, top, width=36):
    return {"text": token, "x0": x, "x1": x + width, "top": top, "bottom": top + 10}


def test_exact_lift_run_keeps_token_order_and_not_other_runs_or_conditions():
    run = cal._select_run(CASE, _synthetic_export(CASE))
    assert run["source_block_index"] == 1 and run["n_rows"] == 57
    assert run["average_Re_published_token"] == "199880.0"
    assert [row["published_tokens"]["alpha"] for row in run["rows"][:3]] == ["-0.00", "1.01", "-0.00"]
    assert run["rows"][2]["published_tokens"]["Cm"] == "-.0400"
    assert [row["row_in_run"] for row in run["rows"]] == list(range(57))
    assert run["columns"] == ["alpha", "Cl", "Cm"]
    assert not run["cross_run_stitching"] and not run["joint_Cl_Cd_Cm_measurement"]
    assert run["Mach"] is run["Ncrit"] is None


@pytest.mark.parametrize("old,new", [
    ("T. Lampe", "C. Greaves"), ("Comment: Clean", "Comment: Tripped"),
    ("bm05558.dat", "BM05558.dat"), ("199880.0", "199880"),
    ("C10.20", "C10.21"), ("clcm dist V1.1", "clcm dist V1.2"),
    ("57\nalpha", "56\nalpha"), ("File cal1215j_lift.dat", "File cal4014l_lift.dat"),
])
def test_export_binding_fails_closed_on_changed_identity_or_tokens(old, new):
    with pytest.raises(ValueError):
        cal._select_run(CASE, _synthetic_export(CASE).replace(old, new))


def test_report_run_must_be_in_rightmost_lift_column_for_exact_clean_builder():
    report = _synthetic_report(CASE)
    assert cal._run_report_line(report, CASE).endswith("200,000 BM05558")
    with pytest.raises(ValueError, match="exact nominal"):
        cal._run_report_line(report.replace("OTHER_DRAG 200,000 BM05558", "BM05558 200,000 OTHER_LIFT"), CASE)


def test_coordinates_require_actual_header_and_keep_page_continuations_in_source_order():
    case = replace(CASE, regions=(
        cal.Region(328, 0, 135, 174, 2, "1.000000 -0.000000", "0.000001 0.002001"),
        cal.Region(329, 0, 96, 109, 1, "1.000000 -0.000010", "1.000000 -0.000010"),
    ))
    pages = {
        328: [_word("CAL1215j", 96, 100), _word("Actual", 96, 112), _word("x/c", 119, 124, 15),
              _word("y/c", 170, 124, 15), _word("1.000000", 96, 136), _word("-0.000000", 148, 136),
              _word("0.000001", 96, 160), _word("0.002001", 148, 160), _word("True", 252, 112)],
        329: [_word("1.000000", 96, 97), _word("-0.000010", 148, 97)],
    }
    result = cal._transcribe(case, pages)
    assert [row["pdf_page"] for row in result["rows"]] == [328, 328, 329]
    assert [row["row_in_contour"] for row in result["rows"]] == [0, 1, 2]
    assert [row["published_tokens"][1] for row in result["rows"]] == ["-0.000000", "0.002001", "-0.000010"]
    assert result["geometry_kind"] == "as_built_CMM_measurement"
    assert not result["design_coordinates_substituted"] and not result["stored_coordinates_transformed"]
    pages[328][1]["text"] = "True"
    with pytest.raises(ValueError, match="Actual"):
        cal._transcribe(case, pages)


def test_case_specific_bad_coordinate_and_export_are_isolated(tmp_path, monkeypatch):
    class Document:
        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

        @property
        def pages(self):
            text = {
                43: "".join(_synthetic_report(case) for case in cal.CASES),
                25: "were measured with a coordinate measuring machine; coordinates of the true airfoils (as designed)",
                17: "airfoil moment coefficient about the quarter chord",
            }
            return [SimpleNamespace(extract_text=lambda i=i, **kw: text[i], extract_words=lambda: []) for i in range(331)]

    def fetch(root, url, path, **limits):
        requests.append(url)
        if url == cal.VOLUME_URL:
            assert limits["expected_sha"] == cal.VOLUME_SHA256
            data = b"pinned PDF fixture"
        else:
            case = next(case for case in cal.CASES if path.endswith(case.export_name))
            if case == cal.CASES[2]:
                raise OSError("export unavailable")
            data = _synthetic_export(case).encode()
        return data, cal._write(root, path, data)

    def coordinates(case, words):
        if case == cal.CASES[0]:
            raise ValueError("changed coordinate anchor")
        return {"n_rows": 99, "rows": []}

    requests = []
    monkeypatch.setitem(sys.modules, "pdfplumber", SimpleNamespace(open=lambda _: Document(), __version__="fixture"))
    monkeypatch.setitem(sys.modules, "pdfminer.pdfexceptions", SimpleNamespace(PDFException=ValueError))
    monkeypatch.setattr(cal, "_fetch", fetch)
    monkeypatch.setattr(cal, "_transcribe", coordinates)
    result = cal.prepare_batch(tmp_path)
    assert requests == [cal.VOLUME_URL, *(f"{cal.LSAT_URL}/vol5/{case.export_name}" for case in cal.CASES)]
    assert result == json.loads((tmp_path / cal.BATCH_FILENAME).read_text())
    assert [case["status"] for case in result["cases"]] == ["blocked", "prepared", "blocked"]
    assert result["cases"][0]["blockers"] == ["actual_coordinates: changed coordinate anchor"]
    assert "coordinate_table" not in result["cases"][0]["evidence"]
    assert "lift_moment_run" in result["cases"][0]["evidence"]
    assert result["cases"][2]["blockers"] == ["lift_moment: export unavailable"]
    assert "coordinate_table" in result["cases"][2]["evidence"]
    assert "lift_moment_run" not in result["cases"][2]["evidence"]
    assert not any(result[key] for key in ("strict_identity_cleared", "scoring_approved", "solver_approved"))
    with pytest.raises(ValueError, match="must be empty"):
        cal.prepare_batch(tmp_path)


@pytest.mark.skipif(not os.getenv("CAL_BATCH_CLOUD_OUTPUT"), reason="requires the producer's private cloud artifacts")
def test_published_source_roundtrip_from_cloud_receipts():
    import pdfplumber

    root = Path(os.environ["CAL_BATCH_CLOUD_OUTPUT"])
    summary = json.loads((root / cal.BATCH_FILENAME).read_text())
    assert [item["case_id"] for item in summary["cases"]] == [case.case_id for case in cal.CASES]
    assert summary["novelty_status"] == "novelty_unresolved"
    assert not any(summary[key] for key in ("strict_identity_cleared", "scoring_approved", "solver_approved"))
    assert summary["Mach"] is summary["Ncrit"] is None
    assert all(item["status"] == "prepared" for item in summary["cases"]), summary["cases"]

    def load(info):
        raw = (root / info["path"]).read_bytes()
        assert len(raw) == info["bytes"] and hashlib.sha256(raw).hexdigest() == info["sha256"]
        return raw

    volume_receipt = json.loads(load(summary["volume_5_receipt"]))
    assert volume_receipt["sha256"] == cal.VOLUME_SHA256
    load(volume_receipt)
    for notice in json.loads(load(summary["attribution"]))["original_downloads"]:
        load(notice)

    with pdfplumber.open(root / volume_receipt["path"]) as pdf:
        for item, coordinate_rows in zip(summary["cases"], (93, 99, 98), strict=True):
            evidence = item["evidence"]
            for name, count in (("coordinate_table", coordinate_rows), ("lift_moment_run", 57)):
                entry = evidence[name]
                assert count == entry["n_rows"]
                receipt_bytes = (root / entry["receipt_path"]).read_bytes()
                assert hashlib.sha256(receipt_bytes).hexdigest() == entry["receipt_sha256"]
                receipt = json.loads(receipt_bytes)
                assert receipt["case_id"] == item["case_id"] and receipt["n_rows"] == count
                assert load(entry) == load(receipt["artifact"])

            coords = json.loads(load(evidence["coordinate_table"]))
            for region_index, region in enumerate(coords["regions"]):
                text = pdf.pages[region["pdf_page"] - 1].crop(region["bbox"]).extract_text()
                native = [line.split() for line in text.splitlines()]
                rows = [row for row in coords["rows"] if row["region_index"] == region_index]
                assert native == [row["published_tokens"] for row in rows]
            assert [row["row_in_contour"] for row in coords["rows"]] == list(range(coordinate_rows))
            assert coords["table_heading"] == "Actual" and not coords["design_coordinates_substituted"]

            run = json.loads(load(evidence["lift_moment_run"]))
            export = load(json.loads(load(evidence["lift_moment_export_receipt"]))).decode("ascii")
            native = re.search(r"Average Reynolds #:\s*" + re.escape(run["average_Re_published_token"])
                               + r"\s*Number of angles of attack:\s*57\s*alpha\s*/\s*Cl\s*/\s*Cm\s*"
                               + r"([\d.\s+-]+?)\s*Tabulated from data in file " + re.escape(run["run_id"]), export)
            assert native is not None
            assert [line.split() for line in native[1].splitlines()] == [
                [row["published_tokens"][key] for key in ("alpha", "Cl", "Cm")] for row in run["rows"]
            ]
            assert run["Mach"] is run["Ncrit"] is None and not run["cross_run_stitching"]
