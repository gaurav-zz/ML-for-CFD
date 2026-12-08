"""Prepare three pinned UIUC Volume 5 references, without comparison or scoring."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import HTTPRedirectHandler, build_opener

from src.data.uiuc_reference import extract_coordinate_table, parse_export


UIUC = "https://m-selig.ae.illinois.edu"
VOLUME_URL = f"{UIUC}/uiuc_lsat/Low-Speed-Airfoil-Data-V5.pdf"
VOLUME_SHA256 = "0cea30d67ef2e735d15abc0e0b429a896aebc32bc4c68f24bdda600aebf1fa35"
LSAT_URL = f"{UIUC}/pd/pub/lsat"
BATCH_FILENAME = "cal-reference-batch.json"
SELECTED_ROWS = 57
ATTRIBUTION = {
    "GPL.TXT": "99ef66104f7cb52fb3ec2c31953fa02adf87057eebc690c62b79e379a5d6ca87",
    "MANIFEST.html": "9b60880c205fc299b9bd2756ce2679cd44c6d58e23141f957ce433f7c804e45d",
}


@dataclass(frozen=True)
class Region:
    page: int
    column: int
    top: float
    bottom: float
    rows: int
    first: str
    last: str

    def box(self):
        left, right, split = ((94, 190, 140), (252, 349, 299), (411, 508, 457))[self.column]
        return {"bbox": [left, self.top, right, self.bottom], "column_separator_x": split, "rows": self.rows}


@dataclass(frozen=True)
class Case:
    airfoil: str
    builder: str
    run_id: str
    average_re_token: str
    blocks: int
    regions: tuple[Region, ...]

    @property
    def case_id(self):
        return f"{self.airfoil.lower()}_clean"

    @property
    def export_name(self):
        return f"{self.airfoil.lower()}_lift.dat"


# Page numbers are one-based PDF pages, not the printed Appendix A page labels.
CASES = (
    Case("CAL2263m", "C. Greaves", "bb05421.dat", "200000.1", 6, (
        Region(329, 0, 530, 722, 16, "1.000000 0.001296", "0.691715 0.064553"),
        Region(329, 1, 96, 731, 53, "0.656336 0.069721", "0.380887 -0.023951"),
        Region(329, 2, 96, 384, 24, "0.421284 -0.022588", "1.000000 -0.000519"),
    )),
    Case("CAL1215j", "T. Lampe", "bm05558.dat", "199880.0", 5, (
        Region(328, 0, 135.5, 722, 49, "1.000000 0.002421", "0.001399 0.004726"),
        Region(328, 1, 96, 695, 50, "0.000291 0.002191", "1.000000 -0.002605"),
    )),
    Case("CAL4014l", "J. Thomas", "bb05546.dat", "200015.9", 5, (
        Region(330, 1, 195, 722, 44, "1.000000 0.000426", "0.011483 0.018493"),
        Region(330, 2, 96, 731, 53, "0.009944 0.016999", "0.996992 -0.000891"),
        Region(331, 0, 96, 109, 1, "1.000000 -0.000683", "1.000000 -0.000683"),
    )),
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": relative, "sha256": _sha(data), "bytes": len(data)}


def _write_json(root, relative, value):
    return _write(root, relative, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _fetch(root, url, relative, *, byte_limit, expected_sha=None):
    with build_opener(_NoRedirect).open(url, timeout=45) as response:
        data = response.read(byte_limit + 1)
        content_type = response.headers.get("Content-Type")
        final_url = response.geturl()
    if not 0 < len(data) <= byte_limit:
        raise ValueError("Source is empty or exceeds its byte limit")
    if expected_sha is not None and _sha(data) != expected_sha:
        raise ValueError("Source SHA256 does not match the pinned publication")
    return data, {
        **_write(root, relative, data), "url": url, "final_url": final_url,
        "content_type": content_type, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "unmodified_original": True,
    }


def _retain_attribution(root, source):
    """Reuse authenticated distribution materials, not the prior Volume 4 data."""
    previous = json.loads((source / "download_receipt.json").read_text(encoding="utf-8"))
    receipts = []
    for filename, expected_sha in ATTRIBUTION.items():
        data = (source / "originals" / filename).read_bytes()
        matches = [item for item in previous if item["filename"] == filename]
        if (len(matches) != 1 or _sha(data) != expected_sha or matches[0]["sha256"] != expected_sha
                or matches[0]["bytes"] != len(data) or matches[0]["url"] != f"{LSAT_URL}/{filename}"):
            raise ValueError(f"Cached attribution receipt does not bind {filename}")
        receipts.append({**matches[0], **_write(root, f"originals/{filename}", data)})
    return _write_json(root, "attribution-receipt.json", {
        "publisher": "University of Illinois Urbana-Champaign, UIUC Low-Speed Airfoil Tests",
        "source_kernel": "purplray/airfoil-reference-recovery",
        "original_downloads": receipts,
        "scope": "LSAT distribution notices; not a blanket redistribution license for the PDF",
        "modification_notice": "Structured transcription only; original files are unmodified",
    })


def _run_report_line(text, case):
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    label = f"{case.airfoil} Clean "
    starts = [i for i, line in enumerate(lines) if line.startswith(label)]
    if len(starts) != 1:
        raise ValueError("Report does not identify a unique clean model")
    start = starts[0]
    next_model = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("CAL")), len(lines))
    candidates = lines[start:next_model]
    run_base = case.run_id.removesuffix(".dat").upper()
    rows = [line for line in candidates if re.search(rf"\b200,000 {re.escape(run_base)}$", line)]
    if not candidates[1:2] or not candidates[1].startswith(f"({case.builder}) ") or len(rows) != 1:
        raise ValueError("Report does not bind the builder and exact nominal-200,000 lift/moment run")
    return rows[0]


def _transcribe(case, page_words):
    first = case.regions[0]
    left, top, right, _ = first.box()["bbox"]
    header = [word for word in page_words[first.page]
              if left <= word["x0"] and word["x1"] <= right and top - 37 <= word["top"]
              and word["bottom"] <= top]
    header.sort(key=lambda word: (word["top"], word["x0"]))
    if [word["text"] for word in header] != [case.airfoil, "Actual", "x/c", "y/c"]:
        raise ValueError("Coordinate selection is not headed by this model's Actual table")

    rows, regions = [], []
    for index, region in enumerate(case.regions):
        layout = region.box()
        extracted = extract_coordinate_table(page_words[region.page], regions=[layout],
                                             expected_rows=region.rows, decimal_places=6, row_y_tolerance=0.5)
        local_rows = extracted["rows"]
        if (" ".join(local_rows[0]["published_tokens"]) != region.first
                or " ".join(local_rows[-1]["published_tokens"]) != region.last):
            raise ValueError(f"Published coordinate anchors mismatch in PDF page {region.page}, column {region.column + 1}")
        start = len(rows)
        rows.extend({**row, "row_in_contour": start + offset, "region_index": index,
                     "pdf_page": region.page} for offset, row in enumerate(local_rows))
        regions.append({**layout, "pdf_page": region.page, "column": region.column + 1,
                        "first_published_pair": region.first, "last_published_pair": region.last})
    return {
        "table_heading": "Actual", "geometry_kind": "as_built_CMM_measurement",
        "design_coordinates_substituted": False, "stored_coordinates_transformed": False,
        "physical_frame_certified": False, "decimal_places": 6, "n_rows": len(rows),
        "regions": regions, "rows": rows,
    }


def _select_run(case, text):
    # Do not assign a measured-moment policy to the unselected blocks in the output.
    blocks = parse_export(text, "lift_moment", unusable_moment_runs=())
    metadata = {"airfoil": case.airfoil, "builder": case.builder, "comment": "Clean"}
    last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    if (blocks["metadata"] != metadata or blocks["n_blocks"] != case.blocks
            or not last.startswith(f"File {case.export_name} created using program clcm dist V1.1 on ")):
        raise ValueError("Export header, source block count, or publication footer does not match the case")
    selected = [(i, block) for i, block in enumerate(blocks["blocks"]) if block["run_id"] == case.run_id]
    if len(selected) != 1:
        raise ValueError("Exact selected lift/moment run is missing or ambiguous")
    block_index, block = selected[0]
    if (block["n_rows"] != SELECTED_ROWS or block["average_Re_published_token"] != case.average_re_token
            or block["reduction_program"] != "C10.20"):
        raise ValueError("Selected run row count, exact average Reynolds token, or reduction program changed")
    return {
        **block, "source_block_index": block_index, "source_export_block_count": blocks["n_blocks"],
        "source_export_header": metadata, "source_export_footer": last,
        "Mach": None, "Ncrit": None, "nominal_Re": 200000, "Cm_report_origin": "quarter_chord",
        "model_label_frame_equivalence_established": False, "cross_run_stitching": False,
    }


def _save_evidence(root, case, name, value, provenance):
    artifact = _write_json(root, f"{case.case_id}/{name}.json", {
        "schema_version": 1, "case_id": case.case_id, "airfoil": case.airfoil, "builder": case.builder,
        **value,
    })
    receipt = _write_json(root, f"{case.case_id}/{name}-receipt.json", {
        "schema_version": 1, "case_id": case.case_id, "artifact": artifact,
        "n_rows": value["n_rows"], **provenance,
    })
    return {**artifact, "receipt_path": receipt["path"], "receipt_sha256": receipt["sha256"],
            "n_rows": value["n_rows"]}


def prepare_batch(output_dir, *, attribution_from=None):
    """Download at most four fixed sources once; failures never authorize substitution."""
    import pdfplumber
    from pdfminer.pdfexceptions import PDFException

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Batch output directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    batch = {
        "schema_version": 1, "scope": "measured_reference_preparation_only",
        "novelty_status": "novelty_unresolved", "strict_identity_cleared": False,
        "scoring_approved": False, "solver_approved": False,
        "Mach": None, "Ncrit": None, "public_request_limit": 4, "cases": [],
        "future_review_blockers": ["Strict source identity unresolved", "Mach and Ncrit remain unbound",
                                   "Model-input conditions and coefficient reference frame not reconciled"],
    }
    if attribution_from is not None:
        try:
            batch["attribution"] = _retain_attribution(root, Path(attribution_from))
        except (OSError, ValueError, KeyError, TypeError) as error:
            batch["attribution_warning"] = str(error)
    else:
        batch["attribution_warning"] = "Cached LSAT distribution notices were not supplied"

    words, page_errors = {}, {}
    report_error = None
    try:
        pdf, pdf_receipt = _fetch(root, VOLUME_URL, "originals/Low-Speed-Airfoil-Data-V5.pdf",
                                  byte_limit=10_000_000, expected_sha=VOLUME_SHA256)
        batch["volume_5_receipt"] = _write_json(root, "volume-5-receipt.json", pdf_receipt)
        with pdfplumber.open(io.BytesIO(pdf)) as document:
            report_text = document.pages[43].extract_text(layout=True)
            cmm_text = "".join(document.pages[25].extract_text().split())
            moment_text = "".join(document.pages[17].extract_text().split())
            if ("weremeasuredwithacoordinatemeasuringmachine" not in cmm_text
                    or "coordinatesofthetrueairfoils(asdesigned)" not in cmm_text
                    or "airfoilmomentcoefficientaboutthequarterchord" not in moment_text):
                raise ValueError("Missing expected report measurement or moment convention")
            for page in sorted({region.page for case in CASES for region in case.regions}):
                try:
                    words[page] = document.pages[page - 1].extract_words()
                except (OSError, ValueError, IndexError, PDFException) as error:
                    page_errors[page] = str(error)
    except (OSError, ValueError, IndexError, PDFException) as error:
        report_error = f"Volume 5 publication could not be verified: {error}"

    for case in CASES:
        evidence, blockers = {}, []
        try:
            if report_error:
                raise ValueError(report_error)
            pages = list(dict.fromkeys(region.page for region in case.regions))
            for page in pages:
                if page in page_errors:
                    raise ValueError(f"PDF page {page} could not be read: {page_errors[page]}")
            coordinates = _transcribe(case, words)
            evidence["coordinate_table"] = {
                **_save_evidence(root, case, "actual-coordinates", coordinates, {
                    "source": pdf_receipt, "cmm_method_pdf_page": 26, "actual_table_pdf_pages": pages,
                    "word_extractor": "pdfplumber", "word_extractor_version": pdfplumber.__version__,
                }), "actual_table_pdf_pages": pages,
            }
        except (OSError, ValueError, TypeError, KeyError) as error:
            blockers.append(f"actual_coordinates: {error}")

        try:
            data, export_receipt = _fetch(root, f"{LSAT_URL}/vol5/{case.export_name}",
                                          f"originals/{case.export_name}", byte_limit=100_000)
            evidence["lift_moment_export_receipt"] = _write_json(root, f"{case.case_id}/export-receipt.json",
                                                                export_receipt)
            run = _select_run(case, data.decode("ascii"))
            if report_error:
                raise ValueError(report_error)
            report_line = _run_report_line(report_text, case)
            evidence["lift_moment_run"] = {
                **_save_evidence(root, case, "lift-moment-run", run, {
                    "source": export_receipt, "publication": pdf_receipt, "clean_run_pdf_page": 44,
                    "clean_run_report_line": report_line, "moment_origin_pdf_page": 18,
                }), "run_id": case.run_id, "average_Re_published_token": case.average_re_token,
            }
        except (OSError, ValueError, TypeError, KeyError) as error:
            blockers.append(f"lift_moment: {error}")

        batch["cases"].append({
            "case_id": case.case_id, "status": "blocked" if blockers else "prepared",
            "blockers": blockers, "evidence": evidence,
        })
    _write_json(root, BATCH_FILENAME, batch)
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attribution-from", type=Path)
    args = parser.parse_args()
    prepare_batch(args.output_dir, attribution_from=args.attribution_from)
