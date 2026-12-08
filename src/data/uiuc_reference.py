"""Lossless-row UIUC LSAT reduction export reader, not a joint-polar assembler."""

from __future__ import annotations

import re

import numpy as np


def parse_export(text, kind, *, unusable_moment_runs=None):
    """Preserve numeric tokens, sweep order, source runs and known measurement limitations."""
    if kind not in {"lift_moment", "drag"}:
        raise ValueError("Explicit lift_moment or drag export kind required")
    if kind == "lift_moment" and (
        not isinstance(unusable_moment_runs, (list, tuple, set, frozenset))
        or any(not isinstance(run, str) or not run.strip() for run in unusable_moment_runs)
    ):
        raise ValueError("Explicit unavailable-moment run policy required for lift_moment exports")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    metadata = {}
    for key in ("Airfoil", "Builder", "Comment"):
        matches = [line.split(":", 1)[1].strip() for line in lines if line.startswith(key+":")]
        if len(matches) != 1 or not matches[0]:
            raise ValueError(f"Unique {key} metadata required")
        metadata[key.lower()] = matches[0]
    count_marker = "Number of Reynolds #'s:"
    if lines.count(count_marker) != 1:
        raise ValueError("Unique declared Reynolds-block count required")
    marker = lines.index(count_marker)
    if marker+1 >= len(lines) or not lines[marker+1].isdigit():
        raise ValueError("Integral Reynolds-block count required")
    declared = int(lines[marker+1])
    if declared <= 0:
        raise ValueError("Positive Reynolds-block count required")
    locations = [i for i, line in enumerate(lines) if line == "Average Reynolds #:"]
    if len(locations) != declared:
        raise ValueError("Reynolds-block count mismatch")
    if marker != 3 or locations[0] != marker+2 or any(
        not lines[i].startswith(key+":") for i, key in enumerate(("Airfoil", "Builder", "Comment"))
    ):
        raise ValueError("Unexpected data or metadata order before run blocks")
    expected_header = "alpha / Cl / Cm" if kind == "lift_moment" else "alpha / Cl / Cd / Spanwise Cd's >>>"
    blocks = []
    for index, location in enumerate(locations):
        if location+4 >= len(lines):
            raise ValueError("Truncated Reynolds-block header")
        try:
            reynolds = float(lines[location+1])
        except ValueError as error:
            raise ValueError("Invalid run-average Reynolds number") from error
        if not np.isfinite(reynolds) or reynolds <= 0 or lines[location+2] != "Number of angles of attack:" or not lines[location+3].isdigit():
            raise ValueError("Invalid Reynolds/row-count metadata")
        count = int(lines[location+3])
        header = re.sub(r"\s+", " ", lines[location+4])
        if header != expected_header or count <= 0:
            raise ValueError("Export columns or row count mismatch")
        start, stop = location+5, location+5+count
        if stop >= len(lines):
            raise ValueError("Truncated numeric run")
        columns = ("alpha", "Cl", "Cm") if kind == "lift_moment" else ("alpha", "Cl", "Cd", *[f"spanwise_Cd_{i}" for i in range(8)])
        rows = []
        for row_number, line in enumerate(lines[start:stop]):
            tokens = line.split()
            if len(tokens) != len(columns):
                raise ValueError("Numeric column count mismatch")
            try:
                values = np.asarray(tokens, dtype=float)
            except ValueError as error:
                raise ValueError("Non-numeric coefficient row") from error
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite published coefficient row")
            rows.append({"row_in_run": row_number, **dict(zip(columns, values.tolist())), "published_tokens": dict(zip(columns, tokens))})
        match = re.fullmatch(r"Tabulated from data in file (\S+) & reduced using program (\S+)", lines[stop])
        if match is None:
            raise ValueError("Explicit source run and reduction footer required")
        run, reduction = match.groups()
        if kind == "lift_moment":
            usable = run.lower() not in {r.lower() for r in unusable_moment_runs}
            for row in rows:
                row["Cm_published"] = row["Cm"]
                row["Cm_measured_usable"] = usable
                row["Cm_usable"] = row["Cm"] if usable else None
                row["moment_quality_reason"] = None if usable else "Primary report identifies unavailable moment measurement; numeric export retained, not treated as measured truth"
        next_location = locations[index+1] if index+1 < len(locations) else len(lines)
        trailer = lines[stop+1:next_location]
        extension = "lft" if kind == "lift_moment" else "drg"
        if trailer:
            legacy = re.fullmatch(rf"File \S+\.{extension} created using program \S+ on .+", trailer[0])
            volume_five_lift = kind == "lift_moment" and re.fullmatch(
                r"File \S+_lift\.dat created using program clcm dist V1\.1 on .+", trailer[0]
            )
            if index != len(locations)-1 or len(trailer) != 1 or not (legacy or volume_five_lift):
                raise ValueError("Unrecognized data between run blocks")
        blocks.append({"run_id": run, "reduction_program": reduction, "average_Re": reynolds,
                       "average_Re_published_token": lines[location+1],
                       "Re_is_run_average_not_per_row": True, "columns": list(columns), "rows": rows,
                       "n_rows": count, "kind": kind, "joint_Cl_Cd_Cm_measurement": False})
    if len({block["run_id"].lower() for block in blocks}) != len(blocks):
        raise ValueError("Duplicate source run IDs")
    return {"metadata": metadata, "kind": kind, "n_blocks": declared, "blocks": blocks,
            "interpretation": "Published experimental reductions, not raw instrument data or normalized joint reference rows"}


def extract_coordinate_table(words, *, regions, expected_rows, decimal_places, row_y_tolerance):
    """Transcribe explicit PDF column windows in page order, never in airfoil-x order."""
    if (type(expected_rows) is not int or expected_rows <= 0 or type(decimal_places) is not int
        or decimal_places <= 0 or not np.isfinite(row_y_tolerance) or row_y_tolerance <= 0):
        raise ValueError("Positive explicit row count, precision and layout tolerance required")
    boxes = []
    for region in regions:
        box = np.asarray(region["bbox"], dtype=float)
        split = region["column_separator_x"]
        if (box.shape != (4,) or not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]
            or not np.isfinite(split) or not box[0] < split < box[2]
            or type(region["rows"]) is not int or region["rows"] <= 0):
            raise ValueError("Explicit nondegenerate column window and row count required")
        if any(max(box[0], other[0]) < min(box[2], other[2]) and
               max(box[1], other[1]) < min(box[3], other[3]) for other in boxes):
            raise ValueError("Overlapping coordinate-table regions")
        boxes.append(box)
    if not boxes or sum(region["rows"] for region in regions) != expected_rows:
        raise ValueError("Total and per-region row counts must agree")
    numeric = re.compile(rf"[+-]?\d+\.\d{{{decimal_places}}}")
    rows = []
    for region_index, (region, box) in enumerate(zip(regions, boxes)):
        selected = []
        for word_index, word in enumerate(words):
            bounds = np.asarray([word[key] for key in ("x0", "top", "x1", "bottom")], dtype=float)
            if not np.isfinite(bounds).all() or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                raise ValueError("Invalid PDF word bounds")
            intersects = max(bounds[0], box[0]) < min(bounds[2], box[2]) and max(bounds[1], box[1]) < min(bounds[3], box[3])
            if not intersects:
                continue
            if bounds[0] < box[0] or bounds[1] < box[1] or bounds[2] > box[2] or bounds[3] > box[3]:
                raise ValueError("Coordinate-table word straddles a selection boundary")
            if not isinstance(word["text"], str) or numeric.fullmatch(word["text"]) is None:
                raise ValueError("Non-numeric token or changed coordinate precision")
            selected.append({"word_index": word_index, "text": word["text"], "bbox": bounds.tolist()})
        ordered = sorted(selected, key=lambda word: (word["bbox"][1], word["bbox"][0]))
        split = region["column_separator_x"]
        for word in ordered:
            candidates = [other for other in ordered
                          if (word["bbox"][2] < split < other["bbox"][0]
                              or other["bbox"][2] < split < word["bbox"][0])
                          and abs(word["bbox"][1]-other["bbox"][1]) <= row_y_tolerance
                          and max(word["bbox"][1], other["bbox"][1]) < min(word["bbox"][3], other["bbox"][3])]
            if len(candidates) != 1:
                raise ValueError("Non-unique coordinate-table row pairing")
        groups = []
        for word in ordered:
            if not groups or word["bbox"][1]-groups[-1][0]["bbox"][1] > row_y_tolerance:
                groups.append([word])
            else:
                groups[-1].append(word)
        if len(groups) != region["rows"]:
            raise ValueError("Coordinate-table region row count mismatch")
        for row_in_region, group in enumerate(groups):
            group.sort(key=lambda word: word["bbox"][0])
            if (len(group) != 2 or not group[0]["bbox"][2] < region["column_separator_x"] < group[1]["bbox"][0]
                or max(word["bbox"][1] for word in group) >= min(word["bbox"][3] for word in group)):
                raise ValueError("Unpaired or ambiguous coordinate-table row")
            tokens = [word["text"] for word in group]
            values = [float(token) for token in tokens]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite coordinate-table value")
            rows.append({"row_in_contour": len(rows), "region_index": region_index,
                         "row_in_region": row_in_region, "published_tokens": tokens,
                         "x_over_c": values[0], "y_over_c": values[1], "source_words": group})
    return {"n_rows": len(rows), "rows": rows, "decimal_places": decimal_places,
            "regions": regions, "stored_coordinates_transformed": False,
            "interpretation": "Published coordinate-table transcription; page order and tokens retained, physical frame not certified"}
