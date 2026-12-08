"""Adapt browser inputs to the reference-first screening pipeline."""

import numpy as np

from src.data.loaders import _is_number
from src.geometry.representation import sample_profile
from src.screening import CONVENTIONS, screen_batch
from src.workbench.inputs import read_section


def flow_note(alpha, reynolds, ncrit):
    # Marginal settings in the pinned model's 538,380 training rows.
    outside = []
    if not -19.75 <= alpha <= 22.5:
        outside.append("angle")
    if not 50_000 <= reynolds <= 5_000_000:
        outside.append("Re")
    if ncrit > 9:
        outside.append("Ncrit")
    if outside:
        return "Outside training range for " + ", ".join(outside) + "."
    if reynolds not in (50_000, 100_000, 200_000, 231_000, 500_000, 1e6, 2e6, 5e6) or ncrit not in (1, 5, 9):
        return "Between sampled flow settings."
    return ""


def predict_sections(payload):
    common = {"sections", "angles", "ncrit"}
    dimensional = {"chord_m", "speed_m_s", "kinematic_viscosity_m2_s"}
    if not isinstance(payload, dict) or set(payload) not in (common | {"reynolds"}, common | dimensional):
        raise ValueError("Supply sections, angles, Ncrit and either Re or chord, speed, and kinematic viscosity.")
    sections, angles = payload["sections"], payload["angles"]
    measurements = {}
    if "reynolds" in payload:
        reynolds = payload["reynolds"]
    else:
        measurements = {key: payload[key] for key in sorted(dimensional)}
        if not all(_is_number(v) and v > 0 for v in measurements.values()):
            raise ValueError("Chord, speed, and kinematic viscosity must be finite and positive in SI units.")
        reynolds = payload["chord_m"] * payload["speed_m_s"] / payload["kinematic_viscosity_m2_s"]
    ncrit = payload["ncrit"]
    if not isinstance(sections, list) or not 1 <= len(sections) <= 64:
        raise ValueError("Choose between 1 and 64 airfoils per batch.")
    if not isinstance(angles, list) or not 1 <= len(angles) <= 101 or not all(_is_number(v) for v in angles):
        raise ValueError("Enter 1–101 finite angles in degrees.")
    if len(set(angles)) != len(angles):
        raise ValueError("Each angle in the sweep must be unique.")
    if not all(_is_number(v) and v > 0 for v in (reynolds, ncrit)):
        raise ValueError("Re and Ncrit must be finite positive numbers.")

    geometries, requests, summaries, branches = [], [], [], {}
    for i, section in enumerate(sections):
        gid = str(i + 1)
        record = {"geometry_id": gid}
        section = section if isinstance(section, dict) else {}
        name = section.get("name")
        summary = {"id": gid, "name": name if isinstance(name, str) and name.strip() else f"Section {gid}",
                   "format": section.get("kind", "Unknown"), "error": None, "profile": None}
        try:
            upper, lower, summary["format"] = read_section(section)
            # Keep submitted numbers intact until the shared geometry checks run.
            record["geometry"] = {"format": "inline", "upper": upper.tolist() if isinstance(upper, np.ndarray) else upper,
                                  "lower": lower.tolist() if isinstance(lower, np.ndarray) else lower}
            branches[gid] = upper, lower
        except (ValueError, TypeError, OverflowError) as error:
            summary["error"] = str(error)
        geometries.append(record)
        summaries.append(summary)
        for j, alpha in enumerate(angles):
            requests.append({"request_id": f"{gid}-{j}", "geometry_id": gid, "query_id": str(j),
                             "Alpha": alpha, "Re": reynolds, "Ncrit": ncrit, "Mach": 0})

    report = screen_batch({"schema_version": 1, "conventions": CONVENTIONS, "geometries": geometries,
                           "requests": requests}, pinned_model=True)
    rows = []
    for row in report["results"]:
        gid = row["geometry_id"]
        section = summaries[int(gid) - 1]
        if row["status"] == "geometry_referral":
            section["error"] = section["error"] or row["geometry_error"]
        elif section["profile"] is None:
            upper, lower = branches[gid]
            if row["surfaces_swapped_for_features"]:
                upper, lower = lower, upper
            top, bottom = sample_profile(upper, lower).surfaces()
            section["profile"] = np.column_stack((top, bottom[:, 1])).tolist()
        note = section["error"] or row.get("referral_reason", "")
        outside = row.get("outside_training_geometry_features", [])
        if row["status"] == "surrogate_estimate":
            note = flow_note(row["Alpha"], reynolds, ncrit)
            if outside:
                label = "feature" if len(outside) == 1 else "features"
                note = (note + f" {len(outside)} geometry {label} outside the training range.").strip()
        rows.append({"section_id": gid, "airfoil": section["name"], "input_format": section["format"],
                     **{key: row[key] for key in ("Alpha", "Re", "Ncrit", "Mach", "Cl", "Cd", "Cm", "signed_LD", "status")},
                     **measurements, "model": row["evidence_source"], "model_run_id": report["model_bundle"]["run_id"] if row["evidence_source"] else None,
                     "outside_training_geometry_features": ", ".join(outside), "qualified_confidence": row["qualified_confidence"],
                     "reference_confirmation_required": row["reference_confirmation_required"], "note": note})
    return {"sections": summaries, "rows": rows, "model": report["model_bundle"]}
