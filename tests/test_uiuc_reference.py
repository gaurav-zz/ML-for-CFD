"""Synthetic format/quality tests; source-data verification executes on cloud."""

import pytest

from src.data.uiuc_reference import parse_export


def export(kind="lift_moment", run="bm04978.dat"):
    header = "alpha / Cl / Cm" if kind == "lift_moment" else "alpha / Cl / Cd / Spanwise Cd's >>>"
    rows = "5.12 .882 -.0817\n4.49 .823 -.0816" if kind == "lift_moment" else "5.02 .902 .0138 "+" ".join([".0138"]*8)+"\n4.09 .806 .0134 "+" ".join([".0134"]*8)
    return f"Airfoil: E387 (E)\nBuilder: Y. Tinel\nComment: clean\nNumber of Reynolds #'s:\n1\nAverage Reynolds #:\n200083\nNumber of angles of attack:\n2\n{header}\n{rows}\nTabulated from data in file {run} & reduced using program C10.20\n"


def test_rows_tokens_and_descending_sweep_order_are_preserved():
    parsed = parse_export(export(), "lift_moment", unusable_moment_runs=())
    block = parsed["blocks"][0]
    assert block["run_id"] == "bm04978.dat" and block["reduction_program"] == "C10.20"
    assert [row["alpha"] for row in block["rows"]] == [5.12, 4.49]
    assert block["rows"][0]["published_tokens"]["Cm"] == "-.0817"
    assert not block["joint_Cl_Cd_Cm_measurement"]


def test_published_but_unmeasured_moment_is_flagged_not_silently_deleted():
    result = parse_export(export(run="BM05121.dat"), "lift_moment", unusable_moment_runs=["bm05121.dat"])
    rows = result["blocks"][0]["rows"]
    assert len(rows) == 2 and rows[0]["Cm_published"] == -.0817
    assert rows[0]["Cm_usable"] is None and not rows[0]["Cm_measured_usable"]


def test_drag_preserves_eight_spanwise_values_and_does_not_invent_moment():
    parsed = parse_export(export("drag"), "drag")
    row = parsed["blocks"][0]["rows"][0]
    assert len([key for key in row if key.startswith("spanwise_Cd_")]) == 8
    assert "Cm" not in row and row["published_tokens"]["alpha"] == "5.02"


@pytest.mark.parametrize("old,new", [("Number of angles of attack:\n2", "Number of angles of attack:\n3"),
                                     ("-.0817", "nan"), ("Number of Reynolds #'s:\n1", "Number of Reynolds #'s:\n2"),
                                     ("bm04978.dat & reduced", "bm04978.dat altered & reduced"),
                                     ("alpha / Cl / Cm", "alpha / Cl / Cd")])
def test_malformed_counts_coefficients_and_provenance_are_rejected(old, new):
    with pytest.raises(ValueError):
        parse_export(export().replace(old, new), "lift_moment", unusable_moment_runs=())


@pytest.mark.parametrize("text", [
    "unexpected row\n"+export(),
    export().replace("Average Reynolds #:", "discarded row\nAverage Reynolds #:", 1),
    export()+"File truncated data\n",
    export()+"File test.drg created using program C10.20 on Thu May 22 2003\n",
])
def test_unrecognized_prefix_and_file_trailers_are_not_silently_discarded(text):
    with pytest.raises(ValueError):
        parse_export(text, "lift_moment", unusable_moment_runs=())


def test_publication_file_creation_notice_is_permitted_after_final_run():
    text = export()+"File e387_c.lft created using program C10.20 on Thu May 22 17:01:21 2003\n"
    assert parse_export(text, "lift_moment", unusable_moment_runs=())["n_blocks"] == 1


def test_multiple_runs_preserve_repeated_angles_and_run_specific_moment_quality():
    first = export().replace("Number of Reynolds #'s:\n1", "Number of Reynolds #'s:\n2")
    first = first.replace("Number of angles of attack:\n2", "Number of angles of attack:\n3")
    first = first.replace("4.49 .823 -.0816\n", "4.49 .823 -.0816\n5.12 .900 -.0820\n")
    second = export(run="bm05121.dat").split("Average Reynolds #:", 1)[1]
    parsed = parse_export(first+"Average Reynolds #:\n"+second, "lift_moment",
                          unusable_moment_runs=["bm05121.dat"])
    assert [block["run_id"] for block in parsed["blocks"]] == ["bm04978.dat", "bm05121.dat"]
    assert [row["alpha"] for row in parsed["blocks"][0]["rows"]] == [5.12, 4.49, 5.12]
    assert parsed["blocks"][0]["rows"][2]["published_tokens"]["Cl"] == ".900"
    assert all(row["Cm_measured_usable"] for row in parsed["blocks"][0]["rows"])
    assert all(row["Cm_usable"] is None for row in parsed["blocks"][1]["rows"])
    repeated = export().replace("4.49 .823", "5.12 .823")
    assert [row["alpha"] for row in parse_export(repeated, "lift_moment", unusable_moment_runs=())["blocks"][0]["rows"]] == [5.12, 5.12]


@pytest.mark.parametrize("old,new", [("200083", "nan"), ("200083", "0"),
                                     ("Number of angles of attack:\n2", "Number of angles of attack:\n0")])
def test_invalid_reynolds_or_empty_run_is_rejected(old, new):
    with pytest.raises(ValueError):
        parse_export(export().replace(old, new), "lift_moment", unusable_moment_runs=())


@pytest.mark.parametrize("policy", [None, "bm05121.dat", [None], [""]])
def test_lift_moment_requires_explicit_valid_availability_policy(policy):
    with pytest.raises(ValueError, match="run policy"):
        parse_export(export(), "lift_moment", unusable_moment_runs=policy)
