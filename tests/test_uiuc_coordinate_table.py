"""Synthetic positional-table tests, executed in the bounded cloud audit."""

from copy import deepcopy

import pytest

from src.data.uiuc_reference import extract_coordinate_table


REGIONS = [{"bbox": [10, 10, 90, 90], "column_separator_x": 50, "rows": 3},
           {"bbox": [110, 10, 190, 60], "column_separator_x": 150, "rows": 1}]


def words():
    result = []
    for x, top, tokens in [(20, 20, ("1.000000", "0.000706")),
                           (20, 40, ("0.000002", "0.000164")),
                           (20, 60, ("1.000000", "0.000706")),
                           (120, 20, ("0.999959", "-0.000000"))]:
        for offset, token in zip((0, 40), tokens):
            result.append({"text": token, "x0": x+offset, "x1": x+offset+20,
                           "top": top, "bottom": top+5})
    result.append({"text": "OTHER_AIRFOIL", "x0": 200, "x1": 230, "top": 20, "bottom": 25})
    return result


def extract(source=None, regions=None, **kwargs):
    options = {"expected_rows": 4, "decimal_places": 6, "row_y_tolerance": 0.5}
    options.update(kwargs)
    return extract_coordinate_table(words() if source is None else source,
                                    regions=deepcopy(REGIONS) if regions is None else regions, **options)


def test_column_continuation_repeated_rows_signed_zero_and_source_positions_are_preserved():
    source = words()[::-1]
    result = extract(source)
    assert result["n_rows"] == 4 and not result["stored_coordinates_transformed"]
    assert [row["x_over_c"] for row in result["rows"]] == [1, .000002, 1, .999959]
    assert result["rows"][0]["published_tokens"] == result["rows"][2]["published_tokens"]
    assert result["rows"][3]["published_tokens"][1] == "-0.000000"
    for row in result["rows"]:
        for saved in row["source_words"]:
            original = source[saved["word_index"]]
            assert saved["text"] == original["text"]
            assert saved["bbox"] == [original[key] for key in ("x0", "top", "x1", "bottom")]


@pytest.mark.parametrize("token", ["0.00070", "nan", "1e-6", "- 0.000001", "header"])
def test_changed_precision_and_non_numeric_tokens_are_rejected(token):
    source = words()
    source[0]["text"] = token
    with pytest.raises(ValueError):
        extract(source)


@pytest.mark.parametrize("change", ["missing", "extra", "straddled", "same_column", "unpaired_y"])
def test_partial_and_ambiguous_rows_are_rejected(change):
    source = words()
    if change == "missing":
        source.pop(0)
    elif change == "extra":
        source.append({"text": "0.123456", "x0": 42, "x1": 48, "top": 20, "bottom": 25})
    elif change == "straddled":
        source[0]["x0"] = 5
    elif change == "same_column":
        source[1].update(x0=41, x1=49)
    else:
        source[1].update(top=21, bottom=26)
    with pytest.raises(ValueError):
        extract(source)


@pytest.mark.parametrize("change", ["overlap", "bad_bounds", "bad_separator", "wrong_count"])
def test_invalid_region_specs_are_rejected(change):
    regions = deepcopy(REGIONS)
    if change == "overlap":
        regions[1]["bbox"] = [20, 10, 190, 60]
    elif change == "bad_bounds":
        regions[0]["bbox"] = [10, 10, 9, 90]
    elif change == "bad_separator":
        regions[0]["column_separator_x"] = 100
    else:
        regions[0]["rows"] = 2
    with pytest.raises(ValueError):
        extract(regions=regions)


def test_adjacent_greedy_groups_with_multiple_valid_pairings_are_rejected():
    source = words()
    for index, top in enumerate((20, 20.4, 20.6, 21)):
        source[index].update(top=top, bottom=top+5)
    with pytest.raises(ValueError, match="Non-unique"):
        extract(source)


@pytest.mark.parametrize("options", [{"expected_rows": True}, {"decimal_places": 0},
                                     {"row_y_tolerance": 0}, {"row_y_tolerance": float("nan")}])
def test_explicit_valid_count_precision_and_tolerance_are_required(options):
    with pytest.raises(ValueError):
        extract(**options)
