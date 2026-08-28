import pandas as pd

from agentic_matching.linking import nutrient_check
from agentic_matching.linking.nutrient_check import _pair_deviation, compute_nutrient_deviation, nutrient_deviation_report

# -- _pair_deviation ------------------------------------------------------------------


def test_identical_values_score_zero_deviation():
    row = {"energy_kcal": 100.0, "protein_g": 5.0}
    result = _pair_deviation(row, dict(row))
    assert result["mean_deviation"] == 0.0
    assert set(result["fields_compared"]) == {"energy_kcal", "protein_g"}


def test_different_values_score_positive_deviation():
    a = {"protein_g": 10.0}
    b = {"protein_g": 20.0}
    result = _pair_deviation(a, b)
    assert result["per_field"]["protein_g"] == 0.5  # |10-20| / max(10,20) = 0.5


def test_field_missing_on_one_side_is_excluded_not_averaged_as_zero():
    a = {"protein_g": 10.0, "fat_g": 5.0}
    b = {"protein_g": 10.0, "fat_g": None}
    result = _pair_deviation(a, b)
    assert result["fields_compared"] == ["protein_g"]
    assert result["mean_deviation"] == 0.0


def test_nan_values_treated_as_missing():
    a = {"protein_g": float("nan")}
    b = {"protein_g": 10.0}
    assert _pair_deviation(a, b) is None


def test_no_comparable_field_returns_none():
    assert _pair_deviation({"protein_g": None}, {"protein_g": None}) is None
    assert _pair_deviation({}, {}) is None


# -- nutrient_deviation_report ---------------------------------------------------------

FNDDS_NUTRIENTS = pd.DataFrame(
    [
        {"fdc_id": "f1", "energy_kcal": 100.0, "protein_g": 10.0},
        {"fdc_id": "f2", "energy_kcal": 200.0, "protein_g": 5.0},
        {"fdc_id": "f3", "energy_kcal": None, "protein_g": None},
    ]
)
CATALOG_NUTRIENTS = pd.DataFrame(
    [
        {"code": "c1", "energy_kcal": 100.0, "protein_g": 10.0},  # identical to f1
        {"code": "c2", "energy_kcal": 400.0, "protein_g": 10.0},  # f2 differs a lot on both fields
    ]
)


def test_report_scores_matches_and_computes_aggregate():
    final_matches = pd.DataFrame(
        [
            {"unique_id_l": "f1", "unique_id_r": "c1", "description_l": "a", "description_r": "b"},
            {"unique_id_l": "f2", "unique_id_r": "c2", "description_l": "c", "description_r": "d"},
        ]
    )
    report = nutrient_deviation_report(final_matches, FNDDS_NUTRIENTS, CATALOG_NUTRIENTS, high_deviation_threshold=0.4)
    assert report["available"] is True
    assert report["n_pairs_scored"] == 2
    assert report["n_pairs_missing_nutrient_data"] == 0
    assert report["mean_deviation"] > 0.0
    assert report["pct_high_deviation"] == 0.5  # only the f2/c2 pair clears 0.4
    assert report["high_deviation_examples"][0]["unique_id_l"] == "f2"


def test_report_excludes_pairs_with_no_nutrient_data_at_all():
    final_matches = pd.DataFrame(
        [{"unique_id_l": "f3", "unique_id_r": "c1", "description_l": "a", "description_r": "b"}]  # f3 has no nutrient values
    )
    report = nutrient_deviation_report(final_matches, FNDDS_NUTRIENTS, CATALOG_NUTRIENTS)
    assert report["n_pairs_scored"] == 0
    assert report["n_pairs_missing_nutrient_data"] == 1
    assert report["mean_deviation"] is None


def test_report_excludes_pairs_with_unknown_id():
    final_matches = pd.DataFrame([{"unique_id_l": "unknown", "unique_id_r": "c1"}])
    report = nutrient_deviation_report(final_matches, FNDDS_NUTRIENTS, CATALOG_NUTRIENTS)
    assert report["n_pairs_scored"] == 0
    assert report["n_pairs_missing_nutrient_data"] == 1


def test_report_handles_duplicate_ids_in_a_nutrient_table():
    # Verified real data quirk: OFF's own `code` column is not perfectly unique (60
    # duplicate codes out of 4.66M rows in this project's real food.parquet). A
    # duplicate id used to make .loc[id] return a DataFrame instead of a Series,
    # crashing _pair_deviation with "unsupported operand type(s) for -: 'float' and
    # 'dict'". The first occurrence should be kept, not an error.
    dup_catalog = pd.concat([CATALOG_NUTRIENTS, pd.DataFrame([{"code": "c1", "energy_kcal": 999.0, "protein_g": 999.0}])], ignore_index=True)
    final_matches = pd.DataFrame([{"unique_id_l": "f1", "unique_id_r": "c1", "description_l": "a", "description_r": "b"}])
    report = nutrient_deviation_report(final_matches, FNDDS_NUTRIENTS, dup_catalog)
    assert report["n_pairs_scored"] == 1
    assert report["mean_deviation"] == 0.0  # matched the FIRST c1 row (identical to f1), not the duplicate


def test_report_empty_final_matches():
    report = nutrient_deviation_report(pd.DataFrame(columns=["unique_id_l", "unique_id_r"]), FNDDS_NUTRIENTS, CATALOG_NUTRIENTS)
    assert report["available"] is True
    assert report["n_pairs_scored"] == 0
    assert report["high_deviation_examples"] == []


# -- compute_nutrient_deviation (orchestration) ----------------------------------------


def test_compute_nutrient_deviation_unavailable_when_catalog_source_has_no_nutrient_data(monkeypatch):
    from dataclasses import replace

    from agentic_matching.catalog_source import ACTIVE_CATALOG_SOURCE

    fake_source = replace(ACTIVE_CATALOG_SOURCE, nutrients_parquet=None, flatten_nutrients_sql=None)
    monkeypatch.setattr(nutrient_check, "ACTIVE_CATALOG_SOURCE", fake_source)
    result = compute_nutrient_deviation(pd.DataFrame([{"unique_id_l": "f1", "unique_id_r": "c1"}]))
    assert result == {"available": False, "reason": f"catalog source '{fake_source.name}' has no nutrient data configured"}
