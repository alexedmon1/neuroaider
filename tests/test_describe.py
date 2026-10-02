"""DesignHelper.describe(): every row, column and contrast, with what it means."""

import numpy as np
import pandas as pd

from neuroaider import DesignHelper


def _df():
    return pd.DataFrame({
        "participant_id": [f"sub-{i}" for i in range(8)],
        "dose": ["C", "C", "L", "L", "H", "H", "M", "M"],
        "sex": ["F", "M"] * 4,
        "age": [30.0, 31, 29, 30, 32, 31, 30, 29],
    })


def test_dummy_coded_levels_are_two_group_tests_naming_both_groups():
    h = DesignHelper(_df())
    h.add_categorical("dose", coding="dummy", reference="C")
    h.add_contrast("H_gt_C", vector=[0, 1, 0, 0])
    h.add_contrast("C_gt_H", vector=[0, -1, 0, 0])
    h.add_contrast("H_vs_L", factor="dose", level="H")
    rec = h.describe()
    first, second, third = rec["contrasts"]
    assert first["test_kind"] == "two_group" and (first["group_a"], first["group_b"]) == ("H", "C")
    assert first["tests"] == "dose H > C"
    assert (second["group_a"], second["group_b"]) == ("C", "H"), "the sign flips the groups"
    assert third["tests"] == "dose H > C"
    assert "the H - C difference" in rec["columns"][1]["meaning"]
    assert rec["rows"]["ids"] == [f"sub-{i}" for i in range(8)]
    assert rec["groups"] == {"C": 2, "H": 2, "L": 2, "M": 2}
    assert rec["n"] == 8 and rec["schema"] == "neurofaune.design/1"


def test_two_level_columns_of_one_factor_compare_their_means():
    h = DesignHelper(_df(), add_intercept=False)
    h.add_categorical("sex", coding="dummy")
    h.add_binary_group_contrasts("sex", "F_gt_M", "M_gt_F")
    rec = h.describe()
    assert [(c["group_a"], c["group_b"]) for c in rec["contrasts"]] == [("F", "M"), ("M", "F")]
    assert "group mean" in rec["columns"][0]["meaning"]


def test_covariates_are_regressions_and_the_intercept_one_sample():
    h = DesignHelper(_df())
    h.add_covariate("age", mean_center=True)
    h.add_contrast("age_pos", covariate="age", direction="+")
    h.add_contrast("mean", vector=[1, 0])
    rec = h.describe()
    assert rec["contrasts"][0] == {**rec["contrasts"][0], "test_kind": "regression",
                                   "tests": "Positive association with age"}
    assert rec["contrasts"][1]["test_kind"] == "one_sample"
    assert rec["columns"][1]["kind"] == "covariate"


def test_a_weighted_contrast_is_spelled_out():
    h = DesignHelper(_df())
    h.add_categorical("dose", coding="dummy", reference="C")
    h.add_contrast("linear", vector=[0, 0.72, -0.3, 0.18])
    rec = h.describe()
    assert rec["contrasts"][0]["test_kind"] == "custom"
    assert "+0.72*dose_H" in rec["contrasts"][0]["tests"]


def test_f_tests_name_their_contrasts():
    h = DesignHelper(_df())
    h.add_categorical("dose", coding="dummy", reference="C")
    h.add_contrast("H", factor="dose", level="H")
    h.add_contrast("L", factor="dose", level="L")
    h.add_ftest("any_dose", ["H", "L"])
    rec = h.describe()
    assert rec["ftests"] == [{"index": 1, "name": "any_dose", "contrasts": [1, 2],
                              "tests": "Any of: H, L"}]


def test_every_column_has_a_meaning():
    h = DesignHelper(_df())
    h.add_categorical("dose", coding="effect", reference="C")
    h.add_covariate("age")
    h.add_interaction("age", "dose")
    h.add_contrast("x", vector=list(np.eye(len(h.build_design_matrix()[1]))[1]))
    rec = h.describe()
    assert all(c["meaning"] and c["meaning"] != "Design column" for c in rec["columns"])
