"""A rank-deficient design must be refused where it is written, not at fit time.

If two factors encode the same partition of subjects, the GLM has no unique
solution. randomise/FEAT will either fail or return something uninterpretable,
long after the design was specified. These tests pin the check that catches it,
and pin the diagnostic quality -- "rank deficient" alone leaves the user to find
the collision themselves.
"""
import logging

import numpy as np
import pandas as pd
import pytest

from neuroaider.design_helper import DesignHelper


def _write(tmp_path, rows, name="participants.tsv"):
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


@pytest.fixture
def nested_design(tmp_path):
    """`batch` is nested inside `group`: C is the only control batch, so group is
    a deterministic function of batch. This is the cuprizone study's shape."""
    rows = []
    for i in range(10):
        rows.append(dict(participant_id=f"sub-{i}C", group="control", batch="C"))
    for b in ["X", "Y", "Z"]:
        for i in range(8):
            rows.append(dict(participant_id=f"sub-{i}{b}", group="treated", batch=b))
    return _write(tmp_path, rows)


@pytest.fixture
def crossed_design(tmp_path):
    """`batch` crosses `group`: every batch contains both groups. Estimable."""
    rows = []
    for b in ["A", "B"]:
        for g in ["control", "treated"]:
            for i in range(6):
                rows.append(dict(participant_id=f"sub-{b}{g}{i}", group=g, batch=b))
    return _write(tmp_path, rows)


class TestRefusesUnestimableDesigns:
    def test_nested_factors_raise(self, nested_design):
        h = DesignHelper(nested_design)
        h.add_categorical("group", coding="dummy", reference="control")
        h.add_categorical("batch", coding="dummy", reference="C")
        with pytest.raises(ValueError, match="rank deficient"):
            h.build_design_matrix()

    def test_error_names_the_redundant_column(self, nested_design):
        h = DesignHelper(nested_design)
        h.add_categorical("group", coding="dummy", reference="control")
        h.add_categorical("batch", coding="dummy", reference="C")
        with pytest.raises(ValueError) as e:
            h.build_design_matrix()
        msg = str(e.value)
        assert "redundant columns" in msg
        assert "independent columns" in msg
        assert any(c in msg for c in ["batch_X", "batch_Y", "batch_Z"])

    def test_error_reports_the_exact_relation(self, nested_design):
        h = DesignHelper(nested_design)
        h.add_categorical("group", coding="dummy", reference="control")
        h.add_categorical("batch", coding="dummy", reference="C")
        with pytest.raises(ValueError) as e:
            h.build_design_matrix()
        assert "exact relation" in str(e.value), (
            "naming the columns is not enough -- the user needs the dependency")

    def test_duplicated_covariate_is_caught(self, tmp_path):
        rows = [dict(participant_id=f"s{i}", age=float(i), age_copy=float(i))
                for i in range(12)]
        h = DesignHelper(_write(tmp_path, rows))
        h.add_covariate("age", mean_center=False)
        h.add_covariate("age_copy", mean_center=False)
        with pytest.raises(ValueError, match="rank deficient"):
            h.build_design_matrix()


class TestAcceptsEstimableDesigns:
    def test_crossed_factors_build(self, crossed_design):
        h = DesignHelper(crossed_design)
        h.add_categorical("group", coding="dummy", reference="control")
        h.add_categorical("batch", coding="dummy", reference="A")
        X, names = h.build_design_matrix()
        assert np.linalg.matrix_rank(X) == X.shape[1]
        assert h.design_rank == X.shape[1]

    def test_single_factor_builds(self, nested_design):
        h = DesignHelper(nested_design)
        h.add_categorical("group", coding="dummy", reference="control")
        X, names = h.build_design_matrix()
        assert X.shape[1] == 2 and h.design_rank == 2

    def test_effect_coding_also_checked(self, crossed_design):
        h = DesignHelper(crossed_design)
        h.add_categorical("group", coding="effect")
        X, _ = h.build_design_matrix()
        assert h.design_rank == X.shape[1]


class TestEscapeHatch:
    def test_opt_in_downgrades_to_warning(self, nested_design, caplog):
        h = DesignHelper(nested_design)
        h.allow_rank_deficient = True
        h.add_categorical("group", coding="dummy", reference="control")
        h.add_categorical("batch", coding="dummy", reference="C")
        with caplog.at_level(logging.WARNING):
            X, _ = h.build_design_matrix()
        assert X.shape[1] == 5
        assert h.design_rank == 4
        assert "rank deficient" in caplog.text

    def test_default_is_to_raise(self, nested_design):
        h = DesignHelper(nested_design)
        assert not getattr(h, "allow_rank_deficient", False)
