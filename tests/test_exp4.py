"""
Tests for Experiment 4 – CPCV Feasibility Audit.

Verifies:
- Audit runs without error
- Decision is one of the two valid outcomes
- All required CPCV parameters are evaluated
- Evidence sources are documented
- No arbitrary parameter values are assumed
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp4_cpcv_audit import (
    REQUIRED_CPCV_PARAMS,
    assess_reproducibility,
    inspect_skfolio_docs_and_source,
    inspect_skfolio_model_selection,
    run_audit,
)


class TestInspectionFunctions:
    """Tests for the skfolio inspection utilities."""

    def test_inventory_has_required_keys(self):
        inventory = inspect_skfolio_model_selection()
        required_keys = [
            "skfolio_version",
            "module",
            "cpcv_classes_found",
            "cpcv_class_signatures",
        ]
        for key in required_keys:
            assert key in inventory, f"Inventory missing key: {key}"

    def test_inventory_cpcv_classes_is_list(self):
        inventory = inspect_skfolio_model_selection()
        assert isinstance(inventory["cpcv_classes_found"], list)

    def test_doc_findings_has_required_keys(self):
        findings = inspect_skfolio_docs_and_source()
        assert "docstring_mentions_cpcv" in findings
        assert "source_mentions_cpcv" in findings or "inspection_error" in findings

    def test_skfolio_version_recorded(self):
        inventory = inspect_skfolio_model_selection()
        assert inventory["skfolio_version"] == "0.6.0"


class TestRequiredParams:
    """Tests that all CPCV parameters are checked."""

    def test_required_params_list_has_four_items(self):
        assert len(REQUIRED_CPCV_PARAMS) == 4, (
            "Must check exactly 4 CPCV parameters: k, p, purge, embargo"
        )

    def test_required_params_contains_k_and_p(self):
        assert "n_folds_k" in REQUIRED_CPCV_PARAMS
        assert "n_test_folds_p" in REQUIRED_CPCV_PARAMS

    def test_required_params_contains_purge_and_embargo(self):
        assert "purge_window" in REQUIRED_CPCV_PARAMS
        assert "embargo_length" in REQUIRED_CPCV_PARAMS


class TestAssessmentDecision:
    """Tests for the strict reproducibility decision rule."""

    def test_assessment_has_required_fields(self):
        inventory = inspect_skfolio_model_selection()
        findings = inspect_skfolio_docs_and_source()
        assessment = assess_reproducibility(inventory, findings)

        required_keys = [
            "decision",
            "is_reproducible",
            "explanation",
            "required_params",
            "recovered_params",
            "missing_params",
            "paper_specifies_k_p_numerically",
            "paper_specifies_purge_numerically",
        ]
        for key in required_keys:
            assert key in assessment, f"Assessment missing key: {key}"

    def test_decision_is_one_of_two_valid_values(self):
        inventory = inspect_skfolio_model_selection()
        findings = inspect_skfolio_docs_and_source()
        assessment = assess_reproducibility(inventory, findings)

        valid_decisions = {
            "REPRODUCIBLE_WITH_RECOVERED_PARAMETERS",
            "UNDER_SPECIFIED_AND_NOT_IMPLEMENTED",
        }
        assert assessment["decision"] in valid_decisions, (
            f"Decision must be one of {valid_decisions}, "
            f"got '{assessment['decision']}'"
        )

    def test_paper_numeric_params_not_fabricated(self):
        """The paper does not provide numeric k, p, purge, embargo — must be False."""
        inventory = inspect_skfolio_model_selection()
        findings = inspect_skfolio_docs_and_source()
        assessment = assess_reproducibility(inventory, findings)

        # These must be False because the paper does not give numeric values
        assert assessment["paper_specifies_k_p_numerically"] is False, (
            "Paper does not specify numeric k and p values — must not be fabricated"
        )
        assert assessment["paper_specifies_purge_numerically"] is False, (
            "Paper does not specify numeric purge/embargo — must not be fabricated"
        )

    def test_under_specified_decision_for_skfolio_v060(self):
        """For skfolio v0.6.0, CPCV is expected to be under-specified."""
        inventory = inspect_skfolio_model_selection()
        findings = inspect_skfolio_docs_and_source()
        assessment = assess_reproducibility(inventory, findings)

        # The paper does not provide numeric parameter values, so decision
        # must be UNDER_SPECIFIED regardless of whether the class exists
        assert assessment["decision"] == "UNDER_SPECIFIED_AND_NOT_IMPLEMENTED", (
            "CPCV must be declared under-specified because the paper provides "
            "no numeric parameter values for k, p, purge, or embargo"
        )


class TestFullAuditRun:
    """Integration test: run_audit produces a valid report."""

    @pytest.fixture(scope="class")
    def audit_report(self):
        return run_audit()

    def test_audit_runs_without_error(self, audit_report):
        assert audit_report is not None

    def test_audit_report_has_decision(self, audit_report):
        assert "final_status" in audit_report
        assert audit_report["final_status"] in {
            "REPRODUCIBLE_WITH_RECOVERED_PARAMETERS",
            "UNDER_SPECIFIED_AND_NOT_IMPLEMENTED",
        }

    def test_audit_report_has_conclusion(self, audit_report):
        assert "conclusion" in audit_report
        assert isinstance(audit_report["conclusion"], str)
        assert len(audit_report["conclusion"]) > 10

    def test_audit_report_has_evidence_sources(self, audit_report):
        assert "assessment" in audit_report
        assert "evidence_sources" in audit_report["assessment"]
        assert len(audit_report["assessment"]["evidence_sources"]) > 0

    def test_implementation_plan_absent_for_underspecified(self, audit_report):
        """No implementation plan must be produced if under-specified."""
        if audit_report["final_status"] == "UNDER_SPECIFIED_AND_NOT_IMPLEMENTED":
            assert audit_report.get("implementation_plan") is None, (
                "No implementation plan must be produced when CPCV is under-specified"
            )

    def test_audit_report_file_written(self, audit_report, tmp_path):
        """Audit report JSON must have been written to the results directory."""
        results_dir = Path(__file__).parent.parent / "results"
        report_path = results_dir / "exp4_cpcv_audit_report.json"
        assert report_path.exists(), f"Audit report not found at {report_path}"
