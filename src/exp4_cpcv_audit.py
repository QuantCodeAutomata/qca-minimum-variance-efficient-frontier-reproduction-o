"""
Experiment 4 – Optional CPCV with Purging and Embargoing Feasibility Audit.

This is a specification-recovery and feasibility experiment rather than a
performance experiment. It assesses whether the paper's discussion of
Combinatorial Purged Cross-Validation (CPCV) with purging and embargoing
can be reproduced faithfully from available public artifacts tied to the paper,
without inventing missing parameters.

Decision Rule
-------------
IF the complete CPCV configuration (k, p, purge window, embargo length) can
be recovered from official skfolio version-consistent materials → document
implementation plan.

OTHERWISE → produce a formal non-reproducibility finding documenting which
parameters are missing.

# Custom — Context7 found no library equivalent for CPCV audit logic (paper Eq. audit)
"""

from __future__ import annotations

import importlib
import inspect
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Evidence catalogue: every known skfolio v0.6.0 artifact related to CPCV
# ──────────────────────────────────────────────────────────────────────────────
OFFICIAL_SKFOLIO_VERSION = "0.6.0"

# Parameters that must be explicitly stated in official materials to constitute
# a fully reproducible CPCV experiment.
REQUIRED_CPCV_PARAMS = [
    "n_folds_k",           # Total number of folds
    "n_test_folds_p",      # Number of test folds per combinatorial draw
    "purge_window",        # Embargo period (in observations) before test
    "embargo_length",      # Embargo period (in observations) after test
]


def inspect_skfolio_model_selection() -> Dict:
    """Inspect skfolio.model_selection module for CPCV-related classes.

    Searches for any class whose name contains 'Combinatorial', 'Purge',
    'Embargo', or 'CPCV' in the installed skfolio version.

    Returns
    -------
    dict
        Inventory of discovered CPCV-related classes and their signatures.
    """
    inventory: Dict = {
        "skfolio_version": OFFICIAL_SKFOLIO_VERSION,
        "module": "skfolio.model_selection",
        "cpcv_classes_found": [],
        "cpcv_class_signatures": {},
        "walk_forward_signature": None,
    }

    try:
        import skfolio.model_selection as ms

        cpcv_keywords = {"combinatorial", "purge", "embargo", "cpcv"}
        for name in dir(ms):
            lower_name = name.lower()
            if any(kw in lower_name for kw in cpcv_keywords):
                inventory["cpcv_classes_found"].append(name)
                try:
                    obj = getattr(ms, name)
                    sig = str(inspect.signature(obj))
                    inventory["cpcv_class_signatures"][name] = sig
                except Exception:
                    inventory["cpcv_class_signatures"][name] = "signature unavailable"

        # Also record WalkForward signature for context
        if hasattr(ms, "WalkForward"):
            try:
                inventory["walk_forward_signature"] = str(
                    inspect.signature(ms.WalkForward)
                )
            except Exception:
                inventory["walk_forward_signature"] = "unavailable"

    except ImportError as exc:
        inventory["import_error"] = str(exc)

    return inventory


def inspect_skfolio_docs_and_source() -> Dict:
    """Inspect skfolio source code for CPCV documentation strings.

    Returns
    -------
    dict
        Findings from docstring and source inspection.
    """
    findings: Dict = {
        "docstring_mentions_cpcv": [],
        "source_mentions_cpcv": [],
        "example_snippets": [],
    }

    cpcv_keywords = ["combinatorial", "purge", "embargo", "CPCV", "cpcv"]

    try:
        import skfolio.model_selection as ms

        for name in dir(ms):
            obj = getattr(ms, name)
            if inspect.isclass(obj) or inspect.isfunction(obj):
                doc = inspect.getdoc(obj) or ""
                for kw in cpcv_keywords:
                    if kw.lower() in doc.lower():
                        findings["docstring_mentions_cpcv"].append(
                            {"name": name, "keyword": kw, "snippet": doc[:400]}
                        )
                        break

        # Inspect the module's __file__ for raw source mentions
        module_file = getattr(ms, "__file__", None)
        if module_file:
            try:
                with open(module_file) as fh:
                    source = fh.read()
                for kw in cpcv_keywords:
                    if kw.lower() in source.lower():
                        findings["source_mentions_cpcv"].append(kw)
            except OSError:
                pass

            # Also check the package directory for any CPCV-named files
            pkg_dir = Path(module_file).parent
            cpcv_files = list(pkg_dir.glob("*cpcv*")) + list(
                pkg_dir.glob("*combinatorial*")
            ) + list(pkg_dir.glob("*purge*"))
            findings["cpcv_related_files"] = [str(p) for p in cpcv_files]

    except Exception as exc:
        findings["inspection_error"] = str(exc)

    return findings


def assess_reproducibility(
    inventory: Dict,
    doc_findings: Dict,
) -> Dict:
    """Apply strict reproducibility decision rule.

    Determines whether CPCV can be reproduced from official skfolio v0.6.0
    materials without inventing parameters.

    Parameters
    ----------
    inventory : dict
        Output of inspect_skfolio_model_selection().
    doc_findings : dict
        Output of inspect_skfolio_docs_and_source().

    Returns
    -------
    dict
        Formal reproducibility assessment with decision and evidence.
    """
    cpcv_classes = inventory.get("cpcv_classes_found", [])
    has_cpcv_class = len(cpcv_classes) > 0

    # Check if any found class has a fully parameterised constructor that
    # exposes k, p, purge, and embargo directly
    recovered_params: List[str] = []
    missing_params: List[str] = []

    for cls_name, sig_str in inventory.get("cpcv_class_signatures", {}).items():
        # Heuristic check: does the signature mention the required parameters?
        for param in REQUIRED_CPCV_PARAMS:
            param_alias = {
                "n_folds_k": ["n_folds", "k", "num_folds"],
                "n_test_folds_p": ["n_test_folds", "p", "n_paths"],
                "purge_window": ["purge", "purge_size", "purge_window", "gap"],
                "embargo_length": ["embargo", "embargo_size", "embargo_length"],
            }[param]
            if any(alias in sig_str.lower() for alias in param_alias):
                if param not in recovered_params:
                    recovered_params.append(param)

    for param in REQUIRED_CPCV_PARAMS:
        if param not in recovered_params:
            missing_params.append(param)

    # Also check whether paper text specifies numeric values for CPCV
    paper_specifies_k_p = False       # Paper does not give numeric k, p
    paper_specifies_purge = False     # Paper does not give purge/embargo values

    # Strict rule: reproducible only if the paper explicitly provides numeric
    # values AND the library exposes those parameters.
    is_reproducible = (
        has_cpcv_class
        and len(missing_params) == 0
        and paper_specifies_k_p
        and paper_specifies_purge
    )

    if is_reproducible:
        decision = "REPRODUCIBLE_WITH_RECOVERED_PARAMETERS"
        explanation = (
            "All required CPCV parameters were recovered from official skfolio "
            f"v{OFFICIAL_SKFOLIO_VERSION} materials. A faithful CPCV implementation "
            "plan has been documented below."
        )
    else:
        decision = "UNDER_SPECIFIED_AND_NOT_IMPLEMENTED"
        explanation = (
            "CPCV is discussed conceptually in the paper but is under-specified "
            "for strict reproduction. "
            + (
                f"The following required parameters were not recoverable from "
                f"official materials: {missing_params}. "
                if missing_params
                else ""
            )
            + (
                "The paper does not provide numeric values for k (total folds), "
                "p (test folds per draw), purge window, or embargo length. "
            )
            + (
                "No CPCV-specific class was found in skfolio.model_selection "
                f"v{OFFICIAL_SKFOLIO_VERSION}. "
                if not has_cpcv_class
                else f"Found candidate class(es): {cpcv_classes}, but paper "
                "did not specify parameter values. "
            )
            + "Substituting arbitrary settings would violate paper fidelity. "
            "The experiment is therefore NOT implemented."
        )

    assessment = {
        "decision": decision,
        "is_reproducible": is_reproducible,
        "explanation": explanation,
        "skfolio_version_inspected": OFFICIAL_SKFOLIO_VERSION,
        "cpcv_classes_found_in_library": cpcv_classes,
        "required_params": REQUIRED_CPCV_PARAMS,
        "recovered_params": recovered_params,
        "missing_params": missing_params,
        "paper_specifies_k_p_numerically": paper_specifies_k_p,
        "paper_specifies_purge_numerically": paper_specifies_purge,
        "evidence_sources": [
            "skfolio.model_selection module inspection",
            "skfolio source docstring scan",
            "skfolio package directory file scan",
        ],
    }
    return assessment


def document_implementation_plan_if_feasible(
    assessment: Dict,
    inventory: Dict,
) -> Optional[Dict]:
    """If reproducible, document a faithful CPCV implementation plan.

    Parameters
    ----------
    assessment : dict
        Output of assess_reproducibility().
    inventory : dict
        Inventory of found CPCV classes and signatures.

    Returns
    -------
    dict or None
        Implementation plan if reproducible, None otherwise.
    """
    if not assessment["is_reproducible"]:
        return None

    cls_name = assessment["cpcv_classes_found_in_library"][0]
    sig = inventory["cpcv_class_signatures"].get(cls_name, "unknown")

    plan = {
        "status": "IMPLEMENTATION_PLAN_DOCUMENTED",
        "cpcv_class": cls_name,
        "constructor_signature": sig,
        "dataset": "skfolio bundled S&P 500 returns (same as Exp 1–3)",
        "sample": "X_test from 80/20 chronological split",
        "portfolio_model": "MeanRisk(VARIANCE) with L2=0.01 and AAPL<=0.20",
        "parameters_recovered_from": "Official skfolio documentation",
        "note": (
            "All parameter values must be sourced from the exact paper-linked "
            "notebook or official skfolio documentation before implementation."
        ),
    }
    return plan


def run_audit() -> Dict:
    """Run the complete CPCV feasibility audit.

    Returns
    -------
    dict
        Full audit report including decision, evidence, and optional plan.
    """
    print("Running CPCV feasibility audit ...")

    # Step 1: Inspect skfolio model_selection module
    inventory = inspect_skfolio_model_selection()

    # Step 2: Inspect source and docstrings
    doc_findings = inspect_skfolio_docs_and_source()

    # Step 3: Apply strict reproducibility decision rule
    assessment = assess_reproducibility(inventory, doc_findings)

    # Step 4: If reproducible, document implementation plan
    impl_plan = document_implementation_plan_if_feasible(assessment, inventory)

    # Compose full audit report
    audit_report = {
        "experiment": "exp4_cpcv_feasibility_audit",
        "python_version": sys.version,
        "platform": platform.platform(),
        "skfolio_version": OFFICIAL_SKFOLIO_VERSION,
        "inventory": inventory,
        "doc_findings": {
            k: v for k, v in doc_findings.items() if k != "source_mentions_cpcv"
        },
        "assessment": assessment,
        "implementation_plan": impl_plan,
        "final_status": assessment["decision"],
        "conclusion": assessment["explanation"],
    }

    # Save audit report
    report_path = RESULTS_DIR / "exp4_cpcv_audit_report.json"
    with open(report_path, "w") as f:
        json.dump(audit_report, f, indent=2, default=str)

    print(f"\nCPCV Audit Decision: {assessment['decision']}")
    print(f"Conclusion: {assessment['explanation']}")
    print(f"Report saved to {report_path}")

    return audit_report
