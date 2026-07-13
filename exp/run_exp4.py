"""
Runner for Experiment 4 – CPCV Feasibility Audit.

Usage:
    python exp/run_exp4.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp4_cpcv_audit import run_audit


def main() -> None:
    print("=" * 60)
    print("Experiment 4: CPCV Feasibility Audit")
    print("=" * 60)

    audit_report = run_audit()

    # Print key findings
    print("\n" + "=" * 60)
    print("AUDIT FINDINGS")
    print("=" * 60)

    assessment = audit_report["assessment"]
    inventory = audit_report["inventory"]

    print(f"\nDecision:   {assessment['decision']}")
    print(f"\nConclusion:\n  {assessment['explanation']}")

    print(f"\nCPCV classes found in skfolio.model_selection:")
    cpcv_classes = inventory.get("cpcv_classes_found", [])
    if cpcv_classes:
        for cls in cpcv_classes:
            sig = inventory["cpcv_class_signatures"].get(cls, "N/A")
            print(f"  {cls}: {sig}")
    else:
        print("  (none)")

    print(f"\nRequired parameters: {assessment['required_params']}")
    print(f"Recovered parameters: {assessment['recovered_params']}")
    print(f"Missing parameters: {assessment['missing_params']}")

    if audit_report.get("implementation_plan"):
        print("\nImplementation Plan (recovered from official materials):")
        import json
        print(json.dumps(audit_report["implementation_plan"], indent=2))
    else:
        print(
            "\nNo implementation plan produced: "
            "CPCV is under-specified for strict paper reproduction."
        )

    print(f"\nFull audit report saved to: results/exp4_cpcv_audit_report.json")
    print("\nExperiment 4 completed.")


if __name__ == "__main__":
    main()
