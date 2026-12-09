"""Fail when the nightly consistency set did not run in full.

Usage: ``python check_nightly_junit.py <junit.xml>``. Each file in ``NIGHTLY_FILES`` must have
at least one test case in the junit report, and no test case of these files may be skipped. An
xfail counts as skipped; a file skipped at collection has no test case of its own and so is missing.
"""

import sys
import xml.etree.ElementTree as ET

NIGHTLY_FILES = (
    "test_cross_code_consistency",
    "test_element_balance_grid",
    "test_factsage_element_and_k_closure",
)


def main(path: str) -> int:
    """Print the count per nightly file and return 1 when a file is missing or a test skipped."""
    counts = dict.fromkeys(NIGHTLY_FILES, 0)
    skipped = []
    for case in ET.parse(path).iter("testcase"):
        parts = case.get("classname", "").split(".")
        stem = next((part for part in parts if part in counts), None)
        if stem is None:
            continue
        counts[stem] += 1
        if case.find("skipped") is not None:
            skipped.append(f"{stem}::{case.get('name')}")
    missing = [stem for stem, n in counts.items() if n == 0]
    print(f"nightly set: {counts}; skipped: {skipped or 'none'}; missing: {missing or 'none'}")
    return 1 if skipped or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
