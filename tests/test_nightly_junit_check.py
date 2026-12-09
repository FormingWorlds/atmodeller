"""Tests for the junit check that the nightly workflow runs after the test suite."""

import ast
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "check_nightly_junit.py"
CROSS, GRID, FACTSAGE = (
    "test_cross_code_consistency",
    "test_element_balance_grid",
    "test_factsage_element_and_k_closure",
)
SKIP = '<skipped type="pytest.skip" message="x" />'
CHECK = runpy.run_path(str(SCRIPT))


def _case(classname, name="test_x", body=""):
    return f'<testcase classname="{classname}" name="{name}">{body}</testcase>'


def _junit(*cases):
    return f'<testsuites><testsuite name="pytest">{"".join(cases)}</testsuite></testsuites>'


FULL = (_case(f"tests.{CROSS}"), _case(f"tests.{GRID}"), _case(f"tests.{FACTSAGE}"))


@pytest.mark.parametrize(
    ("cases", "expected"),
    [
        pytest.param(FULL, 0, id="all-files-ran"),
        pytest.param((*FULL, _case("tests.test_other", body=SKIP)), 0, id="skip-outside-set"),
        pytest.param((*FULL[:2], _case(f"tests.{FACTSAGE}", body=SKIP)), 1, id="runtime-skip"),
        pytest.param(
            (
                _case("", name=f"tests.{CROSS}", body='<skipped message="collection skipped" />'),
                *FULL[1:],
            ),
            1,
            id="collection-skip",
        ),
        pytest.param((*FULL, _case(f"tests.{GRID}.TestK", body=SKIP)), 1, id="skip-in-class"),
        pytest.param(
            (*FULL, _case(f"tests.{GRID}", body='<skipped type="pytest.xfail" />')), 1, id="xfail"
        ),
        pytest.param(FULL[1:], 1, id="file-missing"),
        pytest.param((), 1, id="empty"),
    ],
)
def test_check_fails_when_the_nightly_set_did_not_run_in_full(tmp_path, cases, expected):
    junit = tmp_path / "nightly-junit.xml"
    junit.write_text(_junit(*cases), encoding="utf-8")
    assert CHECK["main"](str(junit)) == expected


def _marks_nightly(source):
    """Whether a module-level ``pytestmark`` statement of ``source`` carries the nightly mark."""
    for node in ast.parse(source).body:
        targets = getattr(node, "targets", [getattr(node, "target", None)])
        value = getattr(node, "value", None)
        if any(getattr(t, "id", None) == "pytestmark" for t in targets) and value is not None:
            if "pytest.mark.nightly" in ast.unparse(value):
                return True
    return False


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("pytestmark = [pytest.mark.integration, pytest.mark.nightly]", True),
        ("pytestmark = pytest.mark.nightly", True),
        ("pytestmark: list = [pytest.mark.nightly]", True),
        ("pytestmark = []\npytestmark += [pytest.mark.nightly]", True),
        ("pytestmark: list", False),
        ("pytestmark = [pytest.mark.integration]\nnightly = pytest.mark.nightly", False),
    ],
)
def test_marks_nightly_reads_each_form_of_pytestmark(source, expected):
    assert _marks_nightly(source) is expected


def test_nightly_files_are_the_test_files_marked_nightly():
    marked = {
        path.stem
        for path in (ROOT / "tests").rglob("test_*.py")
        if _marks_nightly(path.read_text(encoding="utf-8"))
    }
    assert marked == {CROSS, GRID, FACTSAGE}
    assert set(CHECK["NIGHTLY_FILES"]) == marked
