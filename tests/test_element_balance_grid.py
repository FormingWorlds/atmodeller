"""Elemental mass-balance consistency tests over the 75-case parameter grid.

Verifies stoichiometric species-to-element mass recovery across gas, dissolved
melt, and condensate phases against the input elemental inventory over the
60-point buffered grid (5 fO2 x 4 T x 3 inventories), the 12-point
authoritative-oxygen grid (4 T x 3 inventories), 2 volatile-inventory
configurations using elemental budgets from PROTEUS reference inputs at
T = 2000 K, and a 5-noble-gas complement configuration.

Scope: the melt is checked for element balance only (no cross-code solubility
comparison); gas-phase cross-code consistency is checked in
test_cross_code_consistency.py.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from molmass import Formula

from atmodeller import (
    ChemicalSpecies,
    EquilibriumModel,
    Parameters,
    ReservoirSpecies,
    SolverParameters,
)
from atmodeller.phases import PurePhase
from atmodeller.solubility import get_solubility_models
from atmodeller.state import Planet
from atmodeller.thermodata import IronWustiteBuffer

pytestmark = [
    pytest.mark.integration,
    pytest.mark.nightly,
    pytest.mark.skipif(
        os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("CHEM_CROSS_CODE_REQUIRED") != "1",
        reason="Nightly consistency suite; on GitHub Actions it runs only in the nightly workflow",
    ),
]

ATMODELLER_SPECIES_STOICH: dict[str, dict[str, int]] = {
    "H2O": {"H": 2, "O": 1},
    "H2": {"H": 2},
    "O2": {"O": 2},
    "CO2": {"C": 1, "O": 2},
    "CO": {"C": 1, "O": 1},
    "CH4": {"C": 1, "H": 4},
    "N2": {"N": 2},
    "H3N": {"N": 1, "H": 3},
    "S2": {"S": 2},
    "O2S": {"S": 1, "O": 2},
    "H2S": {"H": 2, "S": 1},
    "He": {"He": 1},
    "Ne": {"Ne": 1},
    "Ar": {"Ar": 1},
    "Kr": {"Kr": 1},
    "Xe": {"Xe": 1},
    "C": {"C": 1},
}

# Gas species and the solubility law of their dissolved form (None: not soluble).
SOLUBILITY: dict[str, str | None] = {
    "H2O": "H2O_peridotite_sossi23",
    "H2": "H2_basalt_hirschmann12",
    "O2": None,
    "CO2": "CO2_basalt_dixon95",
    "CO": "CO_basalt_yoshioka19",
    "CH4": "CH4_basalt_ardia13",
    "N2": "N2_basalt_dasgupta22",
    "H3N": None,
    "S2": "S2_sulfide_basalt_boulliung23",
    "O2S": None,
    "H2S": None,
}
NOBLE_GASES: tuple[str, ...] = ("He", "Ne", "Ar", "Kr", "Xe")

# Solver relative residual limit matching SolverParameters.atol = 1.0e-6.
SOLVER_RESIDUAL_TOL = 1.0e-6


def _species(gases: tuple[str, ...]) -> dict:
    """Gas, dissolved and condensed species for :meth:`Planet.from_species`."""
    sol_models = get_solubility_models()
    laws = {**SOLUBILITY, **{ng: f"{ng}_basalt_jambon86" for ng in NOBLE_GASES}}
    return {
        "gas_species": tuple(ChemicalSpecies.create_gas(sp) for sp in gases),
        "silicate_melt_species": tuple(
            ReservoirSpecies.create_dissolved(sp, solubility=sol_models[laws[sp]])
            for sp in gases
            if laws[sp] is not None
        ),
        "condensates": (PurePhase.from_formula("C"),),
    }


def _species_mass_kg(out_dict: dict, idx: int) -> dict[str, dict[str, float]]:
    """Mass [kg] of each species of model ``idx`` in the gas, the melt and the condensate."""
    table = {"gas": {}, "liq": {}, "cond": {}}
    for name, mass in out_dict["gas"]["species"]["mass"].items():
        table["gas"][name.removesuffix("_g")] = float(np.ravel(mass)[idx])
    melt = out_dict.get("silicate_melt", {}).get("species", {}).get("mass", {})
    for name, mass in melt.items():
        table["liq"][name.removesuffix("_d")] = float(np.ravel(mass)[idx])
    for phase, data in out_dict.items():
        if phase.endswith("_cd"):
            for name, mass in data["species"]["mass"].items():
                table["cond"][name.removesuffix("_cd")] = float(np.ravel(mass)[idx])
    return table


def _reconstruct_atmodeller_element_masses(
    out_dict: dict,
    elements: tuple[str, ...],
    batch_idx: int = 0,
) -> dict[str, dict[str, float]]:
    """Reconstruct per-element gas, melt, and condensate masses [kg] from species outputs."""
    species_kg = _species_mass_kg(out_dict, batch_idx)
    res: dict[str, dict[str, float]] = {
        el: {"gas_kg": 0.0, "liq_kg": 0.0, "cond_kg": 0.0, "total_kg": 0.0} for el in elements
    }
    for reservoir, key in (("gas", "gas_kg"), ("liq", "liq_kg"), ("cond", "cond_kg")):
        for sp, sp_kg in species_kg[reservoir].items():
            stoich = ATMODELLER_SPECIES_STOICH[sp]
            m_sp = sum(n * Formula(el).mass * 1e-3 for el, n in stoich.items())
            for el, n_atom in stoich.items():
                if el in res:
                    res[el][key] += sp_kg * n_atom * Formula(el).mass * 1e-3 / m_sp
    for el in elements:
        res[el]["total_kg"] = res[el]["gas_kg"] + res[el]["liq_kg"] + res[el]["cond_kg"]
    return res


def _build_grid_cases() -> list[dict]:
    """Build the 75-case parameter grid (60 buffered + 12 authoritative O + 3 reference-budget/noble)."""
    mass_ocean = 1.55e20
    m_earth = 5.972e24
    r_earth = 6.335439e6
    cmf = 0.325
    m_mantle_default = (1.0 - cmf) * m_earth

    m_h2 = 0.00201588
    m_o = 0.015999
    m_c = 0.012011
    m_s = 0.032065

    inventories: dict[str, dict[str, float]] = {}
    for label, scale in (("low", 0.1), ("default", 1.0), ("high", 10.0)):
        h_kg = scale * mass_ocean
        c_kg = 1.0 * h_kg
        n_kg = 0.5 * h_kg
        s_kg = 1.0 * h_kg
        o_stoich_kg = h_kg * (m_o / m_h2) + c_kg * (2.0 * m_o / m_c) + s_kg * (2.0 * m_o / m_s)
        inventories[label] = {
            "H": h_kg,
            "C": c_kg,
            "N": n_kg,
            "S": s_kg,
            "O": o_stoich_kg,
        }

    fo2_grid = (-4.0, -2.0, 0.0, 2.0, 4.0)
    t_grid = (1500.0, 2000.0, 2500.0, 3000.0)
    inv_labels = ("low", "default", "high")

    cases: list[dict] = []
    for inv_label in inv_labels:
        inv = inventories[inv_label]
        for t_k in t_grid:
            for fo2 in fo2_grid:
                cases.append(
                    {
                        "case_id": f"buffered_{inv_label}_T{int(t_k)}_IW{fo2:+.0f}",
                        "mode": "buffered",
                        "T_K": t_k,
                        "fO2_shift_IW": fo2,
                        "M_planet": m_earth,
                        "R_int": r_earth,
                        "Phi_global": 1.0,
                        "targets": {k: inv[k] for k in ("H", "C", "N", "S")},
                    }
                )
    for inv_label in inv_labels:
        inv = inventories[inv_label]
        for t_k in t_grid:
            cases.append(
                {
                    "case_id": f"authO_{inv_label}_T{int(t_k)}",
                    "mode": "authoritative_O",
                    "T_K": t_k,
                    "fO2_shift_IW": 2.0,
                    "M_planet": m_earth,
                    "R_int": r_earth,
                    "Phi_global": 1.0,
                    "targets": {k: inv[k] for k in ("H", "C", "N", "S", "O")},
                }
            )
    # Volatile budgets and fO2_shift_IW from PROTEUS reference inputs evaluated at T = 2000 K.
    cases.append(
        {
            "case_id": "budget_tutorial_earth_T2000_IW+2",
            "mode": "buffered",
            "T_K": 2000.0,
            "fO2_shift_IW": 2.0,
            "M_planet": m_earth,
            "R_int": r_earth,
            "Phi_global": 1.0,
            "targets": {"H": 4.7e20, "C": 2.73e20, "N": 0.0, "S": 0.0},
        }
    )
    cases.append(
        {
            "case_id": "budget_cmb_singleimpact_T2000_IW+1",
            "mode": "buffered",
            "T_K": 2000.0,
            "fO2_shift_IW": 1.0,
            "M_planet": 0.5 * m_earth,
            "R_int": (0.5 ** (1.0 / 3.0)) * r_earth,
            "Phi_global": 1.0,
            "targets": {"H": 2.4e20, "C": 1.4e20, "N": 4.0e18, "S": 1.0e20},
        }
    )
    noble_mass = 1.0e-6 * m_mantle_default
    noble_targets = {k: inventories["default"][k] for k in ("H", "C", "N", "S")}
    for ng in ("He", "Ne", "Ar", "Kr", "Xe"):
        noble_targets[ng] = noble_mass
    cases.append(
        {
            "case_id": "budget_noble_gas_complement_T2000_IW+2",
            "mode": "buffered_noble",
            "T_K": 2000.0,
            "fO2_shift_IW": 2.0,
            "M_planet": m_earth,
            "R_int": r_earth,
            "Phi_global": 1.0,
            "targets": noble_targets,
        }
    )
    return cases


def _solve_group(
    gases: tuple[str, ...],
    group_cases: list[dict],
    checked_elements: tuple[str, ...],
    authoritative_o: bool,
    solver_params: SolverParameters,
) -> dict:
    """Solve a homogeneous batch of grid cases and return ``Output.to_dict``."""
    n_batch = len(group_cases)
    planet = Planet.from_species(
        **_species(gases),
        planet_mass=np.array([c["M_planet"] for c in group_cases], dtype=float),
        core_mass_fraction=np.full(n_batch, 0.325, dtype=float),
        mantle_melt_fraction=np.array([c["Phi_global"] for c in group_cases], dtype=float),
        surface_radius=np.array([c["R_int"] for c in group_cases], dtype=float),
        temperature=np.array([c["T_K"] for c in group_cases], dtype=float),
    )
    activity = (
        None
        if authoritative_o
        else {
            "O2_g": IronWustiteBuffer(
                np.array([c["fO2_shift_IW"] for c in group_cases], dtype=float)
            )
        }
    )
    mass_constraints = {
        el: np.array([c["targets"][el] for c in group_cases], dtype=float)
        for el in checked_elements
    }
    model = EquilibriumModel(
        Parameters(
            planet,
            activity_constraints=activity,
            mass_constraints=mass_constraints,
            solver_parameters=solver_params,
        )
    )
    output = model.solve_with_default()
    success = np.asarray(output.checked_solution.success, dtype=bool)
    assert np.all(success), (
        f"Solver failed on {[group_cases[i]['case_id'] for i in np.where(~success)[0]]}"
    )
    return output.to_dict()


def _assert_group_balance(
    out_dict: dict,
    group_cases: list[dict],
    checked_elements: tuple[str, ...],
    authoritative_o: bool,
) -> tuple[bool, bool]:
    """Assert per-element mass balance of each case; report whether melt and condensate hold mass."""
    reconstruct_elems = checked_elements if authoritative_o else checked_elements + ("O",)
    saw_liq = False
    saw_cond = False

    for idx, case in enumerate(group_cases):
        case_id = case["case_id"]
        rec = _reconstruct_atmodeller_element_masses(out_dict, reconstruct_elems, batch_idx=idx)
        if not authoritative_o:
            assert math.isfinite(rec["O"]["total_kg"]), f"{case_id}: O total_kg not finite"
            assert rec["O"]["total_kg"] > 0.0, f"{case_id}: O total_kg <= 0"
        for el in checked_elements:
            t_kg = float(case["targets"][el])
            rec_tot = rec[el]["total_kg"]
            if rec[el]["liq_kg"] > 1.0e-6 * rec_tot:
                saw_liq = True
            if rec[el]["cond_kg"] > 1.0e-6 * rec_tot:
                saw_cond = True
            abs_err = abs(rec_tot - t_kg)
            solver_tol_kg = SOLVER_RESIDUAL_TOL * t_kg
            assert abs_err <= solver_tol_kg, (
                f"{case_id} {el}: |recovered - target| = {abs_err!r} > solver tol {solver_tol_kg!r}"
            )
    return saw_liq, saw_cond


def _solve_and_assert_group(
    gases: tuple[str, ...],
    group_cases: list[dict],
    checked_elements: tuple[str, ...],
    authoritative_o: bool,
    solver_params: SolverParameters,
) -> tuple[bool, bool]:
    """Solve a homogeneous batch of grid cases and assert per-element mass balance."""
    out_dict = _solve_group(gases, group_cases, checked_elements, authoritative_o, solver_params)
    return _assert_group_balance(out_dict, group_cases, checked_elements, authoritative_o)


BASE_GASES: tuple[str, ...] = tuple(SOLUBILITY)


def test_hco_gases_are_the_base_gases_of_h_c_o_only():
    """The H-C-O configuration solves every base gas that holds no element other than H, C, O."""
    hco_only = {sp for sp in BASE_GASES if set(ATMODELLER_SPECIES_STOICH[sp]) <= {"H", "C", "O"}}
    assert set(HCO_GASES) == hco_only


def test_element_balance_across_75_case_grid():
    """Verify species-reconstructed elemental mass conservation across all 75 grid cases."""
    cases = _build_grid_cases()
    assert len(cases) == 75

    hco_gases = BASE_GASES[:6]
    noble_gases = BASE_GASES + NOBLE_GASES
    solver_params = SolverParameters(atol=1.0e-6, rtol=1.0e-4, max_steps=1024, max_starts=10)

    buf_4el_cases = [
        c
        for c in cases
        if c["mode"] == "buffered" and not c["case_id"].startswith("budget_tutorial_earth")
    ]
    autho_cases = [c for c in cases if c["mode"] == "authoritative_O"]
    hco_cases = [c for c in cases if c["case_id"].startswith("budget_tutorial_earth")]
    noble_cases = [c for c in cases if c["mode"] == "buffered_noble"]

    assert len(buf_4el_cases) + len(autho_cases) + len(hco_cases) + len(noble_cases) == 75

    liq_b, cond_b = _solve_and_assert_group(
        BASE_GASES, buf_4el_cases, ("H", "C", "N", "S"), False, solver_params
    )
    liq_a, cond_a = _solve_and_assert_group(
        BASE_GASES, autho_cases, ("H", "C", "N", "S", "O"), True, solver_params
    )
    liq_h, cond_h = _solve_and_assert_group(hco_gases, hco_cases, ("H", "C"), False, solver_params)
    liq_n, cond_n = _solve_and_assert_group(
        noble_gases,
        noble_cases,
        ("H", "C", "N", "S", "He", "Ne", "Ar", "Kr", "Xe"),
        False,
        solver_params,
    )
    assert any((liq_b, liq_a, liq_h, liq_n)), "Dissolved melt branch was never exercised"
    assert any((cond_b, cond_a, cond_h, cond_n)), "Graphite condensate branch was never exercised"


def test_element_tables_and_residual_against_stoichiometry():
    """Verify atmodeller's element tables per reservoir and the solve residual against stoichiometry.

    The element moles that atmodeller reports for gas plus condensate and for the melt must equal
    the sum over its species of moles times stoichiometry, and their total must close on the target.
    """
    planet = Planet.from_species(
        **_species(BASE_GASES),
        planet_mass=5.972e24,
        core_mass_fraction=0.325,
        mantle_melt_fraction=1.0,
        surface_radius=6.335439e6,
        temperature=2000.0,
    )
    targets = {"H": 1.55e20, "C": 1.55e20, "N": 7.75e19, "S": 1.55e20}
    model = EquilibriumModel(
        Parameters(
            planet,
            activity_constraints={"O2_g": IronWustiteBuffer(-2.0)},
            mass_constraints=targets,
            solver_parameters=SolverParameters(atol=1.0e-6, rtol=1.0e-4, max_steps=1024),
        )
    )
    output = model.solve_with_default()
    assert bool(np.squeeze(output.checked_solution.success))
    assert np.all(np.asarray(output.checked_solution.residual) <= SOLVER_RESIDUAL_TOL)
    out_dict = output.to_dict()

    def moles(table: dict, key: str) -> float:
        return float(np.ravel(table[key])[0]) if key in table else 0.0

    condensed = [p for p in out_dict if p.endswith("_cd")]
    assert condensed, "graphite is not in the output"
    species_moles = {
        "gas_cond": [
            (k.removesuffix("_g"), moles(out_dict["gas"]["species"]["number_moles"], k))
            for k in out_dict["gas"]["species"]["number_moles"]
        ]
        + [
            (k.removesuffix("_cd"), moles(out_dict[p]["species"]["number_moles"], k))
            for p in condensed
            for k in out_dict[p]["species"]["number_moles"]
        ],
        "melt": [
            (k.removesuffix("_d"), moles(out_dict["silicate_melt"]["species"]["number_moles"], k))
            for k in out_dict["silicate_melt"]["species"]["number_moles"]
        ],
    }
    for el in ("H", "C", "N", "S", "O"):
        expected = {
            reservoir: sum(n * ATMODELLER_SPECIES_STOICH[sp].get(el, 0) for sp, n in rows)
            for reservoir, rows in species_moles.items()
        }
        el_gas_cond = moles(out_dict["gas"]["elements"]["number_moles"], el) + sum(
            moles(out_dict[p]["elements"]["number_moles"], el) for p in condensed
        )
        el_melt = moles(out_dict["silicate_melt"]["elements"]["number_moles"], el)
        assert el_gas_cond > 0.0 and el_melt > 0.0, f"{el}: empty reservoir"
        assert el_gas_cond == pytest.approx(expected["gas_cond"], rel=1.0e-12, abs=0.0), (
            f"gas+cond moles mismatch for {el}"
        )
        assert el_melt == pytest.approx(expected["melt"], rel=1.0e-12, abs=0.0), (
            f"melt moles mismatch for {el}"
        )
        if el in targets:
            total = el_gas_cond + el_melt
            rel_err = abs(total / (targets[el] / (Formula(el).mass * 1e-3)) - 1.0)
            assert rel_err <= SOLVER_RESIDUAL_TOL, f"{el} relative closure error {rel_err}"
