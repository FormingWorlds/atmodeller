"""FactSage and FastChem benchmark formulation, element-balance, and K_p closure tests.

Verifies that across all 12 FactSage (Gibbs energy minimisation) and FastChem
(law of mass action) benchmark states in ``test_CHO.py`` and
``test_condensates.py``, ``atmodeller`` simultaneously:

1. Matches the FactSage and FastChem reference gas partial pressures, condensate
   activities, and condensate total masses within a flat ``0.05 dex``
   (``|log10(actual) - log10(target)| <= TOLERANCE``; note that
   (test_graphite_water_stable, FactSage, mass_C_graphite) measures +0.049897 dex, 1.03e-4 dex
   below this tolerance, and is also pinned at +0.049912 +- 0.002 dex: window [0.047912, 0.05])
   for all species except 2
   documented FactSage polynomial-amplified entries in ``RECORDED_SPECIES_OFFSETS_DEX``
   (checked within ``+-0.005 dex`` of their measured offset):
   - ``(test_CHO_oxidised, FactSage, CH4_g) = +0.093050 dex``: trace ``CH4_g``
     (``1.29e-3`` bar at ``1400 K``, ``IW+2``), where ``p_CH4 = K p_CO2 p_H2^2 / p_O2``
     adds the ``CO2`` (``-0.007``), twice the ``H2`` (``+0.018``) and minus the ``O2``
     (``-0.042 dex``) offsets, ``+0.070 dex`` in total, to a ``+0.023 dex`` difference in ``K``.
   - ``(test_water_stable, FactSage, O2_g) = -0.094449 dex``: trace ``O2_g``
     (``5.6433e-58`` bar at ``411.75 K``, liquid-water equilibrium), where
     ``p_O2 = (K_H2O * a_H2O_l / p_H2)^2`` squares the ``~0.047 dex`` low-temperature
     liquid-water/vapour Gibbs polynomial difference.
2. Conserves elemental mass summed from solved gas, condensate, and dissolved
   melt species moles against the input mass constraints to ``SolverParameters.atol``
   (``1.0e-6``).
3. Satisfies internal reaction-quotient mass-action equilibrium closure
   ``|reaction_matrix @ log_activity - log_Kp| <= 1.0e-6`` and internal
   Gibbs-to-Kp consistency ``log_Kp == -reaction_matrix @ (G^0 / RT)``, which
   holds by construction in ``ReactionNetwork.log_Kp``
   (these two checks verify internal solver and matrix consistency; the
   independent equilibrium-constant check is the comparison with CALLIOPE in
   ``test_cross_code_consistency.py``).
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pytest
from molmass import Formula

from atmodeller import ChemicalSpecies, EquilibriumModel, Parameters, SolverParameters
from atmodeller.jax_utils import as_j64
from atmodeller.phases import PurePhase
from atmodeller.sci_utils import earth
from atmodeller.state import Planet, ThermodynamicState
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

SPECIES_STOICH: dict[str, dict[str, int]] = {
    "H2_g": {"H": 2},
    "H2O_g": {"H": 2, "O": 1},
    "H2O_l": {"H": 2, "O": 1},
    "CO_g": {"C": 1, "O": 1},
    "CO2_g": {"C": 1, "O": 2},
    "CH4_g": {"C": 1, "H": 4},
    "O2_g": {"O": 2},
    "C_graphite": {"C": 1},
    "N2_g": {"N": 2},
    "CHN_g": {"C": 1, "H": 1, "N": 1},
    "H_g": {"H": 1},
}

# Flat 0.05 dex absolute log10 bound. Upstream compares log10 values with rtol=atol=0.05, a bound
# that grows with |log10 value|, so this bound is stricter for every value away from 1.
TOLERANCE: float = 5.0e-2
RECORDED_OFFSET_MARGIN_DEX: float = 0.005

# Measured log10(actual / target) [dex] for the 2 documented FactSage polynomial-amplified entries,
# asserted within +-RECORDED_OFFSET_MARGIN_DEX (0.005 dex).
RECORDED_SPECIES_OFFSETS_DEX: dict[tuple[str, str, str], float] = {
    ("test_CHO_oxidised", "FactSage", "CH4_g"): 0.093050,
    ("test_water_stable", "FactSage", "O2_g"): -0.094449,
}


def _target_element_masses_from_input(mass_constraints: dict[str, Any]) -> dict[str, float]:
    """Convert input mass_constraints (elemental or molecular keys) to per-element mass [kg]."""
    elem_targets: dict[str, float] = {}
    for key, raw_val in mass_constraints.items():
        mass_kg = float(np.squeeze(raw_val))
        if not math.isfinite(mass_kg) or mass_kg <= 0.0:
            continue
        sp_lookup = f"{key}_g"
        if sp_lookup in SPECIES_STOICH:
            stoich = SPECIES_STOICH[sp_lookup]
            m_sp = sum(n * Formula(el).mass * 1.0e-3 for el, n in stoich.items())
            for el, count in stoich.items():
                el_mm = Formula(el).mass * 1.0e-3
                elem_targets[el] = elem_targets.get(el, 0.0) + mass_kg * (count * el_mm / m_sp)
        else:
            elem_targets[key] = elem_targets.get(key, 0.0) + mass_kg
    return elem_targets


def _build_benchmark_cases() -> list[dict[str, Any]]:
    """Construct all 12 FactSage/FastChem benchmark cases from test_CHO and test_condensates."""

    def gases(*names: str) -> tuple[ChemicalSpecies, ...]:
        return tuple(ChemicalSpecies.create_gas(n) for n in names)

    cho_gas_species = gases("H2", "H2O", "CO", "CO2", "CH4", "O2")
    graphite = PurePhase.from_end_member("graphite")
    water = PurePhase.from_end_member("liquid", formula="H2O")
    h_3eo = float(np.asarray(earth.oceans_to_hydrogen_mass(3)))
    h_1eo = float(np.asarray(earth.oceans_to_hydrogen_mass(1)))

    impose_species = gases("H2", "N2", "CH4", "CHN", "H")
    impose_graphite = PurePhase.from_end_member("graphite", solve_for_stability=False)
    mole_fractions = {"H2": 0.5, "N2": 0.5}
    impose_mc = {k: v * Formula(k).mass for k, v in mole_fractions.items()}

    return [
        {
            "case_id": "test_CHO_reduced",
            "gas": cho_gas_species,
            "state": dict(temperature=1400),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(-2)},
            "mass_constraints": {"H": h_3eo, "C": 1 * h_3eo},
            "targets": {
                "FactSage": {
                    "H2_g": 175.5,
                    "H2O_g": 13.8,
                    "CO_g": 6.21,
                    "CO2_g": 0.228,
                    "CH4_g": 38.07,
                    "O2_g": 1.25e-15,
                }
            },
        },
        {
            "case_id": "test_CHO_IW",
            "gas": cho_gas_species,
            "state": dict(temperature=1400),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(0.5)},
            "mass_constraints": {"H": h_3eo, "C": 1 * h_3eo},
            "targets": {
                "FactSage": {
                    "CH4_g": 28.66,
                    "CO2_g": 30.88,
                    "CO_g": 46.42,
                    "H2O_g": 337.16,
                    "H2_g": 236.98,
                    "O2_g": 4.11e-13,
                },
                "FastChem": {
                    "CH4_g": 29.61919788,
                    "CO2_g": 29.82548282,
                    "CO_g": 45.94958264,
                    "H2O_g": 332.03616807,
                    "H2_g": 236.73845646,
                    "O2_g": 3.96475584e-13,
                },
            },
        },
        {
            "case_id": "test_CHO_oxidised",
            "gas": cho_gas_species,
            "state": dict(temperature=1400),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(2)},
            "mass_constraints": {"H": h_1eo, "C": 0.1 * h_1eo},
            "targets": {
                "FactSage": {
                    "CH4_g": 0.00129,
                    "CO2_g": 3.25,
                    "CO_g": 0.873,
                    "H2O_g": 218.48,
                    "H2_g": 27.40,
                    "O2_g": 1.29e-11,
                }
            },
        },
        {
            "case_id": "test_CHO_highly_oxidised",
            "gas": cho_gas_species,
            "state": dict(temperature=1400),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(4)},
            "mass_constraints": {"H": h_1eo, "C": 5 * h_1eo},
            "targets": {
                "FactSage": {
                    "CH4_g": 7.13e-05,
                    "CO2_g": 357.23,
                    "CO_g": 10.21,
                    "H2O_g": 432.08,
                    "H2_g": 5.78,
                    "O2_g": 1.14e-09,
                }
            },
        },
        {
            "case_id": "test_CHO_middle_temperature",
            "gas": cho_gas_species,
            "state": dict(temperature=873),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer()},
            "mass_constraints": {"C": 1 * h_1eo, "H": h_1eo},
            "targets": {
                "FactSage": {
                    "H2_g": 59.066,
                    "H2O_g": 18.320,
                    "CO_g": 8.91e-4,
                    "CO2_g": 7.48e-4,
                    "CH4_g": 19.548,
                    "O2_g": 1.27e-25,
                }
            },
        },
        {
            "case_id": "test_CHO_low_temperature",
            "gas": cho_gas_species,
            "state": dict(temperature=450),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(np.nan)},
            "mass_constraints": {"C": 1 * h_1eo, "H": h_1eo, "O": 1.02999e20},
            "targets": {
                "FactSage": {
                    "H2_g": 55.475,
                    "H2O_g": 8.0,
                    "CO2_g": 1.24e-14,
                    "O2_g": 7.85e-54,
                    "CH4_g": 16.037,
                    "CO_g": 2.12e-16,
                }
            },
        },
        {
            "case_id": "test_H_O",
            "gas": gases("H2", "H2O", "O2"),
            "state": dict(),
            "mass_constraints": {"H": h_1eo, "O": 6.25774e20},
            "targets": {
                "FastChem": {
                    "H2O_g": 76.45861543,
                    "H2_g": 73.84378192,
                    "O2_g": 8.91399329e-08,
                }
            },
        },
        {
            "case_id": "test_graphite_stable",
            "gas": cho_gas_species,
            "condensates": (graphite,),
            "state": dict(temperature=873),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(np.nan)},
            "mass_constraints": {"C": 5 * h_1eo, "H": h_1eo, "O": 2.73159e19},
            "targets": {
                "FactSage": {
                    "O2_g": 1.27e-25,
                    "H2_g": 14.564,
                    "CO_g": 0.07276,
                    "H2O_g": 4.527,
                    "CO2_g": 0.061195,
                    "CH4_g": 96.74,
                    "C_graphite_activity": 1.0,
                    "mass_C_graphite": 3.54162e20,
                }
            },
        },
        {
            "case_id": "test_graphite_unstable",
            "gas": cho_gas_species,
            "condensates": (graphite,),
            "state": dict(temperature=1400),
            "fugacity_constraints": {"O2_g": IronWustiteBuffer(0.5)},
            "mass_constraints": {"C": 1 * h_3eo, "H": h_3eo},
            "targets": {
                "FactSage": {
                    "O2_g": 4.11e-13,
                    "H2_g": 236.98,
                    "CO_g": 46.42,
                    "H2O_g": 337.16,
                    "CO2_g": 30.88,
                    "CH4_g": 28.66,
                    "C_graphite_activity": 0.12202,
                    "mass_C_graphite": 0.0,
                }
            },
        },
        {
            "case_id": "test_water_stable",
            "gas": gases("H2", "H2O", "O2"),
            "condensates": (water,),
            "state": dict(temperature=411.75),
            "mass_constraints": {"H": h_1eo, "O": 1.14375e21},
            "targets": {
                "FactSage": {
                    "H2O_g": 3.3596,
                    "H2_g": 6.5604,
                    "O2_g": 5.6433e-58,
                    "H2O_l_activity": 1.0,
                    "mass_H2O_l": 1.247201e21,
                }
            },
        },
        {
            "case_id": "test_graphite_water_stable",
            "gas": gases("H2O", "H2", "O2", "CO", "CO2", "CH4"),
            "condensates": (water, graphite),
            "state": dict(temperature=430),
            "mass_constraints": {
                "C": 1.08e20,
                "H": 3.10e20,
                "O": 2.48298883581636e21,
            },
            "targets": {
                "FactSage": {
                    "CH4_g": 0.3241,
                    "CO2_g": 4.3064,
                    "CO_g": 2.77e-6,
                    "C_graphite_activity": 1.0,
                    "H2O_g": 5.3672,
                    "H2O_l_activity": 1.0,
                    "H2_g": 0.0023,
                    "O2_g": 4.74e-48,
                    "mass_C_graphite": 8.75101e19,
                    "mass_H2O_l": 2.74821e21,
                }
            },
        },
        {
            "case_id": "test_impose_stable",
            "gas": impose_species,
            "condensates": (impose_graphite,),
            "fixed_pressure": dict(temperature=1773.15, pressure=1),
            "mass_constraints": impose_mc,
            "targets": {
                "FactSage": {
                    "CH4_g": 0.000194708,
                    "C_graphite_activity": 1.0,
                    "H_g": 0.000201266,
                    "H2_g": 0.49807992,
                    "N2_g": 0.49866269,
                }
            },
        },
    ]


def _solve_case(case: dict[str, Any]) -> tuple[EquilibriumModel, Any]:
    """Build and solve one benchmark case; return the model and its output."""
    condensates = case.get("condensates", ())
    if "fixed_pressure" in case:
        state = ThermodynamicState.from_species(
            case["gas"], condensates=condensates, **case["fixed_pressure"]
        )
    else:
        state = Planet.from_species(case["gas"], condensates=condensates, **case["state"])
    model = EquilibriumModel(
        Parameters(
            state,
            activity_constraints=case.get("fugacity_constraints"),
            mass_constraints=case["mass_constraints"],
        )
    )
    return model, model.solve_with_default()


def _leaf(table: dict, key: str) -> float:
    """One value of ``Output.to_dict`` (a batch of one) as a float."""
    return float(np.ravel(table[key])[0])


def test_factsage_and_fastchem_formulation_element_and_k_closure() -> None:
    """Verify species match, element conservation, and K_p closure across all 12 benchmarks."""
    cases = _build_benchmark_cases()
    default_atol = SolverParameters().atol
    assert default_atol == pytest.approx(1.0e-6, abs=0.0)

    for case in cases:
        case_id = case["case_id"]
        model, output = _solve_case(case)
        assert bool(np.squeeze(output.checked_solution.success)), (
            f"{case_id}: solver did not converge"
        )
        out = output.to_dict()
        condensed = [ph for ph in out if ph in SPECIES_STOICH]
        input_elem_targets = _target_element_masses_from_input(case["mass_constraints"])

        # 1. Formulation species and condensate mass match in direct log10 space [dex].
        for ref_code, target_dict in case["targets"].items():
            for sp_key, target_val in target_dict.items():
                rec_key = (case_id, ref_code, sp_key)
                if sp_key.startswith("mass_"):
                    cond_sp = sp_key[len("mass_") :]
                    actual_mass_kg = _leaf(out[cond_sp]["species"]["mass"], cond_sp)
                    if target_val > 0.0:
                        assert math.isfinite(actual_mass_kg) and actual_mass_kg > 0.0
                        signed_dex = math.log10(actual_mass_kg) - math.log10(float(target_val))
                        if rec_key in RECORDED_SPECIES_OFFSETS_DEX:
                            exp_dex = RECORDED_SPECIES_OFFSETS_DEX[rec_key]
                            assert abs(signed_dex - exp_dex) <= RECORDED_OFFSET_MARGIN_DEX, (
                                f"{case_id} ({ref_code}) condensate {cond_sp} total_mass: "
                                f"d_log10={signed_dex:+.6f} dex outside {exp_dex:+.6f}+-{RECORDED_OFFSET_MARGIN_DEX} dex"
                            )
                        else:
                            assert abs(signed_dex) <= TOLERANCE, (
                                f"{case_id} ({ref_code}) condensate {cond_sp} total_mass: "
                                f"|d_log10|={abs(signed_dex):.6f} dex > {TOLERANCE} dex"
                            )
                            if rec_key == (
                                "test_graphite_water_stable",
                                "FactSage",
                                "mass_C_graphite",
                            ):
                                assert abs(signed_dex - 0.049912) <= 0.002, (
                                    f"{case_id} ({ref_code}) condensate {cond_sp} total_mass: "
                                    f"d_log10={signed_dex:+.6f} dex outside +0.049912+-0.002 dex"
                                )
                    else:
                        # An unstable condensate holds a negligible mass of the element budget.
                        cond_el = next(iter(SPECIES_STOICH[cond_sp]))
                        el_budget = input_elem_targets[cond_el]
                        assert actual_mass_kg / el_budget < 1.0e-23, (
                            f"{case_id} ({ref_code}) inactive {cond_sp} mass ratio "
                            f"{actual_mass_kg / el_budget!r}"
                        )
                else:
                    if sp_key.endswith("_activity"):
                        cond_sp = sp_key[: -len("_activity")]
                        actual_val = _leaf(out[cond_sp]["species"]["activity"], cond_sp)
                    else:
                        actual_val = _leaf(out["gas"]["species"]["partial_pressure"], sp_key)
                    assert math.isfinite(actual_val) and actual_val > 0.0
                    signed_dex = math.log10(actual_val) - math.log10(float(target_val))
                    if rec_key in RECORDED_SPECIES_OFFSETS_DEX:
                        exp_dex = RECORDED_SPECIES_OFFSETS_DEX[rec_key]
                        assert abs(signed_dex - exp_dex) <= RECORDED_OFFSET_MARGIN_DEX, (
                            f"{case_id} ({ref_code}) species {sp_key}: "
                            f"d_log10={signed_dex:+.6f} dex outside {exp_dex:+.6f}+-{RECORDED_OFFSET_MARGIN_DEX} dex"
                        )
                    else:
                        assert abs(signed_dex) <= TOLERANCE, (
                            f"{case_id} ({ref_code}) species {sp_key}: "
                            f"|d_log10|={abs(signed_dex):.6f} dex > {TOLERANCE} dex"
                        )

        # 2. Stoichiometric species-summed elemental mass conservation against input constraints.
        species_moles = dict(out["gas"]["species"]["number_moles"])
        for phase in condensed:
            species_moles.update(out[phase]["species"]["number_moles"])
        species_moles.update(
            out.get("silicate_melt", {}).get("species", {}).get("number_moles", {})
        )
        elem_masses_recovered: dict[str, float] = {}
        for sp_name, n_leaf in species_moles.items():
            n_moles = float(np.ravel(n_leaf)[0])
            for el, count in SPECIES_STOICH[sp_name].items():
                elem_masses_recovered[el] = (
                    elem_masses_recovered.get(el, 0.0)
                    + n_moles * count * Formula(el).mass * 1.0e-3
                )

        assert len(input_elem_targets) >= 1
        for el, target_kg in input_elem_targets.items():
            rec_kg = elem_masses_recovered.get(el, 0.0)
            rel_err = abs(rec_kg - target_kg) / target_kg
            assert rel_err <= default_atol, (
                f"{case_id} element {el} conservation failure: "
                f"recovered={rec_kg!r} kg, target={target_kg!r} kg, rel_err={rel_err!r}"
            )

        # 3. Internal consistency: Gibbs-to-Kp and reaction-quotient closure
        # (the independent equilibrium-constant check is vs CALLIOPE).
        network = model.parameters.reaction_system.reaction
        rxn_matrix = np.asarray(network.reaction_matrix, dtype=float)
        temperature = as_j64(float(np.ravel(model.parameters.state.temperature)[0]))
        pressure = as_j64(_leaf(out["gas"]["phase"], "pressure"))
        reaction_species = network.species.reaction_species
        gibbs_over_rt = np.array(
            [
                float(np.squeeze(sp.standard_gibbs_over_RT(temperature, pressure)))
                for sp in reaction_species
            ],
            dtype=float,
        )
        expected_log_kp = -1.0 * (rxn_matrix @ gibbs_over_rt)
        code_log_kp = np.ravel(np.asarray(network.log_Kp(temperature, pressure), dtype=float))
        assert np.allclose(code_log_kp, expected_log_kp, rtol=1.0e-10, atol=1.0e-10), (
            f"{case_id}: log_Kp mismatch vs -reaction_matrix @ (G^0/RT)"
        )

        activity = {**out["gas"]["species"]["activity"]}
        for phase in condensed:
            activity.update(out[phase]["species"]["activity"])
        log_act = np.array(
            [math.log(float(np.ravel(activity[sp.name])[0])) for sp in reaction_species]
        )
        ln_q_minus_ln_kp = np.abs((rxn_matrix @ log_act) - expected_log_kp)
        assert float(np.max(ln_q_minus_ln_kp)) <= default_atol, (
            f"{case_id}: reaction-quotient residual {float(np.max(ln_q_minus_ln_kp))!r} > 1e-6"
        )
