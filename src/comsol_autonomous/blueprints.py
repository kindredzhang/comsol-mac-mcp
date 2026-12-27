"""Parameterized multi-domain COMSOL physics blueprints for rapid agentic bootstrapping."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from .protocol import ComsolMCPError, E_BLUEPRINT_NOT_FOUND

if TYPE_CHECKING:
    from .engine import SimulationBackend

BLUEPRINT_CATALOG: dict[str, dict[str, Any]] = {
    "heat_conduction_3d": {
        "title": "3D Steady-State Copper Conduction",
        "domain": "thermal",
        "sdim": 3,
        "physics": ["HeatTransfer"],
        "study": "Stationary",
        "default_params": {
            "Lx": "0.1[m]",
            "Ly": "0.04[m]",
            "Lz": "0.04[m]",
            "T_cold": "300[K]",
            "T_hot": "400[K]",
        },
        "analytical_check": "Linear T(x) = T_cold + (T_hot-T_cold)*x/Lx; mean T = 350 K; Q = k*A*(T_hot-T_cold)/Lx = 640 W.",
    },
    "structural_cantilever_3d": {
        "title": "3D Steel Cantilever Beam Under Tip Load",
        "domain": "structural",
        "sdim": 3,
        "physics": ["SolidMechanics"],
        "study": "Stationary",
        "default_params": {
            "L": "0.5[m]",
            "W": "0.04[m]",
            "H": "0.02[m]",
            "F_tip": "-100[N]",
        },
        "analytical_check": "Euler-Bernoulli tip deflection |w| ≈ F*L^3/(3*E*I).",
    },
    "laminar_channel_2d": {
        "title": "2D Laminar Water Channel (Poiseuille Flow)",
        "domain": "cfd",
        "sdim": 2,
        "physics": ["LaminarFlow"],
        "study": "Stationary",
        "default_params": {
            "L": "0.2[m]",
            "H": "0.02[m]",
            "U_in": "0.01[m/s]",
        },
        "analytical_check": "Fully developed peak centerline velocity u_max ≈ 1.5*U_in; parabolic profile.",
    },
    "thermo_mechanical_3d": {
        "title": "3D Coupled Thermo-Mechanical Thermal Expansion",
        "domain": "multiphysics",
        "sdim": 3,
        "physics": ["HeatTransfer", "SolidMechanics", "ThermalExpansion"],
        "study": "Stationary",
        "default_params": {
            "Lx": "0.1[m]",
            "Ly": "0.02[m]",
            "Lz": "0.02[m]",
            "T0": "293.15[K]",
            "T_hot": "393.15[K]",
        },
        "analytical_check": "Free end thermal expansion delta_L ≈ alpha*L*(T_hot - T0) when constrained at x=0.",
    },
    "electrostatics_capacitor_3d": {
        "title": "3D Parallel-Plate Dielectric Capacitor",
        "domain": "electromagnetics",
        "sdim": 3,
        "physics": ["Electrostatics"],
        "study": "Stationary",
        "default_params": {
            "Lx": "0.05[m]",
            "Ly": "0.05[m]",
            "d": "0.005[m]",
            "V0": "10[V]",
        },
        "analytical_check": "Uniform E = V0/d; ideal capacitance C = eps0*eps_r*A/d.",
    },
    "acoustics_eigenmodes_3d": {
        "title": "3D Air Cavity Acoustic Eigenmodes",
        "domain": "acoustics",
        "sdim": 3,
        "physics": ["PressureAcoustics"],
        "study": "Eigenfrequency",
        "default_params": {
            "Lx": "0.5[m]",
            "Ly": "0.4[m]",
            "Lz": "0.3[m]",
            "c0": "343[m/s]",
        },
        "analytical_check": "Rigid-wall room modes f(nx,ny,nz) = (c0/2)*sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2).",
    },
}


def list_blueprints() -> dict[str, Any]:
    return {"count": len(BLUEPRINT_CATALOG), "blueprints": BLUEPRINT_CATALOG}


def _parse_num(expr: str, default: float) -> float:
    try:
        return float(str(expr).split("[")[0].strip())
    except Exception:
        return default


async def build_blueprint(
    backend: SimulationBackend,
    blueprint_id: str,
    model_name: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a parameterized starter COMSOL model via the active SimulationBackend."""
    bp_id = (blueprint_id or "").strip().lower()
    if bp_id not in BLUEPRINT_CATALOG:
        raise ComsolMCPError(
            E_BLUEPRINT_NOT_FOUND,
            f"Unknown blueprint '{blueprint_id}'.",
            hint=f"Available blueprints: {', '.join(sorted(BLUEPRINT_CATALOG.keys()))}",
        )
    spec = BLUEPRINT_CATALOG[bp_id]
    params = dict(spec["default_params"])
    ov = dict(overrides or {})
    for k, v in ov.items():
        if k in params:
            params[k] = str(v)

    hauto = int(ov.get("hauto", 7))
    await backend.model_create(model_name, label=spec["title"])
    await backend.param_set(model_name, params)
    sdim = int(spec["sdim"])
    await backend.component_create(model_name, "comp1", sdim, "geom1", "mesh1")

    analytical: dict[str, Any] = {"formula": spec["analytical_check"]}

    if bp_id == "heat_conduction_3d":
        lx = _parse_num(params["Lx"], 0.1)
        ly = _parse_num(params["Ly"], 0.04)
        lz = _parse_num(params["Lz"], 0.04)
        t_cold = _parse_num(params["T_cold"], 300.0)
        t_hot = _parse_num(params["T_hot"], 400.0)
        await backend.geometry_add(model_name, "comp1", "geom1", "blk1", "Block", {"size": ["Lx", "Ly", "Lz"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_cu", preset="copper")
        await backend.physics_add(model_name, "comp1", "geom1", "ht", "HeatTransfer")
        await backend.physics_feature_add(
            model_name, "comp1", "ht", "temp_cold", "TemperatureBoundary", 2,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
            properties={"T0": "T_cold"},
        )
        await backend.physics_feature_add(
            model_name, "comp1", "ht", "temp_hot", "TemperatureBoundary", 2,
            box_selection={"xmin": f"{lx}-1e-6", "xmax": f"{lx}+1e-6", "condition": "inside"},
            properties={"T0": "T_hot"},
        )
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Stationary")
        analytical["expected_T_mean_K"] = 0.5 * (t_cold + t_hot)
        analytical["expected_Q_W"] = 400.0 * (ly * lz) * (t_hot - t_cold) / lx

    elif bp_id == "structural_cantilever_3d":
        length = _parse_num(params["L"], 0.5)
        width = _parse_num(params["W"], 0.04)
        height = _parse_num(params["H"], 0.02)
        f_tip = _parse_num(params["F_tip"], -100.0)
        await backend.geometry_add(model_name, "comp1", "geom1", "blk1", "Block", {"size": ["L", "W", "H"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_steel", preset="structural_steel")
        await backend.physics_add(model_name, "comp1", "geom1", "solid", "SolidMechanics")
        await backend.physics_feature_add(
            model_name, "comp1", "solid", "fix1", "Fixed", 2,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
        )
        await backend.physics_feature_add(
            model_name, "comp1", "solid", "bndl1", "BoundaryLoad", 2,
            box_selection={"xmin": f"{length}-1e-6", "xmax": f"{length}+1e-6", "condition": "inside"},
            properties={"LoadType": "TotalForce", "Ftot": ["0", "0", "F_tip"]},
        )
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Stationary")
        inertia = width * (height ** 3) / 12.0
        analytical["expected_tip_deflection_m"] = f_tip * (length ** 3) / (3.0 * 200e9 * inertia)

    elif bp_id == "laminar_channel_2d":
        length = _parse_num(params["L"], 0.2)
        height = _parse_num(params["H"], 0.02)
        u_in = _parse_num(params["U_in"], 0.01)
        await backend.geometry_add(model_name, "comp1", "geom1", "r1", "Rectangle", {"size": ["L", "H"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_water", preset="water_20c")
        await backend.physics_add(model_name, "comp1", "geom1", "spf", "LaminarFlow")
        await backend.physics_feature_add(
            model_name, "comp1", "spf", "inl1", "InletBoundary", 1,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
            properties={"BoundaryCondition": "Velocity", "U0in": "U_in"},
        )
        await backend.physics_feature_add(
            model_name, "comp1", "spf", "out1", "OutletBoundary", 1,
            box_selection={"xmin": f"{length}-1e-6", "xmax": f"{length}+1e-6", "condition": "inside"},
            properties={"BoundaryCondition": "Pressure", "p0": "0[Pa]"},
        )
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Stationary")
        analytical["expected_u_max_m_s"] = 1.5 * u_in
        analytical["Re_H"] = 998.2 * u_in * height / 1.002e-3

    elif bp_id == "thermo_mechanical_3d":
        lx = _parse_num(params["Lx"], 0.1)
        t0 = _parse_num(params["T0"], 293.15)
        t_hot = _parse_num(params["T_hot"], 393.15)
        await backend.geometry_add(model_name, "comp1", "geom1", "blk1", "Block", {"size": ["Lx", "Ly", "Lz"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_al", preset="aluminum_6061")
        await backend.physics_add(model_name, "comp1", "geom1", "ht", "HeatTransfer")
        await backend.physics_feature_add(
            model_name, "comp1", "ht", "temp_cold", "TemperatureBoundary", 2,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
            properties={"T0": "T0"},
        )
        await backend.physics_feature_add(
            model_name, "comp1", "ht", "temp_hot", "TemperatureBoundary", 2,
            box_selection={"xmin": f"{lx}-1e-6", "xmax": f"{lx}+1e-6", "condition": "inside"},
            properties={"T0": "T_hot"},
        )
        await backend.physics_add(model_name, "comp1", "geom1", "solid", "SolidMechanics")
        await backend.physics_feature_add(
            model_name, "comp1", "solid", "fix1", "Fixed", 2,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
        )
        await backend.multiphysics_add(model_name, "comp1", "geom1", "te1", "ThermalExpansion", sdim=3)
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Stationary")
        analytical["expected_uniform_deltaL_m"] = 23.6e-6 * lx * 0.5 * (t_hot - t0)

    elif bp_id == "electrostatics_capacitor_3d":
        lx = _parse_num(params["Lx"], 0.05)
        ly = _parse_num(params["Ly"], 0.05)
        d = _parse_num(params["d"], 0.005)
        v0 = _parse_num(params["V0"], 10.0)
        await backend.geometry_add(model_name, "comp1", "geom1", "blk1", "Block", {"size": ["Lx", "Ly", "d"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_fr4", preset="fr4")
        await backend.physics_add(model_name, "comp1", "geom1", "es", "Electrostatics")
        await backend.physics_feature_add(
            model_name, "comp1", "es", "gnd1", "Ground", 2,
            box_selection={"zmin": "-1e-6", "zmax": "1e-6", "condition": "inside"},
        )
        await backend.physics_feature_add(
            model_name, "comp1", "es", "pot1", "ElectricPotential", 2,
            box_selection={"zmin": f"{d}-1e-6", "zmax": f"{d}+1e-6", "condition": "inside"},
            properties={"V0": "V0"},
        )
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Stationary")
        eps0 = 8.854187817e-12
        analytical["expected_E_V_m"] = v0 / d
        analytical["expected_C_F"] = eps0 * 4.5 * lx * ly / d

    elif bp_id == "acoustics_eigenmodes_3d":
        lx = _parse_num(params["Lx"], 0.5)
        ly = _parse_num(params["Ly"], 0.4)
        lz = _parse_num(params["Lz"], 0.3)
        c0 = _parse_num(params["c0"], 343.0)
        await backend.geometry_add(model_name, "comp1", "geom1", "blk1", "Block", {"size": ["Lx", "Ly", "Lz"]})
        await backend.geometry_build(model_name, "comp1", "geom1")
        await backend.material_create(model_name, "comp1", "mat_air", preset="air_20c")
        await backend.physics_add(model_name, "comp1", "geom1", "acpr", "PressureAcoustics")
        await backend.mesh_build(model_name, "comp1", "mesh1", hauto=hauto)
        await backend.study_create(model_name, "std1", "Eigenfrequency", properties={"neigs": "6", "shift": "300[Hz]"})
        analytical["expected_f100_Hz"] = (c0 / 2.0) * math.sqrt((1.0 / lx) ** 2)
        analytical["expected_f010_Hz"] = (c0 / 2.0) * math.sqrt((1.0 / ly) ** 2)
        analytical["expected_f001_Hz"] = (c0 / 2.0) * math.sqrt((1.0 / lz) ** 2)

    validation = await backend.model_validate(model_name)
    return {
        "blueprint_id": bp_id,
        "title": spec["title"],
        "model_name": model_name,
        "parameters": params,
        "analytical_reference": analytical,
        "validation": validation,
    }
