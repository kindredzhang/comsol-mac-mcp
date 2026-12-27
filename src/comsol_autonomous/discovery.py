"""Local COMSOL environment discovery and curated COMSOL 6.4 API tag reference."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
from pathlib import Path
from typing import Any

COMSOL_REFERENCE_DB: dict[str, dict[str, Any]] = {
    "geometry_primitives": {
        "Block": {
            "dim": 3,
            "properties": {"size": "[lx, ly, lz]", "pos": "[x, y, z]", "base": "'corner'|'center'"},
            "note": "3D rectangular prism; numeric strings with units like ['0.1[m]','0.04[m]','0.04[m]'] or floats work.",
        },
        "Cylinder": {
            "dim": 3,
            "properties": {"r": "radius", "h": "height", "pos": "[x, y, z]", "axis": "[ax, ay, az]", "axistype": "'z'|'x'|'y'|'cartesian'"},
            "note": "3D cylinder.",
        },
        "Sphere": {
            "dim": 3,
            "properties": {"r": "radius", "pos": "[x, y, z]"},
            "note": "3D sphere.",
        },
        "Cone": {
            "dim": 3,
            "properties": {"r": "bottom radius", "h": "height", "angle": "semi-angle or use rtop", "pos": "[x, y, z]", "axis": "[ax, ay, az]"},
            "note": "3D cone or frustum.",
        },
        "Rectangle": {
            "dim": 2,
            "properties": {"size": "[lx, ly]", "pos": "[x, y]", "base": "'corner'|'center'"},
            "note": "2D rectangle.",
        },
        "Circle": {
            "dim": 2,
            "properties": {"r": "radius", "pos": "[x, y]", "sectorangle": "360"},
            "note": "2D circle or sector.",
        },
        "Interval": {
            "dim": 1,
            "properties": {"coord": "[x0, x1]"},
            "note": "1D line interval.",
        },
        "Polygon": {
            "dim": [2, 3],
            "properties": {"source": "'table'|'vectors'", "x": "vector", "y": "vector", "z": "vector (3D)"},
            "note": "Polygonal curve or solid face.",
        },
        "Import": {
            "dim": [2, 3],
            "properties": {"filename": "path to STEP/IGES/STL/MPHBIN", "type": "'cad'|'mesh'|'native'"},
            "note": "Import external CAD/mesh geometry (e.g., from Sculta STEP/STL export).",
        },
    },
    "geometry_booleans": {
        "Union": {
            "properties": {"input": "selection tags", "keep": "bool", "intbnd": "bool (keep interior boundaries)"},
            "note": "Boolean union of geometric objects.",
        },
        "Difference": {
            "properties": {"input": "objects to add", "input2": "objects to subtract", "keep": "bool", "intbnd": "bool"},
            "note": "Boolean subtraction (input \\ input2).",
        },
        "Intersection": {
            "properties": {"input": "selection tags", "keep": "bool", "intbnd": "bool"},
            "note": "Boolean intersection of geometric objects.",
        },
        "Compose": {
            "properties": {"input": "selection tags", "formula": "e.g. 'blk1+cyl1-sph1'", "keep": "bool"},
            "note": "Boolean composition via symbolic formula.",
        },
    },
    "physics_interfaces": {
        "HeatTransfer": {
            "default_tag": "ht",
            "dependent_vars": ["T"],
            "typical_material_props": ["thermalconductivity", "density", "heatcapacity"],
            "note": "Heat transfer in solids.",
        },
        "SolidMechanics": {
            "default_tag": "solid",
            "dependent_vars": ["u", "v", "w"],
            "typical_material_props": ["youngsmodulus", "poissonsratio", "density"],
            "note": "Structural solid mechanics.",
        },
        "LaminarFlow": {
            "default_tag": "spf",
            "dependent_vars": ["u", "v", "w", "p"],
            "typical_material_props": ["density", "dynamicviscosity"],
            "note": "Single-phase laminar Navier-Stokes flow.",
        },
        "TurbulentFlowkEpsilon": {
            "default_tag": "spf",
            "dependent_vars": ["u", "v", "w", "p", "k", "ep"],
            "typical_material_props": ["density", "dynamicviscosity"],
            "note": "RANS k-epsilon turbulent flow.",
        },
        "Electrostatics": {
            "default_tag": "es",
            "dependent_vars": ["V"],
            "typical_material_props": ["relpermittivity"],
            "note": "Electrostatics (Gauss law).",
        },
        "ElectricCurrents": {
            "default_tag": "ec",
            "dependent_vars": ["V"],
            "typical_material_props": ["electricconductivity", "relpermittivity"],
            "note": "Conductive media electric currents.",
        },
        "MagneticFields": {
            "default_tag": "mf",
            "dependent_vars": ["A"],
            "typical_material_props": ["relpermeability", "electricconductivity", "relpermittivity"],
            "note": "Magnetic fields (vector potential A).",
        },
        "PressureAcoustics": {
            "default_tag": "acpr",
            "dependent_vars": ["p"],
            "typical_material_props": ["density", "soundspeed"],
            "note": "Frequency/time-domain pressure acoustics.",
        },
        "FluidStructureInteraction": {
            "default_tag": "fsi",
            "dependent_vars": ["u", "p", "u_solid"],
            "typical_material_props": ["density", "dynamicviscosity", "youngsmodulus", "poissonsratio"],
            "note": "Coupled CFD + solid mechanics multiphysics interface.",
        },
        "MovingMesh": {
            "default_tag": "ale",
            "dependent_vars": ["x", "y", "z"],
            "typical_material_props": [],
            "note": "Arbitrary Lagrangian-Eulerian (ALE) moving mesh.",
        },
        "TransportOfDilutedSpecies": {
            "default_tag": "tds",
            "dependent_vars": ["c"],
            "typical_material_props": ["D_c"],
            "note": "Advection-diffusion chemical species transport.",
        },
    },
    "physics_features": {
        "TemperatureBoundary": {
            "dim": 2,
            "interfaces": ["HeatTransfer"],
            "properties": {"T0": "e.g. '300[K]'"},
            "note": "Dirichlet fixed temperature boundary condition.",
        },
        "HeatFluxBoundary": {
            "dim": 2,
            "interfaces": ["HeatTransfer"],
            "properties": {"HeatFluxType": "'GeneralInwardHeatFlux'|'ConvectiveHeatFlux'", "q0": "e.g. '1000[W/m^2]'", "h": "HTC", "Text": "external T"},
            "note": "Inward heat flux or convective cooling boundary.",
        },
        "HeatSource": {
            "dim": 3,
            "interfaces": ["HeatTransfer"],
            "properties": {"Q0": "e.g. '1e5[W/m^3]'"},
            "note": "Volumetric heat generation domain feature.",
        },
        "Fixed": {
            "dim": 2,
            "interfaces": ["SolidMechanics"],
            "properties": {},
            "note": "Zero displacement fixed constraint.",
        },
        "BoundaryLoad": {
            "dim": 2,
            "interfaces": ["SolidMechanics"],
            "properties": {"LoadType": "'ForceArea'|'TotalForce'|'Pressure'", "FperArea": "[fx, fy, fz]", "Ftot": "[Fx, Fy, Fz]"},
            "note": "Surface traction or total force load.",
        },
        "InletBoundary": {
            "dim": 2,
            "interfaces": ["LaminarFlow", "TurbulentFlowkEpsilon"],
            "properties": {"BoundaryCondition": "'Velocity'|'FullyDevelopedFlow'|'Pressure'", "U0in": "normal velocity"},
            "note": "Fluid inlet boundary.",
        },
        "OutletBoundary": {
            "dim": 2,
            "interfaces": ["LaminarFlow", "TurbulentFlowkEpsilon"],
            "properties": {"BoundaryCondition": "'Pressure'|'NormalStress'", "p0": "e.g. '0[Pa]'"},
            "note": "Fluid outlet boundary.",
        },
        "Wall": {
            "dim": 2,
            "interfaces": ["LaminarFlow", "TurbulentFlowkEpsilon"],
            "properties": {"BoundaryCondition": "'NoSlip'|'Slip'|'NavierSlip'"},
            "note": "Solid wall boundary condition for flow.",
        },
        "ElectricPotential": {
            "dim": 2,
            "interfaces": ["Electrostatics", "ElectricCurrents"],
            "properties": {"V0": "e.g. '5[V]'"},
            "note": "Fixed voltage boundary condition.",
        },
        "Ground": {
            "dim": 2,
            "interfaces": ["Electrostatics", "ElectricCurrents"],
            "properties": {},
            "note": "Zero voltage (V = 0) ground boundary.",
        },
        "Terminal": {
            "dim": 2,
            "interfaces": ["Electrostatics", "ElectricCurrents"],
            "properties": {"TerminalType": "'Voltage'|'Charge'|'Current'", "V0": "voltage", "Q0": "charge", "I0": "current"},
            "note": "Lumped electrical port for capacitance/impedance extraction.",
        },
    },
    "study_steps": {
        "Stationary": {
            "properties": {"activate": "default active physics"},
            "note": "Steady-state (time-independent) solver step.",
        },
        "Transient": {
            "properties": {"tlist": "e.g. 'range(0,0.01,1)'", "rtol": "relative tolerance e.g. '1e-3'"},
            "note": "Time-dependent solver step.",
        },
        "Eigenfrequency": {
            "properties": {"neigs": "number of eigenfrequencies", "shift": "search shift e.g. '100[Hz]'"},
            "note": "Modal / eigenfrequency analysis.",
        },
        "Frequency": {
            "properties": {"plist": "frequency list e.g. 'range(100,100,1000)'", "punit": "'Hz'"},
            "note": "Frequency-domain harmonic sweep.",
        },
        "Parametric": {
            "properties": {"pname": "list of parameter names", "plistarr": "list of value strings", "punit": "units"},
            "note": "Parametric sweep study step.",
        },
    },
    "mesh_hauto_levels": {
        "1": {"label": "Extremely fine", "note": "Highest resolution; slow on 3D."},
        "2": {"label": "Extra fine", "note": "Very high resolution."},
        "3": {"label": "Finer", "note": "Good for boundary layers / convergence check."},
        "4": {"label": "Fine", "note": "Detailed production 3D mesh."},
        "5": {"label": "Normal", "note": "COMSOL default balanced mesh."},
        "6": {"label": "Coarse", "note": "Fast exploratory runs."},
        "7": {"label": "Coarser", "note": "Rapid smoke tests / linear benchmarks."},
        "8": {"label": "Extra coarse", "note": "Very coarse debug mesh."},
        "9": {"label": "Extremely coarse", "note": "Fastest minimal sanity check."},
    },
}


def find_comsol_bin() -> Path | None:
    """Locate the COMSOL CLI executable across env overrides, standard macOS paths, and PATH."""
    env_bin = os.environ.get("COMSOL_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p

    for candidate in (
        Path("/Applications/COMSOL64/Multiphysics/bin/comsol"),
        Path("/Applications/COMSOL63/Multiphysics/bin/comsol"),
        Path("/Applications/COMSOL62/Multiphysics/bin/comsol"),
        Path("/Applications/COMSOLv2027/Multiphysics/bin/comsol"),
    ):
        if candidate.exists():
            return candidate

    which_bin = shutil.which("comsol")
    if which_bin:
        return Path(which_bin)

    return None


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _find_pdf_manuals(comsol_root: Path | None) -> list[str]:
    if not comsol_root:
        return []
    candidates = [
        comsol_root / "doc" / "pdf" / "COMSOL_Multiphysics",
        # Handle case-sensitivity variations if any
        Path(str(comsol_root).replace("/multiphysics", "/Multiphysics")) / "doc" / "pdf" / "COMSOL_Multiphysics",
    ]
    seen: set[str] = set()
    manuals: list[str] = []
    for folder in candidates:
        if folder.is_dir():
            for pdf in sorted(folder.glob("*.pdf")):
                pstr = str(pdf)
                if pstr not in seen:
                    seen.add(pstr)
                    manuals.append(pstr)
            break
    return manuals


def discover_environment() -> dict[str, Any]:
    """Inspect local COMSOL installations, Python packages, hardware, and manuals."""
    comsol_backends: list[dict[str, Any]] = []
    mph_version = _pkg_version("mph")
    mph_error: str | None = None
    try:
        import mph

        raw_backends = mph.discovery.find_backends()
        for b in raw_backends:
            comsol_backends.append(
                {
                    "name": b.get("name"),
                    "major": b.get("major"),
                    "minor": b.get("minor"),
                    "patch": b.get("patch"),
                    "build": b.get("build"),
                    "root": str(b["root"]) if b.get("root") else None,
                    "jvm": str(b["jvm"]) if b.get("jvm") else None,
                    "server": [str(x) for x in b.get("server", [])],
                }
            )
    except Exception as exc:
        mph_error = str(exc)

    comsol_bin = find_comsol_bin()
    primary_root: Path | None = None
    if comsol_backends and comsol_backends[0].get("root"):
        primary_root = Path(comsol_backends[0]["root"])
    elif comsol_bin:
        primary_root = comsol_bin.parent.parent

    manuals = _find_pdf_manuals(primary_root)

    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "packages": {
            "mcp": _pkg_version("mcp"),
            "mph": mph_version,
            "jpype1": _pkg_version("jpype1"),
            "numpy": _pkg_version("numpy"),
            "pydantic": _pkg_version("pydantic"),
        },
        "comsol_bin": str(comsol_bin) if comsol_bin else None,
        "comsol_bin_exists": bool(comsol_bin and comsol_bin.exists()),
        "comsol_backends": comsol_backends,
        "mph_discovery_error": mph_error,
        "official_mcp_native": any(
            (b.get("major") or 0) >= 2027 for b in comsol_backends
        ),
        "pdf_manuals_count": len(manuals),
        "pdf_manuals": manuals,
    }


def lookup_reference(query: str = "", category: str = "") -> dict[str, Any]:
    """Search the curated COMSOL 6.4 tag reference DB and local PDF manual list."""
    q = (query or "").strip().lower()
    cat = (category or "").strip().lower()

    matched: dict[str, dict[str, Any]] = {}
    for db_cat, entries in COMSOL_REFERENCE_DB.items():
        if cat and cat not in db_cat.lower():
            continue
        cat_hits: dict[str, Any] = {}
        for key, info in entries.items():
            blob = f"{db_cat} {key} {info}".lower()
            if not q or q in blob:
                cat_hits[key] = info
        if cat_hits:
            matched[db_cat] = cat_hits

    env = discover_environment()
    manual_hits = [
        m for m in env.get("pdf_manuals", []) if not q or q in Path(m).name.lower()
    ]

    return {
        "query": query,
        "category": category,
        "available_categories": list(COMSOL_REFERENCE_DB.keys()),
        "matches": matched,
        "total_matches": sum(len(v) for v in matched.values()),
        "matching_manuals": manual_hits,
    }
