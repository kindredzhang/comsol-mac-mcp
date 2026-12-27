"""Curated engineering material preset library with SI unit expressions for COMSOL 6.x."""

from __future__ import annotations

from typing import Any

from .protocol import ComsolMCPError, E_INVALID_ARGUMENT

MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "copper": {
        "label": "Copper (C10100/OFHC)",
        "category": "metal",
        "domain_tags": ["thermal", "structural", "em"],
        "properties": {
            "thermalconductivity": "400[W/(m*K)]",
            "density": "8960[kg/m^3]",
            "heatcapacity": "385[J/(kg*K)]",
            "youngsmodulus": "110e9[Pa]",
            "poissonsratio": "0.35",
            "thermalexpansioncoefficient": "17e-6[1/K]",
            "electricconductivity": "5.998e7[S/m]",
            "relpermittivity": "1",
            "relpermeability": "1",
        },
    },
    "aluminum_6061": {
        "label": "Aluminum 6061-T6",
        "category": "metal",
        "domain_tags": ["thermal", "structural", "em"],
        "properties": {
            "thermalconductivity": "167[W/(m*K)]",
            "density": "2700[kg/m^3]",
            "heatcapacity": "896[J/(kg*K)]",
            "youngsmodulus": "68.9e9[Pa]",
            "poissonsratio": "0.33",
            "thermalexpansioncoefficient": "23.6e-6[1/K]",
            "electricconductivity": "2.5e7[S/m]",
            "relpermittivity": "1",
            "relpermeability": "1",
        },
    },
    "structural_steel": {
        "label": "Structural Steel",
        "category": "metal",
        "domain_tags": ["structural", "thermal", "em"],
        "properties": {
            "thermalconductivity": "44.5[W/(m*K)]",
            "density": "7850[kg/m^3]",
            "heatcapacity": "475[J/(kg*K)]",
            "youngsmodulus": "200e9[Pa]",
            "poissonsratio": "0.30",
            "thermalexpansioncoefficient": "12.3e-6[1/K]",
            "electricconductivity": "4.032e6[S/m]",
            "relpermittivity": "1",
            "relpermeability": "1",
        },
    },
    "stainless_304": {
        "label": "Stainless Steel 304",
        "category": "metal",
        "domain_tags": ["structural", "thermal"],
        "properties": {
            "thermalconductivity": "16.2[W/(m*K)]",
            "density": "8000[kg/m^3]",
            "heatcapacity": "500[J/(kg*K)]",
            "youngsmodulus": "193e9[Pa]",
            "poissonsratio": "0.29",
            "thermalexpansioncoefficient": "17.3e-6[1/K]",
            "electricconductivity": "1.39e6[S/m]",
            "relpermittivity": "1",
            "relpermeability": "1.02",
        },
    },
    "titanium_ti6al4v": {
        "label": "Titanium Ti-6Al-4V",
        "category": "metal",
        "domain_tags": ["structural", "thermal"],
        "properties": {
            "thermalconductivity": "6.7[W/(m*K)]",
            "density": "4430[kg/m^3]",
            "heatcapacity": "526[J/(kg*K)]",
            "youngsmodulus": "113.8e9[Pa]",
            "poissonsratio": "0.342",
            "thermalexpansioncoefficient": "8.6e-6[1/K]",
            "electricconductivity": "5.8e5[S/m]",
        },
    },
    "gold": {
        "label": "Gold (Au)",
        "category": "metal",
        "domain_tags": ["em", "thermal", "structural"],
        "properties": {
            "thermalconductivity": "317[W/(m*K)]",
            "density": "19300[kg/m^3]",
            "heatcapacity": "129[J/(kg*K)]",
            "youngsmodulus": "79e9[Pa]",
            "poissonsratio": "0.44",
            "thermalexpansioncoefficient": "14.2e-6[1/K]",
            "electricconductivity": "4.56e7[S/m]",
            "relpermittivity": "1",
            "relpermeability": "1",
        },
    },
    "silicon": {
        "label": "Silicon (single-crystal approx.)",
        "category": "semiconductor",
        "domain_tags": ["thermal", "structural", "em", "mems"],
        "properties": {
            "thermalconductivity": "130[W/(m*K)]",
            "density": "2329[kg/m^3]",
            "heatcapacity": "700[J/(kg*K)]",
            "youngsmodulus": "170e9[Pa]",
            "poissonsratio": "0.28",
            "thermalexpansioncoefficient": "2.6e-6[1/K]",
            "relpermittivity": "11.7",
            "electricconductivity": "1e-12[S/m]",
        },
    },
    "fused_silica": {
        "label": "Fused Silica (SiO2)",
        "category": "dielectric",
        "domain_tags": ["optics", "thermal", "structural", "em"],
        "properties": {
            "thermalconductivity": "1.38[W/(m*K)]",
            "density": "2203[kg/m^3]",
            "heatcapacity": "703[J/(kg*K)]",
            "youngsmodulus": "73.1e9[Pa]",
            "poissonsratio": "0.17",
            "thermalexpansioncoefficient": "0.55e-6[1/K]",
            "relpermittivity": "3.8",
            "electricconductivity": "1e-14[S/m]",
        },
    },
    "pdms": {
        "label": "PDMS (Sylgard 184 approx.)",
        "category": "polymer",
        "domain_tags": ["microfluidics", "structural", "thermal"],
        "properties": {
            "thermalconductivity": "0.15[W/(m*K)]",
            "density": "970[kg/m^3]",
            "heatcapacity": "1460[J/(kg*K)]",
            "youngsmodulus": "750e3[Pa]",
            "poissonsratio": "0.49",
            "thermalexpansioncoefficient": "310e-6[1/K]",
            "relpermittivity": "2.75",
        },
    },
    "fr4": {
        "label": "FR-4 Circuit Board Dielectric",
        "category": "dielectric",
        "domain_tags": ["em", "thermal", "structural"],
        "properties": {
            "thermalconductivity": "0.3[W/(m*K)]",
            "density": "1900[kg/m^3]",
            "heatcapacity": "1369[J/(kg*K)]",
            "youngsmodulus": "22e9[Pa]",
            "poissonsratio": "0.15",
            "relpermittivity": "4.5",
            "electricconductivity": "0.004[S/m]",
        },
    },
    "pzt_5h": {
        "label": "PZT-5H (isotropic bulk baseline)",
        "category": "piezoelectric",
        "domain_tags": ["acoustics", "structural", "mems"],
        "properties": {
            "density": "7500[kg/m^3]",
            "youngsmodulus": "61e9[Pa]",
            "poissonsratio": "0.31",
            "relpermittivity": "1470",
            "thermalconductivity": "1.2[W/(m*K)]",
        },
    },
    "water_20c": {
        "label": "Water (20 °C)",
        "category": "fluid",
        "domain_tags": ["cfd", "thermal", "acoustics"],
        "properties": {
            "density": "998.2[kg/m^3]",
            "dynamicviscosity": "1.002e-3[Pa*s]",
            "thermalconductivity": "0.598[W/(m*K)]",
            "heatcapacity": "4184[J/(kg*K)]",
            "soundspeed": "1481[m/s]",
            "relpermittivity": "80.1",
        },
    },
    "air_20c": {
        "label": "Air (20 °C, 1 atm)",
        "category": "gas",
        "domain_tags": ["cfd", "thermal", "acoustics", "em"],
        "properties": {
            "density": "1.204[kg/m^3]",
            "dynamicviscosity": "1.825e-5[Pa*s]",
            "thermalconductivity": "0.0257[W/(m*K)]",
            "heatcapacity": "1005[J/(kg*K)]",
            "soundspeed": "343[m/s]",
            "relpermittivity": "1.0006",
            "relpermeability": "1",
        },
    },
    "silicone_oil_100cst": {
        "label": "Silicone Oil (100 cSt, 25 °C)",
        "category": "fluid",
        "domain_tags": ["cfd", "thermal", "fsi"],
        "properties": {
            "density": "960[kg/m^3]",
            "dynamicviscosity": "0.096[Pa*s]",
            "thermalconductivity": "0.15[W/(m*K)]",
            "heatcapacity": "1510[J/(kg*K)]",
            "relpermittivity": "2.7",
        },
    },
    "silicone_oil_1000cst": {
        "label": "Silicone Oil (1000 cSt, 25 °C)",
        "category": "fluid",
        "domain_tags": ["cfd", "thermal", "fsi"],
        "properties": {
            "density": "970[kg/m^3]",
            "dynamicviscosity": "0.97[Pa*s]",
            "thermalconductivity": "0.16[W/(m*K)]",
            "heatcapacity": "1510[J/(kg*K)]",
            "relpermittivity": "2.75",
        },
    },
}


def list_material_presets(query: str = "", category: str = "") -> dict[str, Any]:
    q = (query or "").strip().lower()
    cat = (category or "").strip().lower()
    hits: dict[str, Any] = {}
    for key, spec in MATERIAL_PRESETS.items():
        if cat and cat not in spec["category"].lower():
            continue
        blob = f"{key} {spec['label']} {spec['category']} {' '.join(spec['domain_tags'])} {' '.join(spec['properties'].keys())}".lower()
        if q and q not in blob:
            continue
        hits[key] = spec
    return {
        "count": len(hits),
        "categories": sorted({v["category"] for v in MATERIAL_PRESETS.values()}),
        "materials": hits,
    }


def get_material_preset(name: str) -> dict[str, Any]:
    key = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key not in MATERIAL_PRESETS:
        raise ComsolMCPError(
            E_INVALID_ARGUMENT,
            f"Unknown material preset '{name}'.",
            hint=f"Available presets: {', '.join(sorted(MATERIAL_PRESETS.keys()))}",
        )
    return {"preset": key, **MATERIAL_PRESETS[key]}
