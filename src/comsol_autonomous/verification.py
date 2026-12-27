"""Automated scientific verification: mesh convergence (GCI), batch sweeps, and Model-as-Code diff."""

from __future__ import annotations

import asyncio
import csv
import difflib
import itertools
import json
import math
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .batch_runner import BatchJobManager, check_csv_gate
from .protocol import (
    ComsolMCPError,
    E_CONVERGENCE_STUDY_FAILED,
    E_DIFF_FAILED,
    E_INVALID_ARGUMENT,
    E_SWEEP_FAILED,
    resolve_safe_path,
)

if TYPE_CHECKING:
    from .engine import SimulationBackend


def _extract_scalar(res_dict: dict[str, Any], stat: str = "mean") -> float | None:
    if "scalar_value" in res_dict and res_dict["scalar_value"] is not None:
        return float(res_dict["scalar_value"])
    payload = res_dict.get("result")
    if isinstance(payload, dict) and payload.get("_type") == "ndarray":
        val = payload.get(stat)
        return float(val) if val is not None else None
    if isinstance(payload, (int, float)):
        return float(payload)
    return None


async def run_mesh_convergence_study(
    backend: SimulationBackend,
    name: str,
    expression: str | None = None,
    unit: str | None = None,
    derived_value_spec: dict[str, Any] | None = None,
    hauto_levels: list[int] | None = None,
    hmax_values: list[str | float] | None = None,
    study_tag: str | None = None,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    dataset: str | None = None,
    stat: str = "mean",
    save_csv: str | None = None,
) -> dict[str, Any]:
    """Run coarse-to-fine mesh convergence analysis with Richardson extrapolation and Roache GCI."""
    if not expression and not derived_value_spec:
        raise ComsolMCPError(
            E_CONVERGENCE_STUDY_FAILED,
            "Provide either 'expression' or 'derived_value_spec' as the scalar observable.",
        )

    schedule: list[dict[str, Any]] = []
    if hmax_values:
        for hv in hmax_values:
            schedule.append({"label": f"hmax={hv}", "hauto": 5, "hmax": hv})
    else:
        levels = hauto_levels if hauto_levels else [8, 7, 6]
        for lv in levels:
            schedule.append({"label": f"hauto={int(lv)}", "hauto": int(lv), "hmax": None})

    if len(schedule) < 2:
        raise ComsolMCPError(E_CONVERGENCE_STUDY_FAILED, "At least 2 mesh levels are required.")

    rows: list[dict[str, Any]] = []
    for item in schedule:
        mesh_res = await backend.mesh_build(
            name=name,
            comp_tag=comp_tag,
            mesh_tag=mesh_tag,
            hauto=item["hauto"],
            hmax=item["hmax"],
        )
        solve_res = await backend.study_solve(name=name, study_tag=study_tag)
        if derived_value_spec:
            dv = await backend.results_derived_value(name=name, **derived_value_spec)
            obs = _extract_scalar(dv)
        else:
            ev = await backend.results_evaluate(
                name=name,
                expression=str(expression),
                unit=unit,
                dataset=dataset,
            )
            obs = _extract_scalar(ev, stat=stat)

        n_elem = int(mesh_res.get("num_elements") or 0)
        vol = mesh_res.get("volume")
        h_eff = (float(vol) / n_elem) ** (1.0 / 3.0) if (vol and n_elem > 0 and vol > 0) else (n_elem ** (-1.0 / 3.0) if n_elem > 0 else None)
        rows.append(
            {
                "label": item["label"],
                "num_elements": n_elem,
                "min_quality": mesh_res.get("min_quality"),
                "h_eff": h_eff,
                "solve_wall_s": solve_res.get("wall_seconds"),
                "observable": obs,
                "rel_change_pct": None,
            }
        )

    # Sort coarse -> fine (ascending num_elements)
    rows.sort(key=lambda r: r["num_elements"])
    for idx in range(1, len(rows)):
        prev_v = rows[idx - 1]["observable"]
        cur_v = rows[idx]["observable"]
        if prev_v is not None and cur_v is not None:
            denom = max(abs(cur_v), 1e-15)
            rows[idx]["rel_change_pct"] = round(100.0 * abs(cur_v - prev_v) / denom, 6)

    gci_info: dict[str, Any] = {"available": False}
    if len(rows) >= 3:
        coarse, mid, fine = rows[-3], rows[-2], rows[-1]
        f3, f2, f1 = coarse["observable"], mid["observable"], fine["observable"]
        h3, h2, h1 = coarse["h_eff"], mid["h_eff"], fine["h_eff"]
        if None not in (f1, f2, f3, h1, h2, h3) and h1 > 0 and h2 > h1 and h3 > h2:
            r21 = h2 / h1
            r32 = h3 / h2
            e21 = f2 - f1
            e32 = f3 - f2
            denom_f1 = max(abs(f1), 1e-15)
            if abs(e21) < 1e-12 * denom_f1:
                gci_info = {
                    "available": True,
                    "converged_exact": True,
                    "r21": round(r21, 4),
                    "r32": round(r32, 4),
                    "observed_order_p": None,
                    "richardson_estimate": f1,
                    "gci_fine_pct": 0.0,
                    "note": "Fine and medium grids agree to near machine/tolerance precision.",
                }
            elif abs(e32) > 1e-15 and (e32 / e21) > 0:
                p_raw = abs(math.log(abs(e32 / e21)) / math.log(r21))
                p_obs = max(0.5, min(p_raw, 6.0))
                fs = 1.25
                gci_fine = 100.0 * fs * abs(e21 / denom_f1) / max(r21 ** p_obs - 1.0, 1e-6)
                f_ext = (r21 ** p_obs * f1 - f2) / max(r21 ** p_obs - 1.0, 1e-6)
                gci_info = {
                    "available": True,
                    "converged_exact": False,
                    "r21": round(r21, 4),
                    "r32": round(r32, 4),
                    "observed_order_p": round(p_obs, 3),
                    "richardson_estimate": round(f_ext, 8),
                    "gci_fine_pct": round(gci_fine, 6),
                    "safety_factor_fs": fs,
                }
            else:
                gci_info = {
                    "available": True,
                    "converged_exact": False,
                    "r21": round(r21, 4),
                    "r32": round(r32, 4),
                    "richardson_estimate": f1,
                    "gci_fine_pct": round(100.0 * 1.25 * abs(e21 / denom_f1), 6),
                    "note": "Oscillatory difference between coarse/medium/fine; reported conservative relative GCI estimate.",
                }

    csv_info = None
    if save_csv:
        out_p = resolve_safe_path(save_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["label", "num_elements", "min_quality", "h_eff", "solve_wall_s", "observable", "rel_change_pct"]
        with out_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        csv_info = {"path": str(out_p), "rows": len(rows)}

    return {
        "model_name": name,
        "observable": derived_value_spec or {"expression": expression, "unit": unit, "stat": stat},
        "levels": rows,
        "gci": gci_info,
        "csv_saved": csv_info,
    }


async def run_parametric_sweep_batch(
    batch_manager: BatchJobManager,
    input_file: str,
    param_grid: dict[str, list[Any]],
    output_dir: str,
    cores_per_job: int = 2,
    max_parallel: int = 2,
    renderer: str = "sw",
    study: str | None = None,
    nosave: bool = False,
    csv_gate_rules: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
    max_cases: int = 64,
    poll_interval: float = 1.0,
    timeout_per_job: int = 1800,
) -> dict[str, Any]:
    """Expand a parameter Cartesian grid and execute headless comsol batch jobs with bounded concurrency."""
    if not param_grid or not isinstance(param_grid, dict):
        raise ComsolMCPError(E_INVALID_ARGUMENT, "param_grid must be a non-empty dict of {param: [values]}.")
    keys = list(param_grid.keys())
    value_lists = [list(param_grid[k]) for k in keys]
    if any(len(v) == 0 for v in value_lists):
        raise ComsolMCPError(E_INVALID_ARGUMENT, "Every parameter list in param_grid must be non-empty.")

    combos = list(itertools.product(*value_lists))
    if len(combos) > int(max_cases):
        raise ComsolMCPError(
            E_SWEEP_FAILED,
            f"Parameter grid expands to {len(combos)} cases, exceeding max_cases={max_cases}.",
            hint="Reduce grid size or raise max_cases explicitly.",
        )

    out_root = resolve_safe_path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, int(max_parallel)))

    async def _run_one(idx: int, vals: tuple[Any, ...]) -> dict[str, Any]:
        async with sem:
            case_name = f"case_{idx:03d}"
            case_dir = out_root / case_name
            case_dir.mkdir(parents=True, exist_ok=True)
            pname = ",".join(keys)
            plist = ",".join(str(v) for v in vals)
            out_mph = None if nosave else str(case_dir / f"{case_name}.mph")
            job = await batch_manager.start_batch(
                input_file=input_file,
                output_file=out_mph,
                cores=cores_per_job,
                renderer=renderer,
                nosave=nosave,
                study=study,
                pname=pname,
                plist=plist,
                extra_args=extra_args,
                cwd=str(case_dir),
                job_name=case_name,
            )
            job_id = job["job_id"]
            t0 = time.monotonic()
            status = job
            while status["status"] == "running":
                if time.monotonic() - t0 > timeout_per_job:
                    await batch_manager.cancel_job(job_id)
                    status = await batch_manager.get_status(job_id, tail_lines=20)
                    break
                await asyncio.sleep(max(0.2, float(poll_interval)))
                status = await batch_manager.get_status(job_id, tail_lines=10)

            gate_res = None
            if csv_gate_rules and status["status"] == "completed":
                csv_candidates = sorted(case_dir.glob("*.csv"))
                if csv_candidates:
                    gate_res = check_csv_gate(str(csv_candidates[0]), csv_gate_rules)

            return {
                "case": case_name,
                "params": dict(zip(keys, vals)),
                "job_id": job_id,
                "status": status["status"],
                "returncode": status["returncode"],
                "wall_seconds": status["wall_seconds"],
                "output_file": out_mph,
                "log_path": status["log_path"],
                "gate_passed": gate_res["passed"] if gate_res else None,
            }

    results = await asyncio.gather(*(_run_one(i, c) for i, c in enumerate(combos)))
    passed = sum(1 for r in results if r["status"] == "completed" and (r["gate_passed"] is not False))

    summary_json = out_root / "sweep_summary.json"
    summary_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_csv = out_root / "sweep_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["case", *keys, "job_id", "status", "returncode", "wall_seconds", "gate_passed", "output_file"]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in ("case", "job_id", "status", "returncode", "wall_seconds", "gate_passed", "output_file")}
            row.update(r["params"])
            w.writerow(row)

    return {
        "total_cases": len(results),
        "completed_ok": passed,
        "failed_or_gated": len(results) - passed,
        "summary_json": str(summary_json),
        "summary_csv": str(summary_csv),
        "cases": results,
    }


async def diff_models_java(
    backend: SimulationBackend,
    name: str,
    baseline_java_path: str | None = None,
    other_model_name: str | None = None,
    context_lines: int = 3,
) -> dict[str, Any]:
    """Export model(s) to Java code and compute a bounded unified diff (Model-as-Code)."""
    if not baseline_java_path and not other_model_name:
        raise ComsolMCPError(
            E_DIFF_FAILED,
            "Provide either 'baseline_java_path' or 'other_model_name' to diff against.",
        )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        target_java = tmp_dir / f"{name}_current.java"
        await backend.model_save(name, str(target_java), format="java")
        target_lines = target_java.read_text(encoding="utf-8", errors="replace").splitlines()

        if other_model_name:
            base_java = tmp_dir / f"{other_model_name}_baseline.java"
            await backend.model_save(other_model_name, str(base_java), format="java")
            base_label = f"{other_model_name}.java"
        else:
            base_java = resolve_safe_path(str(baseline_java_path), must_exist=True)
            base_label = base_java.name
        base_lines = base_java.read_text(encoding="utf-8", errors="replace").splitlines()

    diff_lines = list(
        difflib.unified_diff(
            base_lines,
            target_lines,
            fromfile=base_label,
            tofile=f"{name}.java",
            n=max(0, int(context_lines)),
            lineterm="",
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    max_lines = 300
    truncated = len(diff_lines) > max_lines
    return {
        "model_name": name,
        "baseline": base_label,
        "changed": len(diff_lines) > 0,
        "added_lines": added,
        "removed_lines": removed,
        "diff_lines_count": len(diff_lines),
        "truncated": truncated,
        "unified_diff": "\n".join(diff_lines[:max_lines]),
    }
