"""Matter power spectrum tools: linear and nonlinear P(k) from seven
backends, plus arithmetic composition of server CSVs."""

import numpy as np
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, validate_call

from ..common import (ArtifactResult, downsample_columns, k_grid, param_slug,
                      read_csv, resolve_outdir, summary_stats,
                      unity_crossings, varied_label, write_csv)
from . import backends

__all__ = ["compute_linear_pk", "compute_nonlinear_pk", "compose_spectra"]

LinearBackend = Literal["camb", "syren", "baccoemu"]
NonlinearBackend = Literal["camb_hmcode", "syren_halofit", "baccoemu",
                           "euclidemu2", "csst", "gokunemu", "miratitan"]

_DEFAULTS = {"Om": 0.31, "Ob": 0.049, "h": 0.67, "ns": 0.965, "As": 2.1e-9,
             "sigma8": None, "mnu": 0.0, "w0": -1.0, "wa": 0.0}

_SIGMA8_BACKENDS = {"syren", "syren_halofit", "baccoemu", "miratitan"}

# HPC dispatch manifest (collected by mcp_server.dispatch.export_dispatch_pack).
# One entry per pip-installable backend: the same kernel function, with that
# backend's node-side requirements. numpy/scipy/pydantic come from the tools/
# package import chain (tools.common defines the pydantic result model).
# csst is local-only: it needs the vendored numpy-2 patch in external/.
_BASE_PIP_DEPS = ["numpy", "scipy", "pydantic"]
_KIND_OF = {"camb": "linear", "syren": "linear", "camb_hmcode": "nonlinear",
            "syren_halofit": "nonlinear", "euclidemu2": "nonlinear",
            "gokunemu": "nonlinear", "miratitan": "nonlinear"}
DISPATCH_KERNELS = {
    f"compute_pk_{backend}": {
        "function": "pk.backends.compute_pk",
        "args_shape": "{'kind': " + ("'linear'|'nonlinear'" if backend == "baccoemu" else repr(_KIND_OF[backend]))
                      + f", 'backend': {backend!r}, 'params': {{Om, Ob, h, ns, As, sigma8|None, mnu, w0, wa}}, "
                      "'k': [k in h/Mpc], 'z': float}",
        "pip_deps": _BASE_PIP_DEPS + list(deps),
        # torch alone can take minutes to install into a fresh job env
        "duration_hint_s": 1200 if backend == "gokunemu" else 600,
        "returns": "P(k) as a list on the input k grid, (Mpc/h)^3",
    }
    for backend, deps in backends.DISPATCH_PIP_DEPS.items()
}

# Hard upper k-limits of the nonlinear emulators [h/Mpc]. Checked before the
# call so the agent gets an actionable message, not an upstream traceback.
NONLINEAR_K_MAX = {"baccoemu": 4.9, "euclidemu2": 9.4, "csst": 10.0,
                   "gokunemu": 10.0}


def _params(Om, Ob, h, ns, As, sigma8, mnu, w0, wa):
    return {"Om": Om, "Ob": Ob, "h": h, "ns": ns, "As": As,
            "sigma8": sigma8, "mnu": mnu, "w0": w0, "wa": wa}


def _run(kind, backend, params, k, z, output_dir, return_data) -> ArtifactResult:
    from mcp_server.dispatch import remote_site, run_kernel  # lazy: server-only

    k_limit = NONLINEAR_K_MAX.get(backend) if kind == "nonlinear" else None
    if k_limit is not None and k[-1] > k_limit:
        raise ValueError(
            f"k_max={k[-1]:g} h/Mpc exceeds the {backend} emulator limit of "
            f"{k_limit:g} h/Mpc. Lower k_max to <= {k_limit:g}, or use a "
            "backend that reaches further (euclidemu2 9.4, csst/gokunemu 10, "
            "camb_hmcode/syren_halofit unrestricted).")

    site = remote_site()
    if site:
        deps = backends.DISPATCH_PIP_DEPS.get(backend)
        if deps is None:
            raise ValueError(
                f"Backend {backend!r} cannot run on {site}: it needs the "
                "vendored patches in external/ (see ENVIRONMENT.md), which "
                "pip cannot install on a compute node. Use set_dispatch"
                "('local') for this backend, or pick a dispatchable one.")
        entry = DISPATCH_KERNELS[f"compute_pk_{backend}"]
        result = run_kernel(
            entry["function"],
            {"kind": kind, "backend": backend, "params": params,
             "k": k.tolist(), "z": z},
            pip_deps=entry["pip_deps"],
            duration=entry["duration_hint_s"],
        )
        pk = np.asarray(result["result"], dtype=float)
        computed_on = result.get("host", site)
    else:
        table = backends.LINEAR_BACKENDS if kind == "linear" else backends.NONLINEAR_BACKENDS
        pk = table[backend](params, k, z)
        computed_on = "local"

    box_params = dict(params)
    if backend in _SIGMA8_BACKENDS and box_params.get("sigma8") is None:
        box_params["sigma8"] = backends._resolve_sigma8(params)
    in_box, warnings = backends.check_box(backend, box_params, z)

    shown = {p: v for p, v in params.items() if v is not None}
    label = varied_label(f"{backend} {kind} z={z:g}", shown, _DEFAULTS)
    columns = {"k_h_per_Mpc": k, "Pk_Mpc_over_h_cubed": pk}
    outdir = resolve_outdir(output_dir)
    path = outdir / f"pk_{kind}_{backend}_z{z:g}_{param_slug(shown)}.csv"
    write_csv(path, columns,
              [f"label: {label}", "quantity: power_spectrum",
               f"variant: {kind}", "units: k [h/Mpc], Pk [(Mpc/h)^3]",
               f"backend: {backend}", f"z: {z:g}", f"params: {shown}"])

    metadata = {
        "backend": backend, "z": z, "params": shown,
        "computed_on": computed_on,
        "in_training_box": in_box, "extrapolation_warnings": warnings,
        "units": {"k": "h/Mpc", "Pk": "(Mpc/h)^3"},
        "sigma8_convention": "sigma8 is sigma8(z=0); the spectrum is evolved to z",
        "stats": summary_stats(k, pk, "k", "Pk"),
    }
    if return_data:
        metadata["data"] = downsample_columns(columns)
    message = (f"Computed {kind} P(k) with {backend} at z={z:g} "
               f"({len(k)} points, k = {k[0]:.4g}..{k[-1]:.4g} h/Mpc"
               + (f", on {computed_on}" if computed_on != "local" else "")
               + ").")
    if warnings:
        message += " WARNING: outside training box — " + "; ".join(warnings)
    return ArtifactResult(status="success", files=[str(path)],
                          message=message, metadata=metadata)


@validate_call
def compute_linear_pk(
    output_dir: Annotated[str, Field(min_length=1)],
    backend: LinearBackend = "syren",
    Om: Annotated[float, Field(ge=0.15, le=0.5, description="Total matter density Omega_m")] = 0.31,
    Ob: Annotated[float, Field(ge=0.03, le=0.07)] = 0.049,
    h: Annotated[float, Field(ge=0.5, le=0.9)] = 0.67,
    ns: Annotated[float, Field(ge=0.85, le=1.1)] = 0.965,
    As: Annotated[float, Field(ge=1e-9, le=4e-9)] = 2.1e-9,
    sigma8: Annotated[float | None, Field(ge=0.5, le=1.2, description="sigma8 at z=0 (the spectrum is evolved to the requested z). If set, overrides As for backends parameterized by sigma8 (syren, baccoemu); if unset it is derived from As with CAMB.")] = None,
    mnu: Annotated[float, Field(ge=0.0, le=0.5, description="Sum of neutrino masses in eV")] = 0.0,
    w0: Annotated[float, Field(ge=-1.5, le=-0.5)] = -1.0,
    wa: Annotated[float, Field(ge=-0.7, le=0.5)] = 0.0,
    k_min: Annotated[float, Field(ge=1e-4)] = 0.001,
    k_max: Annotated[float, Field(le=50.0)] = 5.0,
    n_points: Annotated[int, Field(ge=10, le=2000)] = 300,
    z: Annotated[float, Field(ge=0.0, le=10.0)] = 0.0,
    return_data: Annotated[bool, Field(description="Include a downsampled (<=80 point) copy of the arrays in metadata.data, for clients that cannot fetch the CSV.")] = False,
) -> ArtifactResult:
    """Compute a LINEAR matter power spectrum P(k) and write it to CSV.

    Backends: "syren" (closed-form Bartlett et al. fit, microseconds, ~0.2%),
    "camb" (exact Boltzmann solve, ~1 s), "baccoemu" (NN emulator, note it
    treats the given Om/sigma8 as cold-matter quantities — exact for mnu=0).
    Convention: sigma8 always means sigma8(z=0); the returned spectrum is
    evolved to the requested z. Each response reports in_training_box and
    quotable summary stats; set return_data=true to also get the arrays
    inline. Output columns: k [h/Mpc], P(k) [(Mpc/h)^3]. Pass the returned
    file path to other tools — never copy full arrays between tools.

    When dispatch is set to an HPC site (set_dispatch tool), the backend
    runs on a facility compute node (one job per call, minutes); the CSV is
    still written locally, so downstream tools are unaffected.
    """
    return _run("linear", backend,
                _params(Om, Ob, h, ns, As, sigma8, mnu, w0, wa),
                k_grid(k_min, k_max, n_points), z, output_dir, return_data)


@validate_call
def compute_nonlinear_pk(
    output_dir: Annotated[str, Field(min_length=1)],
    backend: NonlinearBackend = "baccoemu",
    Om: Annotated[float, Field(ge=0.15, le=0.5)] = 0.31,
    Ob: Annotated[float, Field(ge=0.03, le=0.07)] = 0.049,
    h: Annotated[float, Field(ge=0.5, le=0.9)] = 0.67,
    ns: Annotated[float, Field(ge=0.85, le=1.1)] = 0.965,
    As: Annotated[float, Field(ge=1e-9, le=4e-9)] = 2.1e-9,
    sigma8: Annotated[float | None, Field(ge=0.5, le=1.2, description="sigma8 at z=0; see compute_linear_pk for the convention.")] = None,
    mnu: Annotated[float, Field(ge=0.0, le=0.5)] = 0.0,
    w0: Annotated[float, Field(ge=-1.5, le=-0.5)] = -1.0,
    wa: Annotated[float, Field(ge=-0.7, le=0.5)] = 0.0,
    k_min: Annotated[float, Field(ge=1e-3)] = 0.01,
    k_max: Annotated[float, Field(le=10.0, description="Backend k-limits: baccoemu 4.9, euclidemu2 9.4, csst/gokunemu 10; the default works everywhere.")] = 4.5,
    n_points: Annotated[int, Field(ge=10, le=2000)] = 300,
    z: Annotated[float, Field(ge=0.0, le=3.0)] = 0.0,
    return_data: Annotated[bool, Field(description="Include downsampled arrays in metadata.data.")] = False,
) -> ArtifactResult:
    """Compute a NONLINEAR matter power spectrum P(k) and write it to CSV.

    Backends and their niches:
    - "baccoemu": NN boost x linear, 1-2% to k=5, z<=1.5 (default)
    - "euclidemu2": Euclid boost x CAMB linear, ~1% to k=10, nu-w0waCDM
    - "csst": Kun-suite GP, 1% to k=10, z<=2
    - "gokunemu": widest 10-parameter space (w0waCDM + mnu)
    - "miratitan": Mira-Titan IV / CosmicEmu (via pyccl), 2-3%, the
      Moran et al. 2022 HACC suite — pairs with the miratitan HMF backend;
      narrowest parameter box (sigma8 0.7-0.9, z <= 2), check the response's
      in_training_box
    - "camb_hmcode": HMcode-2020 halo model (~2.5%, any cosmology)
    - "syren_halofit": closed-form, fastest, ~1%

    The schema accepts the UNION of all backend ranges so backends can be
    compared; each response then reports in_training_box for the specific
    backend and lists any extrapolation warnings — check them before using
    the numbers. Running several backends at one cosmology and comparing
    with plot_emulator_curves is the recommended production cross-check.
    Output: k [h/Mpc], P(k) [(Mpc/h)^3].

    When dispatch is set to an HPC site (set_dispatch tool), the backend
    runs on a facility compute node (one job per call, minutes; "csst"
    needs vendored patches and stays local-only); the CSV is still written
    locally, so downstream tools are unaffected.
    """
    return _run("nonlinear", backend,
                _params(Om, Ob, h, ns, As, sigma8, mnu, w0, wa),
                k_grid(k_min, k_max, n_points), z, output_dir, return_data)


@validate_call
def compose_spectra(
    spectrum_files: Annotated[list[str], Field(min_length=2, max_length=6, description="CSV files written by this server's tools. The first file defines the output k-grid.")],
    output_dir: Annotated[str, Field(min_length=1)],
    op: Literal["multiply", "divide", "ratio"] = "multiply",
    output_name: Annotated[str | None, Field(description="Optional output file stem (default derives from inputs).")] = None,
    return_data: Annotated[bool, Field(description="Include downsampled arrays in metadata.data.")] = False,
) -> ArtifactResult:
    """Combine spectra/boost/suppression CSVs arithmetically on a common grid.

    The server-side way to build composed quantities: e.g. multiply a
    gravity-only nonlinear P(k) by a baryonic suppression, or divide two
    P(k) files to get their ratio ("divide" and "ratio" are synonyms).
    Later files are interpolated onto the FIRST file's k-grid; the overlap
    must cover at least half of that grid, and inputs recorded at different
    redshifts are refused (recompute at a common z), otherwise the call errors.
    Provenance (input files, their quantities and labels) is written into
    the output header and metadata. For dimensionless results (boost x
    suppression, ratios) metadata.unity_crossings_k lists the k where the
    result crosses 1 — e.g. where an MG boost and baryonic suppression
    cancel. Use this instead of ever multiplying numbers client-side.
    """
    curves = []
    for path_str in spectrum_files:
        header, cols = read_csv(path_str)
        names = list(cols.keys())
        curves.append({"path": path_str, "header": header,
                       "x": cols[names[0]], "y": cols[names[1]],
                       "quantity": header.get("quantity", "unknown"),
                       "label": header.get("label", Path(path_str).stem)})

    # B(z=0) x S(z=0.5) is always a bug, and nothing downstream can tell.
    redshifts = {c["path"]: c["header"]["z"] for c in curves if "z" in c["header"]}
    if len({float(z) for z in redshifts.values()}) > 1:
        listing = "; ".join(f"{Path(p).name}: z={z}" for p, z in redshifts.items())
        raise ValueError(f"Inputs are at different redshifts ({listing}). "
                         "Recompute them at a common z before composing.")
    shared_z = next(iter(redshifts.values()), None)

    x = curves[0]["x"]
    result = np.array(curves[0]["y"], dtype=float)
    for c in curves[1:]:
        lo, hi = max(x.min(), c["x"].min()), min(x.max(), c["x"].max())
        overlap = np.mean((x >= lo) & (x <= hi))
        if overlap < 0.5:
            raise ValueError(
                f"k-grids barely overlap ({overlap:.0%} of the base grid): "
                f"{c['path']} spans {c['x'].min():.3g}..{c['x'].max():.3g} vs "
                f"base {x.min():.3g}..{x.max():.3g}. Recompute on a matching grid.")
        y = np.interp(x, c["x"], c["y"], left=np.nan, right=np.nan)
        result = result * y if op == "multiply" else result / y
    keep = np.isfinite(result)

    quantities = [c["quantity"] for c in curves]
    opname = {"multiply": "x", "divide": "/", "ratio": "/"}[op]
    label = f" {opname} ".join(c["label"] for c in curves)
    # Dimensionless factors (B, S, ratios) don't change what a quantity is:
    # P(k) x S(k) is still a power spectrum; B(k) x S(k) is a pure ratio.
    dimensionless = {"boost", "suppression", "ratio", "composed"}
    dimensional = [i for i, q in enumerate(quantities) if q not in dimensionless]
    if op in ("divide", "ratio"):
        out_q, value_units = "ratio", "dimensionless"
    elif not dimensional:
        out_q = quantities[0] if len(set(quantities)) == 1 else "composed"
        value_units = "dimensionless"
    elif len(dimensional) == 1:
        out_q = quantities[dimensional[0]]
        units = curves[dimensional[0]]["header"].get("units", "")
        value_units = units.split(",")[-1].strip() if "," in units else "input units"
    else:
        out_q, value_units = "composed_product", "product of input units"

    symbol_of = {"boost": "B(k)", "suppression": "S(k)"}
    symbol = None
    if all(q in symbol_of for q in quantities):
        joiner = r"\," if op == "multiply" else "/"
        symbol = joiner.join(symbol_of[q] for q in quantities)

    stem = output_name or f"composed_{param_slug({'f': tuple(spectrum_files), 'op': op})}"
    outdir = resolve_outdir(output_dir)
    path = outdir / f"{stem}.csv"
    columns = {"k_h_per_Mpc": x[keep], "value": result[keep]}
    write_csv(path, columns,
              [f"label: {label}", f"quantity: {out_q}",
               f"units: k [h/Mpc], value [{value_units}]",
               f"op: {op}"] + ([f"symbol: {symbol}"] if symbol else []) +
              ([f"z: {shared_z}"] if shared_z is not None else []) +
              [f"input{i}: {c['path']} ({c['quantity']})"
               for i, c in enumerate(curves)])
    metadata = {"op": op, "inputs": [{"file": c["path"],
                                      "quantity": c["quantity"],
                                      "label": c["label"]} for c in curves],
                "output_quantity": out_q,
                "stats": summary_stats(x[keep], result[keep], "k", "value")}
    if out_q in dimensionless:
        metadata["unity_crossings_k"] = unity_crossings(x[keep], result[keep])
    if return_data:
        metadata["data"] = downsample_columns(columns)
    return ArtifactResult(
        status="success", files=[str(path)],
        message=f"Composed {len(curves)} files with '{op}' on "
                f"{int(keep.sum())} shared k-points.",
        metadata=metadata)


# Dispatchable compute: serialized + heartbeated by the server wrapper.
compute_linear_pk.weight = "heavy"
compute_nonlinear_pk.weight = "heavy"
