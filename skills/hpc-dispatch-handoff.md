---
name: hpc-dispatch-handoff
description: Run this server's kernels (P(k) per backend, halo mass function) on ALCF Polaris or NERSC Perlmutter through the hep-genesis IRI engine - client-side pack export (hosted servers) or server-side set_dispatch (own machine)
---

# HPC dispatch handoff

This server holds NO facility credentials, project, workdir or environment
settings. All facility access goes through IRI (job submission) and Globus /
the IRI filesystem API (staging) via the hep-genesis engine; nothing here
writes batch scripts or opens SSH sessions. Tool names `set_dispatch`,
`get_dispatch`, `auth_status`, `export_dispatch_pack` are a cross-server
convention matched by the hep-genesis harness.

Honest scale: every emulator here answers in milliseconds to seconds
locally. Dispatch is worth it for provenance ("computed on a facility node")
or for large batches run inside a facility workflow - not for speed of a
single call.

## Kernels in this server

`export_dispatch_pack()["dispatch_pack"]["kernels"]` has one entry per
dispatchable backend; each entry carries the FULL node-side `pip_deps`
(numpy, scipy, pydantic + that backend's packages) and a `duration_hint_s`.

| manifest key | function | backends / pip extras | duration_hint_s |
|---|---|---|---|
| `compute_pk_<backend>` | `pk.backends.compute_pk` | camb, camb_hmcode (camb); syren, syren_halofit (symbolic_pofk git + camb); baccoemu; euclidemu2; miratitan (pyccl); gokunemu (torch) | 600 (gokunemu 1200) |
| `compute_hmf_<backend>` | `halos.kernels.compute_hmf` | miratitan (MiraTitanHMFemulator); tinker08 / sheth_tormen / press_schechter (colossus) | 900 |

Args (JSON):
- P(k): `{"kind": "linear"|"nonlinear", "backend": "<name>", "params": {"Om",
  "Ob", "h", "ns", "As", "sigma8" (or null), "mnu", "w0", "wa"}, "k": [k in
  h/Mpc], "z": 0.0}` -> P(k) list in (Mpc/h)^3.
- HMF: `{"backend": "<name>", "mass_def": "200c"|"200m"|"500c"|"fof",
  "cosmo": {"Ommh2", "Ombh2", "Omnuh2", "n_s", "h", "sigma_8", "w_0", "w_a"},
  "masses": [M in Msun/h], "z": 0.0, "random_seed": 0}` -> `{dn_dlnM,
  emulator_std}` (emulator_std is RELATIVE).

Use `convert_cosmology` first to get the argument dicts for both conventions
from one cosmology. The `csst` P(k) backend and every non-P(k)/HMF family
(MG, CMB, LSS, baryons, Lyman-alpha) are local-only: they need the vendored
patches or JAX/TF stacks from scripts/setup_env.sh.

## Client-side (hosted servers - recommended)

1. Call `export_dispatch_pack`. The client saves the `files` locally (do NOT
   echo their contents) and reads `kernels`.
2. On the CLIENT's facility server (hep-genesis-alcf / hep-genesis-nersc)
   call `run_pack_kernel` once per run:
   - `pack` = the saved `.../tools` directory - never a run/output directory.
   - `function`, `pip_deps` and `duration` (>= `duration_hint_s`) come from
     the chosen manifest entry (e.g. key compute_pk_baccoemu); `args` as above.
   - `artifact_dir` = the client run directory.
3. Several backends at once: submit each with `wait=False`, then
   `find_dispatched_jobs` / `collect_dispatched_job(record=...)`.
4. Verify the result's `host` field names a compute node before telling the
   user it ran on the facility.

Plotting facility results: this server cannot read the client's files, so
never pass client-side CSV paths to `plot_emulator_curves`. The kernels are
seeded and deterministic, so recomputing the same call LOCALLY here
reproduces the facility numbers exactly - do that to make the CSVs/figure,
and say the figure was rendered from an identical local recompute.

## Server-side (server runs on the user's own machine)

1. `auth_status` -> IRI and transfer tokens must be "available".
2. `set_dispatch("perlmutter" | "polaris")`. `compute_linear_pk`,
   `compute_nonlinear_pk` and `compute_hmf` (also when called through
   `scan_emulator_parameters`, limited to 6 runs remotely) then run each call
   as one facility job; the CSV is still written locally and
   `metadata.computed_on` names the facility host. Everything else stays
   local. `set_dispatch("local")` to undo.
3. Never blind-retry a failed dispatch: surface the error. A walltime
   rejection may be resubmitted ONCE with a shorter duration.

`set_dispatch` affects only this server; it never changes, and is never
changed by, other servers' dispatch state.
