# cosmic-emulator-server

[![CI](https://github.com/HEP-KE/cosmic_emulator_server/actions/workflows/ci.yml/badge.svg)](https://github.com/HEP-KE/cosmic_emulator_server/actions/workflows/ci.yml)
`analysis` `cosmology` `HPC`  ·  part of the [HEP-KE MCP server library](https://hep-ke.github.io/hep-mcp-servers/)

Production MCP server exposing public cosmological emulators as agent tools:
matter power spectra (7 cross-validating nonlinear backends), modified gravity
(f(R), nDGP, cubic Galileon), CMB Cls (2 backends), EFTofLSS galaxy
multipoles, weak-lensing Cls, baryonic feedback (SP(k), bacco, four CAMELS
suites), halo mass function, cluster gas modeling, and Lyman-alpha P1D — 21
science tools over ~20 emulators, all CPU, millisecond-to-second evaluations.
Outputs are theory PREDICTIONS, written as CSV files that chain between tools;
the P(k) and HMF kernels can also run on DOE facilities through IRI.

Companion documents:
- [`EMULATOR_CATALOG.md`](EMULATOR_CATALOG.md) — survey of the public
  cosmological emulators this server draws from, with parameter ranges,
  unit conventions, licenses, and deployment notes
- [`ENVIRONMENT.md`](ENVIRONMENT.md) — the two environment tiers (uv core,
  full conda stack) and how the full stack is assembled, incl. three vendored
  one-line patches to upstream codes

## At a glance

| | |
|---|---|
| Category | analysis |
| Domain | cosmology |
| HPC dispatch | yes (IRI + Globus via hep-genesis): P(k) per backend, HMF |
| Skill prefix | `emulator` (`list_emulator_skills`, `load_emulator_skill`) |
| Default port | `8003` (streamable-http) |
| Hosted endpoint | https://cosmic.77-42-88-84.sslip.io/mcp |

## The science

Emulators replace expensive Boltzmann codes and N-body / hydro simulations
with fast surrogates trained on them. This server wraps them behind one set
of conventions so an agent can cross-check them against each other:

- **Matter power**: linear (CAMB, syren, bacco) and nonlinear (bacco,
  EuclidEmulator2, CSST, GokuNEmu, Mira-Titan IV / CosmicEmu, HMcode-2020 via
  CAMB, syren-halofit). The spread between nonlinear backends at one
  cosmology is the honest error bar on any emulated P(k) (`pk-crosscheck`).
- **Modified gravity**: boosts B(k) = P_MG/P_LCDM from e-MANTIS (Hu-Sawicki
  f(R)), nDGPemu and CubicGalileonEmu (with GP uncertainty), composable with
  any baseline.
- **CMB**: Capse.jl (TT/TE/EE/PP, l <= 5000) and CosmoPower-JAX (TT/TE/EE).
- **LSS**: PyBird one-loop EFTofLSS multipoles from any linear P(k);
  jax-cosmo weak-lensing convergence Cls.
- **Baryons**: suppression S(k) from SP(k), bacco and syren-baryon (TNG,
  Astrid, SIMBA, EAGLE); CRK-HACC subgrid-physics emulation (gas fractions,
  stellar mass function, baryonic P(k) ratio) with GP uncertainties.
- **Halos**: Mira-Titan HMF emulator (M200c) plus Tinker08 / Sheth-Tormen /
  Press-Schechter via colossus; picasso cluster gas-model parameters.
- **IGM**: LaCE Lyman-alpha P1D (DESI conventions, comoving Mpc).

Design principles:

- **Discovery first**: agents call `list_emulators` / `describe_emulator` to
  learn capabilities and valid parameter boxes before computing.
- **Composition**: boost-type emulators (MG, baryons, EE2) are exposed both
  raw and composed with a named baseline; metadata always records which.
- **Units normalized at the tool layer**: k [h/Mpc], P [(Mpc/h)^3], CMB Dl
  [muK^2] — with the two deliberate exceptions (Lya in comoving Mpc; Capse
  PP native) flagged in tool schemas.
- **Uncertainty surfaced**: GP emulators (cubic Galileon, subgrid, HMF)
  return their std as a CSV column, not just the mean.
- **Files, not arrays**: results flow between tools as CSV paths; only
  paths and summaries pass through the LLM context.
- **Range validation, two layers**: pydantic schemas take the union of
  backend ranges (so backends stay comparable); every response then
  reports `in_training_box` and per-backend extrapolation warnings.
- **Numbers retrievable inline**: every compute tool takes
  `return_data=true` (downsampled arrays in metadata) and always returns
  quotable summary stats — for clients that cannot fetch the artifact URL.
- **Server-side composition**: `compose_spectra` and `baryonify_pk` do the
  arithmetic between outputs with provenance; clients never multiply CSVs.

## Tools

| tool | what it does |
|---|---|
| `list_emulator_skills` / `load_emulator_skill` | server-side skills (also served as MCP prompts) |
| `list_emulators` / `describe_emulator` | registry: families, status, parameter ranges, units, accuracy, citations (aliases such as `spk`, `bacco`, `fofr`, `tinker08` accepted) |
| `convert_cosmology` | one cosmology -> the argument dicts of every family (Om/sigma8, physical densities, ln10As), CAMB-exact As <-> sigma8 |
| `compute_linear_pk` | linear P(k): camb, syren, baccoemu (dispatchable) |
| `compute_nonlinear_pk` | nonlinear P(k): camb_hmcode, syren_halofit, baccoemu, euclidemu2, csst, gokunemu, miratitan (dispatchable except csst) |
| `compose_spectra` | multiply / divide server CSVs on a shared k grid (P x B x S), with unity crossings |
| `compute_mg_boost` | MG boost B(k): fofr (e-MANTIS), ndgp, cubic_galileon (GP std) |
| `compute_mg_pk` | MG boost x a named baseline P(k) |
| `compute_cmb_cls` | CMB Dl [muK^2]: capse (TT/TE/EE/PP), cosmopower_jax (TT/TE/EE) |
| `compute_galaxy_multipoles` | PyBird one-loop EFT P0/P2/P4 from a linear P(k) CSV |
| `compute_lensing_cls` | weak-lensing convergence Cl (jax-cosmo) |
| `compute_baryon_suppression` | S(k) from spk, bacco, syren_IllustrisTNG / Astrid / SIMBA / Swift_EAGLE |
| `baryonify_pk` | apply a baryon model to an existing P(k) CSV |
| `emulate_subgrid_statistic` | CRK-HACC subgrid emulator: Pk ratio, GSMF, fGas, ... with GP std |
| `compute_hmf` | dn/dlnM: miratitan emulator or tinker08 / sheth_tormen / press_schechter (dispatchable) |
| `predict_cluster_gas_params` | picasso polytropic gas-model parameters for a halo |
| `emulate_lya_p1d` | LaCE Lyman-alpha P1D (comoving Mpc) |
| `plot_emulator_curves` | publication figures from any output CSVs (ratio panel, refuses mixed quantities unless told) |
| `scan_emulator_parameters` | run any compute tool over a 1-3 parameter grid (product or zip) in one call, with manifest + figures |
| `set_dispatch` / `get_dispatch` / `auth_status` / `export_dispatch_pack` | HPC dispatch (see Run on HPC) |

## Skills

The server carries its own skills — named multi-tool recipes in
[`skills/`](skills/) (markdown with a small frontmatter header). Any MCP
client can use them through `list_emulator_skills` / `load_emulator_skill`;
each skill is also registered as a native MCP prompt. The file format
matches common client-side skill loaders, so the same recipes can be
vendored directly into an agent framework's own skills directory.

| skill | use it to |
|---|---|
| `emulator-tour` | one representative computation per family; the demo path (was `cosmo-tour`) |
| `pk-crosscheck` | all seven nonlinear P(k) backends at one cosmology; quantifies the inter-emulator spread (the honest error bar) |
| `mg-explore` | modified-gravity boosts, parameter sweeps, composed P(k) vs the LCDM baseline |
| `baryon-budget` | baryonic-suppression envelope across models + CRK-HACC subgrid predictions with GP uncertainties |
| `mg-baryon-degeneracy` | MG boost x baryon suppression grids, cancellation scales (B*S = 1) and their spread across feedback models; factorization caveats |
| `lensing-fisher-inputs` | finite-difference lensing C_ell derivatives, step-size checks, and B/S tables for a coding-task Fisher forecast; what the server cannot compute |
| `hpc-dispatch-handoff` | run the P(k) / HMF kernels on Polaris or Perlmutter via IRI (client-side pack or server-side set_dispatch) |

## Install and run

Core tier (uv; server + pip-clean emulators: CAMB, syren, SP(k), Mira-Titan
HMF, colossus):

```bash
git clone https://github.com/HEP-KE/cosmic_emulator_server.git && cd cosmic_emulator_server
uv sync --extra emulators                # this server's own .venv from uv.lock
./run_server.sh                          # stdio (what agent clients launch)
./run_server.sh --transport streamable-http --port 8003   # URL endpoint at http://127.0.0.1:8003/mcp
```

Full tier (every emulator; what the hosted server runs):

```bash
bash scripts/setup_env.sh                 # creates conda env "cosmic-emu"
conda activate cosmic-emu
python tests/smoke_env.py                 # 18 emulator evaluations
python -m mcp_server --transport streamable-http --port 8003
```

See [ENVIRONMENT.md](ENVIRONMENT.md) for why the full stack is not in the
lock (vendored patches, GSL, install-order pins).

### Hosting

The server is designed for a plain Linux box behind a reverse proxy:

1. Clone the repo and run `scripts/setup_env.sh`.
2. Run `python tests/smoke_env.py --all` once to pre-download the deferred
   emulators' model files (~GB total) before first request.
3. Run under systemd with the HTTP transport bound to localhost, **always
   with an explicit port** (`python -m mcp_server --transport
   streamable-http --host 127.0.0.1 --port <port>`; the built-in default
   moved from 8000 to 8003 with the HEP-KE standard), and these environment
   variables (also allow writes to the service HOME's `.cache` — some
   libraries write runtime caches there):
   - `MCP_PUBLIC=1` — disable DNS-rebinding protection (only behind a
     proxy/auth)
   - `MCP_OUTPUT_ROOT=/srv/artifacts` — every tool `output_dir` is remapped
     under this directory
   - `MCP_ARTIFACT_URL=https://files.example.org` — tool results then carry
     browsable URLs for every file written
4. Put a TLS reverse proxy (e.g. Caddy) in front: one route to the server
   port, one static file server on `MCP_OUTPUT_ROOT`.
5. After every deploy, run `python tests/smoke_deploy.py <url>` — it calls
   every tool through the served path (transport + sandbox + filesystem),
   which catches failures the in-process tests cannot.

## Connect a client

Claude Code (from the repo directory, `.mcp.json` is picked up automatically):

```bash
claude mcp add emulator -- /path/to/cosmic_emulator_server/run_server.sh
# or with the full conda stack:
claude mcp add emulator -- $(conda info --base)/envs/cosmic-emu/bin/python -m mcp_server
```

or point any MCP client at the hosted endpoint
`https://cosmic.77-42-88-84.sslip.io/mcp`. Claude Desktop, Codex, ChatGPT,
Antigravity and hep-genesis-agent: see
[the library site](https://hep-ke.github.io/hep-mcp-servers/#connect).

## Run on HPC

The P(k) backends and the halo mass function can execute on DOE facilities
(ALCF Polaris, NERSC Perlmutter) through the
[hep-genesis](https://github.com/HEP-KE/hep-genesis-agent) IRI dispatch
engine. Local execution is the default and needs none of this. Kernels:
`pk.backends.compute_pk` (manifest keys `compute_pk_<backend>`, one per
pip-installable backend with its full node-side pip_deps) and
`halos.kernels.compute_hmf` (`compute_hmf_<backend>`). The
`hpc-dispatch-handoff` skill has the arguments and the step-by-step flow.

**Client-side dispatch (hosted deployments — recommended).** The server
never holds tokens, Globus endpoints, or facility config; it only hands its
kernels over. `export_dispatch_pack` returns the `tools/` package (text
files + the `DISPATCH_KERNELS` manifest: entry point, args shape, pip_deps,
walltime hint). The CLIENT — the user's hep-genesis harness — saves the
pack and dispatches it under its own credentials via its facility servers'
`run_pack_kernel` tool (or the hep-genesis sidecar's `POST /jobs` with
`pack=`). Deploying this server to a VM therefore requires NOTHING beyond
the server itself.

**Server-side dispatch (running the server on your own machine).**

```bash
pip install -e <hep-genesis-agent>/backend[iri]   # into this server's env
```

Then `set_dispatch("polaris")` (or `"perlmutter"`) makes each
`compute_linear_pk` / `compute_nonlinear_pk` / `compute_hmf` call one
facility job (the CSV is still written by this server, so downstream tools
work unchanged; `metadata.computed_on` names the host). `get_dispatch`
reports the site; `auth_status` reports facility sign-in.
`set_dispatch("local")` switches back. Do NOT use this mode on shared/hosted
deployments — one identity's credentials and allocation would serve every
client.

In both modes the `csst` backend stays local-only (it needs the vendored
patches in `external/`), and all other tool families (gravity, CMB, LSS,
baryons, cluster gas, IGM) run locally regardless of the dispatch setting.

## Development and tests

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest -m "not network and not slow"   # contract + dispatch + science tests (what CI runs)
uv run pytest -m network                       # tests that download public data (none yet)
uv run python tests/smoke_server.py            # live stdio server: lists tools and prompts
```

In the uv env, science tests whose emulator is not installed are skipped
(23 of them); in the full conda env all run:
`conda activate cosmic-emu && python -m pytest -q` (51 passed) and
`python tests/smoke_deploy.py [url]` (every tool through a live session).

The generic files (`mcp_server/` except `INSTRUCTIONS.md`, `tools/meta/`,
`tests/test_contract.py`, `tests/smoke_server.py`, CI) come from the HEP-KE
MCP server standard; do not edit them per server.

## Limitations

- Predictions are only as good as each emulator's training box: stay inside
  the ranges from `describe_emulator`; out-of-box calls are flagged
  (`in_training_box: false`) but still returned.
- Most emulators are LCDM-trained: w0/wa cannot be forwarded to the CMB
  emulators, and MG boosts assume the factorization P_MG = B x P_LCDM.
- The full stack needs the conda recipe (vendored patches, GSL); the uv tier
  covers the pip-clean core only. jaxcapse pins jax 0.4.x for the whole env.
- Deferred (installed, no tools yet): classy_sz, py21cmemu, forestflow,
  jaxeffort.
- HPC dispatch covers P(k) and HMF only; everything is fast enough locally.

## Citation and license

Code: MIT (see [LICENSE](LICENSE)). Each emulator has its own license and
paper — `describe_emulator(<name>)` returns the citation; see also
[EMULATOR_CATALOG.md](EMULATOR_CATALOG.md). Please cite the emulators you
use.
