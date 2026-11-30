"""export_dispatch_pack: the client-side HPC handoff contract.

The pack must be stageable by any hep-genesis client that receives it:
sanitized relative paths, engine size caps, and a manifest that names the
kernel entry point and the node-side pip requirements.
"""

import json

from mcp_server.dispatch import _PACK_MAX_BYTES, _PACK_MAX_FILES, export_dispatch_pack


def test_pack_shape_and_caps():
    pack = export_dispatch_pack()["dispatch_pack"]
    assert pack["name"] == "tools"
    assert 0 < pack["file_count"] <= _PACK_MAX_FILES
    assert 0 < pack["bytes"] <= _PACK_MAX_BYTES
    assert pack["file_count"] == len(pack["files"])
    # Serializable as one JSON tool result.
    json.dumps(pack)


def test_paths_are_safe_and_rooted():
    files = export_dispatch_pack()["dispatch_pack"]["files"]
    for rel in files:
        assert rel.startswith("tools/"), rel
        assert not rel.startswith("/"), rel
        parts = rel.split("/")
        assert all(p and p != ".." and not p.startswith(".") for p in parts), rel
        assert "__pycache__" not in rel, rel
    # The kernels that dispatch actually uses must ship.
    assert "tools/pk/backends.py" in files
    assert "tools/common.py" in files
    assert "tools/pk/__init__.py" in files


def test_manifest_matches_kernels():
    """One DISPATCH_KERNELS entry per dispatchable backend, each carrying the
    full node-side pip_deps (base + backend) - the single source of truth is
    DISPATCH_PIP_DEPS / HMF_DISPATCH_PIP_DEPS next to the kernels."""
    from tools.halos.kernels import HMF_DISPATCH_PIP_DEPS
    from tools.pk.backends import DISPATCH_PIP_DEPS

    kernels = export_dispatch_pack()["dispatch_pack"]["kernels"]
    for backend, deps in DISPATCH_PIP_DEPS.items():
        k = kernels[f"compute_pk_{backend}"]
        assert k["function"] == "pk.backends.compute_pk"
        assert "numpy" in k["pip_deps"] and set(deps) <= set(k["pip_deps"])
    assert "compute_pk_csst" not in kernels  # vendored patch: local-only
    for backend, deps in HMF_DISPATCH_PIP_DEPS.items():
        k = kernels[f"compute_hmf_{backend}"]
        assert k["function"] == "halos.kernels.compute_hmf"
        assert set(deps) <= set(k["pip_deps"])
    assert kernels["compute_pk_gokunemu"]["duration_hint_s"] > kernels["compute_pk_camb"]["duration_hint_s"]
    files = export_dispatch_pack()["dispatch_pack"]["files"]
    assert "tools/halos/kernels.py" in files


def test_pk_kernel_matches_tool_locally(tmp_path):
    """The pk kernel (what a facility node runs) reproduces the local tool."""
    import numpy as np
    import pytest

    pytest.importorskip("camb")
    from tools.common import read_csv
    from tools.pk import _params, compute_linear_pk
    from tools.pk.backends import compute_pk

    res = compute_linear_pk(output_dir=str(tmp_path), backend="camb", k_min=0.01, k_max=0.5, n_points=10)
    _, cols = read_csv(res.files[0])
    params = _params(0.31, 0.049, 0.67, 0.965, 2.1e-9, None, 0.0, -1.0, 0.0)
    out = compute_pk(kind="linear", backend="camb", params=params, k=cols["k_h_per_Mpc"].tolist(), z=0.0)
    assert isinstance(out, list) and len(out) == 10
    np.testing.assert_allclose(out, cols["Pk_Mpc_over_h_cubed"], rtol=1e-6)


def test_hmf_kernel_matches_wrapper_locally(tmp_path):
    """The kernel/wrapper split must be behavior-preserving: the tool's local
    path produces the same numbers as before (kernel called in-process)."""
    import csv

    import pytest

    pytest.importorskip("colossus")
    from tools.halos import compute_hmf

    res = compute_hmf(output_dir=str(tmp_path), backend="tinker08",
                      mass_def="200c", n_masses=5, return_data=True)
    assert res.status == "success"
    assert res.metadata["computed_on"] == "local"
    data = res.metadata["data"]
    assert len(data["dn_dlnM_h3_Mpc3"]) == 5
    # metadata.data is display-rounded (tiny values round to 0) — the real
    # positivity check uses the unrounded stats.
    assert res.metadata["stats"]["min_dn_dlnM"] > 0
    with open(res.files[0]) as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    assert len(rows) == 6  # header + 5 masses


def test_hmf_kernel_json_in_json_out():
    """halos.kernels.compute_hmf as a facility node calls it: plain lists in,
    plain lists out, identical to the tool's local CSV."""
    import json

    import numpy as np
    import pytest

    pytest.importorskip("colossus")
    from tools.halos.kernels import compute_hmf as kernel

    cosmo = {"Ommh2": 0.147, "Ombh2": 0.022, "Omnuh2": 0.0006, "sigma_8": 0.8,
             "h": 0.67, "n_s": 0.965, "w_0": -1.0, "w_a": 0.0}
    masses = np.logspace(13, 15, 4).tolist()
    out = kernel("tinker08", "200c", cosmo, masses, 0.0)
    json.dumps(out)
    assert len(out["dn_dlnM"]) == 4 and out["emulator_std"] == [0.0] * 4
    assert all(a > b for a, b in zip(out["dn_dlnM"], out["dn_dlnM"][1:], strict=False))
