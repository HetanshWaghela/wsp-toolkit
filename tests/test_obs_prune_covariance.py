"""`obs-prune` must use the covariance it documents: embedding plus every earlier residual writer, for MLP and attention."""
from __future__ import annotations

import itertools

import numpy as np

import wsp_toolkit as wsp
from wsp_toolkit.tool_ops import tool_obs_prune

D, M, V, LAYERS = 16, 32, 64, 3
P = "model.layers.{}."


def _checkpoint(path, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = {"model.embed_tokens.weight": rng.normal(size=(V, D))}
    for i in range(LAYERS):
        p = P.format(i)
        # Writers put most of their energy into a few directions, so the residual is far from isotropic.
        t[p + "self_attn.o_proj.weight"] = 3.0 * rng.normal(size=(D, 2)) @ rng.normal(size=(2, D))
        t[p + "mlp.down_proj.weight"] = 3.0 * rng.normal(size=(D, 2)) @ rng.normal(size=(2, M))
        for q in ("q_proj", "k_proj", "v_proj"):
            t[p + f"self_attn.{q}.weight"] = rng.normal(size=(D, D))
        t[p + "mlp.gate_proj.weight"], t[p + "mlp.up_proj.weight"] = rng.normal(size=(M, D)), rng.normal(size=(M, D))
        t[p + "input_layernorm.weight"] = rng.uniform(-0.5, 0.5, D)
        t[p + "post_attention_layernorm.weight"] = rng.uniform(-0.5, 0.5, D)
    t["other.weight"] = rng.normal(size=(8, D))
    t = {k: v.astype(np.float32) for k, v in t.items()}
    np.savez(path, **t)
    return t


def _expected_cov(t, layer: int, mlp: bool) -> np.ndarray:
    writers = [t[P.format(i) + n] for i in range(layer) for n in ("self_attn.o_proj.weight", "mlp.down_proj.weight")]
    if mlp:
        writers.append(t[P.format(layer) + "self_attn.o_proj.weight"])
    norm = "post_attention_layernorm.weight" if mlp else "input_layernorm.weight"
    return wsp.residual_covariance_matrix(t["model.embed_tokens.weight"], writers, t[P.format(layer) + norm], zero_centered_norm=True)


def _run(tmp_path, params):
    t = _checkpoint(tmp_path / "m.npz")
    res = tool_obs_prune(str(tmp_path / "m.npz"), params, str(tmp_path / "d.npz"))
    with np.load(tmp_path / "d.npz") as z:
        return t, {r["param"]: r.get("covariance") for r in res["results"]}, {k: z[k] for k in z.files}


def _magnitude(w):
    out = w.copy().reshape(len(w), -1, 4)
    np.put_along_axis(out, np.argsort(np.abs(out), axis=-1)[..., :2], 0.0, axis=-1)
    return out.reshape(w.shape)


def test_covariance_includes_every_earlier_writer(tmp_path):
    names = [P.format(l) + n for l in (0, 2) for n in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "self_attn.q_proj.weight")]
    t, source, d = _run(tmp_path, names)
    for n in names:
        layer, mlp = int(n.split(".")[2]), ".mlp." in n
        want = wsp.block_2_4_obs_prune(t[n], _expected_cov(t, layer, mlp))["delta_w"]
        assert np.allclose(d[n], want, atol=1e-5), n
        assert source[n] == "residual", n


def test_down_proj_covariance_goes_through_the_swiglu(tmp_path):
    n = P.format(2) + "mlp.down_proj.weight"
    t, source, d = _run(tmp_path, [n])
    p = P.format(2) + "mlp."
    h = wsp.swiglu_block4_covariance(t[p + "gate_proj.weight"], t[p + "up_proj.weight"], _expected_cov(t, 2, True))
    assert np.allclose(d[n], wsp.block_2_4_obs_prune(t[n], h)["delta_w"], atol=1e-4)
    assert source[n] == "residual_through_swiglu"


def test_attention_is_not_silently_magnitude_pruned(tmp_path):
    n = P.format(2) + "self_attn.q_proj.weight"
    t, _, d = _run(tmp_path, [n])
    assert not np.allclose(t[n] + d[n], _magnitude(t[n]))


def test_missing_covariance_is_reported(tmp_path):
    t, source, d = _run(tmp_path, ["other.weight"])
    assert source["other.weight"] == "identity"
    assert np.allclose(t["other.weight"] + d["other.weight"], _magnitude(t["other.weight"]), atol=1e-6)


def test_obs_matches_least_squares_on_every_mask():
    """Independent check of the solver: the best 2-of-4 mask with refitted weights, found by brute force."""
    rng = np.random.default_rng(1)
    w, a = rng.normal(size=(5, 8)), rng.normal(size=(200, 8)) @ rng.normal(size=(8, 8))
    h = a.T @ a / len(a)
    res = wsp.block_2_4_obs_prune(w, h, ridge_frac=0.0)
    got, best_total = w + res["delta_w"], 0.0
    for r, g in itertools.product(range(5), (0, 4)):
        hb, best = h[g:g + 4, g:g + 4], (np.inf, None)
        for keep in itertools.combinations(range(4), 2):
            k = list(keep)
            x = np.zeros(4)
            x[k] = np.linalg.solve(hb[np.ix_(k, k)], hb[k] @ w[r, g:g + 4])
            e = x - w[r, g:g + 4]
            best = min(best, (float(e @ hb @ e), tuple(x)))
        best_total += best[0]
        assert np.allclose(got[r, g:g + 4], best[1], atol=1e-4)
    assert np.isclose(res["quad_loss"], best_total, rtol=1e-3)
