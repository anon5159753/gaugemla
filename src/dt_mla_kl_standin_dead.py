import contextlib

import numpy as np

import dt_mla_kl_standin as _S

_UN = _S._UN
_ORIG = {}

def enable(log=print):
    if _ORIG:
        return
    _ORIG.update(standin=_S.standin, applied=_S.applied, stamp=_S.stamp)
    _S.standin, _S.applied, _S.stamp = standin, applied, stamp
    log("@@KLDEAD@@ dt_mla_kl_standin_dead enabled: a head whose GK is exactly zero becomes its layer's average head "
        "(mean GK of the other heads, the ramp read-out); with none, everything is the module's, bit for bit")

def dead_heads(fisher):
    GK = np.asarray(fisher[0])
    return np.linalg.norm(GK.reshape(GK.shape[0], GK.shape[1], -1), axis=-1) == 0

def patch_fisher(fisher):
    dead = dead_heads(fisher)
    GK = np.array(fisher[0], dtype=np.float64, copy=True)
    for li in np.flatnonzero(dead.any(1)):
        live = ~dead[li]
        if not live.any():
            raise RuntimeError(f"layer {li}: every head has a zero GK, there is no average head to borrow")
        GK[li, dead[li]] = GK[li, live].mean(axis=0)
    return GK, fisher[1]

def patched(fisher, stand):
    if not stand.get("dead_heads"):
        return fisher
    out = patch_fisher(fisher)
    if _S._O._digest(out) != stand["fisher_sha256"]:
        raise RuntimeError("the patched Fisher does not hash to the stand-in's fisher_sha256")
    return out

def standin(stats, fisher, model, tol=1e-2, log=print):
    dead = dead_heads(fisher)
    if not dead.any():
        return _ORIG["standin"](stats, fisher, model, tol=tol, log=log)
    L, H, Hkv, theta = _S._geometry(model)
    GK = np.asarray(fisher[0])
    P = len(theta)
    r = 2 * P
    nrep = H // Hkv
    if stats["schema"] != _S.SCHEMA or stats["nrep"] != nrep or stats["M4"].shape != (L, Hkv, P, 4, 4):
        raise ValueError(f"stats do not belong to this model: {stats['schema']}, nrep {stats['nrep']}, "
                         f"M4 {stats['M4'].shape}")
    if not np.allclose(stats["theta"], theta, rtol=0, atol=1e-12):
        raise ValueError("stats measured at different rotary frequencies")
    kv = dead.reshape(L, Hkv, nrep)
    if (kv.any(-1) != kv.all(-1)).any():
        raise RuntimeError(f"a KV head is dead in some query-head copies only: {np.argwhere(kv.any(-1) != kv.all(-1))}")
    kvdead = kv.all(-1)
    s = 1.0 / (nrep * stats["n_tok"])
    nref = np.array([[np.linalg.norm(GK[li, i][:r, :r]) for i in range(H)] for li in range(L)])
    scale = float(np.median(nref[~dead]))
    for li, j in np.argwhere(kvdead):
        b = float(np.linalg.norm(stats["Fbbr"][li, j]) * s)
        if not b <= tol * scale:
            raise RuntimeError(f"head ({li}, {j}) has an exactly-zero GK but a stand-in b of {b:.2e} "
                               f"(> {tol:g} x the median live block {scale:.2e}): b is not the Fisher's gradient")
    err = np.zeros((L, H))
    for li in range(L):
        for i in range(H):
            if dead[li, i]:
                continue
            ref = GK[li, i][:r, :r]
            err[li, i] = np.linalg.norm(stats["Fbbr"][li, i // nrep] * s - ref) / np.linalg.norm(ref)
    heads = [(int(a), int(b)) for a, b in np.argwhere(dead)]
    log(f"  stand-in: {len(heads)} head(s) with an exactly-zero GK {heads} become their layer's average head "
        f"(@@KLDEAD@@); live heads: Fbb / (n_rep n_tok) vs GK rotary block, max rel {err.max():.1e} (tol {tol:g})")
    if not err.max() <= tol:
        li, i = np.unravel_index(int(np.argmax(err)), err.shape)
        raise RuntimeError(f"the stand-in's b is not the Fisher's gradient: layer {li} head {i} off by {err.max():.2e}")
    fp = patch_fisher(fisher)
    mu = np.ones((L, Hkv, P), dtype=np.complex128)
    mu[~kvdead] = _S.commutant(stats["M4"][~kvdead], stats["c4"][~kvdead])
    MU = np.repeat(mu, nrep, axis=1)
    FAA = np.repeat(stats["Faar"], nrep, axis=1) * s
    for li, i in heads:
        FAA[li, i] = fp[0][li, i][:r, :r]
    return dict(schema=_S.SCHEMA, MU=MU, FAA=FAA, theta=theta, fisher_sha256=_S._O._digest(fp),
                standin_sha256=_S._O._digest([MU.real, MU.imag, FAA]), gk_rel_err=float(err.max()),
                dead=dead, dead_heads=heads, original_fisher_sha256=_S._O._digest(fisher))

@contextlib.contextmanager
def applied(stand, model):
    dead = stand.get("dead")
    if dead is None or not np.asarray(dead).any():
        with _ORIG["applied"](stand, model):
            yield
        return
    L = _S._geometry(model)[0]
    ramp_readout = _UN.apply_readout
    with _ORIG["applied"](stand, model):
        inner_build, inner_apply = _UN.build_layer, _UN.apply_readout
        cur = {"next": 0, "li": None}

        def build_layer_d(*a, **kw):
            cur["li"] = cur["next"]
            cur["next"] += 1
            return inner_build(*a, **kw)

        def apply_d(Kres, rows, mu_p, P_):
            out = inner_apply(Kres, rows, mu_p, P_)
            heads = np.flatnonzero(dead[cur["li"]])
            if heads.size:
                out[heads] = ramp_readout(Kres, rows, mu_p, P_)[heads]
            return out

        _UN.build_layer, _UN.apply_readout = build_layer_d, apply_d
        try:
            yield
        finally:
            _UN.build_layer, _UN.apply_readout = inner_build, inner_apply
    if cur["next"] != L:
        raise RuntimeError(f"the build passed {cur['next']} layers through the dead-head wrapper, expected {L}")

def stamp(out, stand, model):
    out = _ORIG["stamp"](out, stand, model)
    dead = stand.get("dead")
    if dead is None or not np.asarray(dead).any():
        return out
    for li, md in enumerate(out["_meta"]["layers"]):
        live = ~dead[li]
        md["mu_abs"] = [float(np.median(np.abs(stand["MU"][li, live, p]))) for p in md["unrope"]]
    out["provenance"]["text"] = (f"@@KLDEAD@@ heads {stand['dead_heads']} (layer, head) have an exactly-zero GK: each "
                                 f"is its layer's average head (GK = the mean over the other heads, the ramp read-out); "
                                 f"original Fisher {stand['original_fisher_sha256']}, patched {stand['fisher_sha256']}; "
                                 f"mu_abs is the median over the other heads. -- " + out["provenance"]["text"])
    return out
