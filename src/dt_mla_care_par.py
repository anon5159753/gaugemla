import hashlib
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy.linalg.lapack as _LAPACK

import dt_mla_care as _C

VERSION = "care-par-2026-12-13.1"
_ORIG = {}
_CFG = {"workers": 1}

_CHILD = r"""
import pickle, sys
from scipy.linalg import lapack
with open(sys.argv[1], "rb") as f:
    X, kw = pickle.load(f)
out = lapack.dgejsv(X, **kw)
with open(sys.argv[2] + ".part", "wb") as f:
    pickle.dump(out, f, protocol=4)
import os
os.replace(sys.argv[2] + ".part", sys.argv[2])
"""

class _Skip(Exception):
    pass

def _key(X, kw):
    h = hashlib.sha256()
    h.update(repr((X.shape, X.dtype.str, bool(X.flags.f_contiguous), sorted(kw.items()))).encode())
    h.update(np.asfortranarray(X).tobytes(order="F"))
    return h.hexdigest()

def enable(workers=None):
    if workers is None:
        workers = max(1, int(os.environ.get("NCPUS", "2")) - 2)
    _CFG["workers"] = int(workers)
    if "_build" not in _ORIG:
        _ORIG["_build"] = _C._build
        _ORIG["dgejsv"] = _LAPACK.dgejsv
        _C._build = _build
    print(f"[dt_mla_care_par {VERSION}] CARE's per-layer dgejsv runs in {_CFG['workers']} worker "
          f"process(es); everything else in dt_mla_care unchanged", flush=True)

def _threads():
    return os.environ.get("KVT_CARE_WORKER_THREADS") or "1"

def _run_workers(jobs, workers, tmp):
    env = dict(os.environ)
    t = _threads()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = t
    todo, running, t0 = list(jobs), [], time.time()
    done = 0
    while todo or running:
        while todo and len(running) < workers:
            i, o = todo.pop(0)
            p = subprocess.Popen([sys.executable, "-I", "-c", _CHILD, i, o], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            running.append((p, i, o))
        time.sleep(1.0)
        still = []
        for p, i, o in running:
            rc = p.poll()
            if rc is None:
                still.append((p, i, o))
                continue
            msg = p.stdout.read().decode(errors="replace")
            if rc != 0 or not os.path.exists(o):
                for q, _, _ in still + [r for r in running if r[0] is not p]:
                    q.kill()
                raise RuntimeError(f"dt_mla_care_par: worker on {os.path.basename(i)} exited {rc}: {msg[-2000:]}")
            os.remove(i)
            done += 1
            print(f"    [care_par] {done}/{len(jobs)} layer solves done ({time.time() - t0:.0f}s)", flush=True)
        running = still

def _build(model, **kw):
    workers = _CFG["workers"]
    if (workers <= 1 or kw.get("solver", _C.SOLVER) != "stable" or kw.get("fisher") is not None
            or kw.get("s2norm") is not None or kw.get("sigma") is None):
        return _ORIG["_build"](model, **kw)
    tm = _C.tm
    sigma = kw["sigma"]
    L, H, d_h, dm, r, layers = tm._geometry(model)
    w, d_c, B = tm._check_widths(kw["w"], kw["d_c"], kw["G"], H, d_h, r)
    if len(sigma) != L:
        return _ORIG["_build"](model, **kw)
    n = dm + 1
    base = os.environ.get("KVT_JOB_DIR") or tempfile.gettempdir()
    tmp = tempfile.mkdtemp(prefix="care_par_", dir=base)
    real = _ORIG["dgejsv"]
    store = {}
    try:
        t0 = time.time()
        jobs = []

        def recorder(X, **dkw):
            k = _key(X, dkw)
            i, o = os.path.join(tmp, f"{k}.in"), os.path.join(tmp, f"{k}.out")
            if k not in store:
                with open(i, "wb") as f:
                    pickle.dump((np.asfortranarray(X), dkw), f, protocol=4)
                store[k] = o
                jobs.append((i, o))
            raise _Skip

        _LAPACK.dgejsv = recorder
        try:
            for l in range(L):
                S = tm._check_sigma(sigma[l], n, l)
                Qt, Kt, Vt, _ = _C.gc_read_layer(layers[l], H, d_h, d_h, dm)
                try:
                    _C.build_layer(Qt, Kt, Vt, S, w=w, d_c=d_c, r=r, power=kw["power"],
                                   alpha_rule=kw["alpha_rule"], damp_mode=kw["damp_mode"],
                                   canon=kw["canon"], solver="stable")
                except _Skip:
                    pass
                del Qt, Kt, Vt, S
        finally:
            _LAPACK.dgejsv = real
        print(f"    [care_par] pass 1: {len(jobs)} layer X's recorded in {time.time() - t0:.0f}s; "
              f"{min(workers, len(jobs))} workers x {_threads()} BLAS thread(s)", flush=True)
        _run_workers(jobs, workers, tmp)
        miss = []

        def lookup(X, **dkw):
            k = _key(X, dkw)
            o = store.get(k)
            if o is None or not os.path.exists(o):
                miss.append(k[:12])
                print(f"    [care_par] ⛔ no worker result for this X ({k[:12]}): running dgejsv in-process",
                      flush=True)
                return real(X, **dkw)
            with open(o, "rb") as f:
                out = pickle.load(f)
            os.remove(o)
            return out

        _LAPACK.dgejsv = lookup
        try:
            out = _ORIG["_build"](model, **kw)
        finally:
            _LAPACK.dgejsv = real
        print(f"    [care_par] pass 2 done: {L - len(miss)}/{L} layers from the workers"
              + (f", {len(miss)} recomputed in-process" if miss else ""), flush=True)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
