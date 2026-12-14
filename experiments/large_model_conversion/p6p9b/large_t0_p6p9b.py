# Pythia-6.9B, conversion only: builds the MLA model of GaugeMLA, TransMLA, MHA2MLA and CARE at 25%, 12.5% and
# 6.25% of the KV cache and scores each once, at conversion: KL to the original model on the held-out passages
# and the ten tasks on their full splits. Nothing is trained and no converted model is saved; each result is one
# row file. The rows of the paper are in results/large_model_conversion/p6p9b/rows/.
# Run it with LARGE_T0_MODE=local, LARGE_T0_REPO=<a clone of this repository>, LARGE_T0_OUT=<an output folder>
# and LARGE_T0_DEVICE=cuda set in the environment.

import hashlib
import json
import math
import os
import subprocess
import sys
import time

MODEL_TAG = "p6p9b"
REGISTRY_SHA = "e39c09fdbfe388dfdbd7eea99e44c2d85f2098ac4ce3e4ad55b1dc75d32f8f16"
LAYOUT = "neox"
METHODS = {"GaugeMLA": "mla_w64_ours_unrope_cost_kl", "TransMLA": "mla_w64_transmla_sigma", "MHA2MLA": "mla_w64_mha2mla_s2norm", "CARE": "mla_w64_care_sigma"}
BUDGET_LABELS = ["25%", "12.5%", "6.25%"]
TASKS = True
TEST = False
TEST_REFS = None
MODULE_MANIFEST = {
 "src/dt_arch_llama.py": "51d567d483b254779344b86d642d2c503df865ce",
 "src/dt_arms.py": "cf744b5c44ee453d14c787aa8458b9c5250a5bb0",
 "src/dt_calib.py": "5327a03293f3c8f9cb052feef5d3eabb05dbebfc",
 "src/dt_checkpoint.py": "86994a5b7675ef790b9650e43604f71c27ac68a0",
 "src/dt_data.py": "f217484eefa9d0fe4461a094f85b96fcb064bec9",
 "src/dt_decoupled.py": "d8361a42d5a81e5bde4c29574f4d2770726520b4",
 "src/dt_decoupled_arch.py": "9ce54c9fc162cea408ff99abab7b7ff2b15a89b3",
 "src/dt_eval_tasks.py": "e588eb6a89e5208d7caaf30b9cfd54a1756a472a",
 "src/dt_feasibility_arms.py": "118b2fd36c6877d35a028d884a17feb3f56df294",
 "src/dt_feasibility_train.py": "4c54fec049c8f7dccddf1131115ad8cde3ac2bdc",
 "src/dt_gqa_arch.py": "2dfeaef57063f9838ce3b7e87c2f4fa73401017d",
 "src/dt_grid_models.py": "219fb16d2ee6fe305de93d0d9df9fde27ec59ea6",
 "src/dt_groupsearch.py": "2119e0a8a588b68bfbcb88cad95759a27d95a3a7",
 "src/dt_logs.py": "ebeabd8a5cf762a54547e54bd46a8c10d899c7de",
 "src/dt_mla_arch.py": "de2fe52f01729e5f77a56d7e53bf464fdd847446",
 "src/dt_mla_arch_llama.py": "481f489058549802812fcd8693a80e494d67f672",
 "src/dt_mla_care.py": "deb4a6006442ef60321fac9528088931c65a3cb7",
 "src/dt_mla_care_gqa.py": "0035ecf0b5e0e4743e73110374cf3985b5e5ebe4",
 "src/dt_mla_care_par.py": "1335936257d411d94aa3a066817ba38da12920d1",
 "src/dt_mla_fit_llama.py": "e5caef6bb99470360a09618cfd04a3fb0936bc19",
 "src/dt_mla_gqa_native.py": "9a2d6c08144c39a7a63ada75e78fbae66cc86255",
 "src/dt_mla_kl_standin.py": "6efc5e8dfd122f5767c00be4e4e8bd17ffcb6d8f",
 "src/dt_mla_kl_standin_dead.py": "186f93b305b426af0a4317fddbeabf7f722cf79e",
 "src/dt_mla_mha2mla.py": "13dd2a320f286eeca986eb3a6b09df4ddef80b40",
 "src/dt_mla_ours.py": "50e7f4da94bd19416f9c0ef0a103f0c9f380b9fc",
 "src/dt_mla_ours_eig.py": "2ba2d4824f919ded65a0575400470d0d113f15df",
 "src/dt_mla_ours_unrope_cost.py": "8a10c9c152db01cac46063d04f7708eea3a39054",
 "src/dt_mla_ours_unrope_energy.py": "d44e1fdd3b2df48bfc0268d96064d3fb9a87068d",
 "src/dt_mla_transmla.py": "ef13fb6a18d34314d77d5f7a27afcf21b6dff903",
 "src/dt_mla_unrope.py": "261e2ba08dc7c4c62f360a07c6828d4d5a0acd5c",
 "src/dt_mla_unrope_arms.py": "2084c568ac54d86ab343f93629f34ebed8cb3e6a",
 "src/dt_mla_unrope_width.py": "767380608dddafb663c3abbbc5738f2fffd47084",
 "src/dt_mla_w16.py": "b1a7f06c2aefbd6f8a9b2e4d5b2c92414fae834a",
 "src/dt_mla_w16_care.py": "d16ca7e996e637999cec63fc65e26e4a5339c3a8",
 "src/dt_mla_w16_care_native.py": "cafe1827af6a73d3d88c393507d8706d0b5f66f3",
 "src/dt_mla_w16_mha2mla.py": "7ffe337a78ab3cf5d8505ab78e9fd625b0557597",
 "src/dt_mla_w16_mha2mla_native.py": "cb5ad0714f4110b35375d4666d68df09aae1e470",
 "src/dt_mla_w16_ours_unrope_cost.py": "d9dda39b3576978bb8ea3377a93b56d1d8eaae9d",
 "src/dt_mla_w16_ours_unrope_cost_fi.py": "8b32c3fd037bc72f3248b0273557e91a200ce8ef",
 "src/dt_mla_w16_ours_unrope_cost_ii.py": "73e8b7899b8889e49584754e941910eadc609320",
 "src/dt_mla_w16_ours_unrope_cost_kl.py": "8cf2ac876d3d6a8b92af558db90b202c046382f7",
 "src/dt_mla_w16_ours_unrope_cost_klsi.py": "12e11182470cb17ae263bdc07ee8b1fb5a64d14b",
 "src/dt_mla_w16_ours_unrope_cost_si.py": "9d678e700870ec8c026a1ef599ca77ce9a8e8d68",
 "src/dt_mla_w16_ours_unrope_energy.py": "d528694581cf25741ea81a1e434f72c4f13882d2",
 "src/dt_mla_w16_transmla.py": "5e835fb38967e10dcbb7d6a4fbdeda11e31eff34",
 "src/dt_mla_w16_transmla_native.py": "bbe5d2e8a0dbfeaa918ff868958402d6fe8fcf69",
 "src/dt_mla_w64.py": "c8701c836571604326a168f2bcc17e56e1c8fdfe",
 "src/dt_mla_w64_care.py": "9a65f0777a2a49ccdb874f134443de69f2ae0e0e",
 "src/dt_mla_w64_mha2mla.py": "f74c4fcec3bfaff8d71ac807f495f49e59ff0620",
 "src/dt_mla_w64_ours.py": "37290db79cc7b7c0a0d8bd0da73df2e809fdcb8c",
 "src/dt_mla_w64_ours_unrope_cost.py": "357ba144ca238780cf8e9e0c1e48251963d82134",
 "src/dt_mla_w64_ours_unrope_cost_fi.py": "c4877a57d2e90517d0ce0f242a09e5bf7d486cc5",
 "src/dt_mla_w64_ours_unrope_cost_ii.py": "e508250ec9f70f71e6acfbe8499876ad518f000a",
 "src/dt_mla_w64_ours_unrope_cost_kl.py": "fdbe8b41b282b4b4d3f84802631fcc030f1949cb",
 "src/dt_mla_w64_ours_unrope_cost_klsi.py": "650613b40df52093e2f2b07d01850679ad802480",
 "src/dt_mla_w64_ours_unrope_cost_si.py": "17b94301408a05b8f2e4b987dfd82a182940a111",
 "src/dt_mla_w64_ours_unrope_energy.py": "e591ed1bad1cd8fcaae57b8a8e925bc795a468a2",
 "src/dt_mla_w64_ours_unrope_tmcopy.py": "010acf94a469dcd1dfc2a5c092c1d62278064479",
 "src/dt_mla_w64_ours_unrope_tmcopy_fi.py": "40dbb618c5995230374b9c682e3880a9acc41b81",
 "src/dt_mla_w64_ours_unrope_tmdamped.py": "5f0768c0318a15ad5a2dfc957a0b3393e0baf2e5",
 "src/dt_mla_w64_transmla.py": "43331dbfa7f15d60a0279ae7c5d7b27226d5ae1d",
 "src/dt_optimal.py": "3dfbd207310ddfdb7d9b5a33856fdaa57b0d7259",
 "src/dt_optimal_arch.py": "dd426e1ef5a6102cb876ed9ce6b0bf19139e1ff8",
 "src/dt_procrustes.py": "77bbc071685b25c08656bfd7ce7f809647c6243d",
 "src/dt_score.py": "fc37d92141de17e6031a2eeb096afbf2e26080f9",
 "src/dt_smoltalk.py": "c90404571d412025002d20e60a8010e9b1fa2c5e",
 "src/dt_util.py": "e35e1231d6184573fcc30b655ad116c7a76fb27c",
 "src/gam_apply.py": "9902a2a31b558cebfff0f788749976c282209c80",
 "src/gam_core.py": "0b9db693ddd1728cf59da7f3ef3d4380b1e7f9ae",
 "src/gam_core_llama.py": "ab95ffdf219bbc0d5d76518c47f575857887ebc7",
 "src/gam_record.py": "c76d0c1ae71769b5ca6500bab7e46fd135e73b2e",
 "src/gam_solve.py": "199240015fcd9c7564ecc07b8f00e77503cc6f41",
 "src/kvlab.py": "c7a4a436ce4a35e8a5193dca514cdf25e3321a50"
}
REPO_BRANCH = "main"
SCRIPT_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

MODE = os.environ.get("LARGE_T0_MODE")
if MODE == "local":
    for _v in ("LARGE_T0_REPO", "LARGE_T0_OUT", "LARGE_T0_DEVICE"):
        if not os.environ.get(_v):
            raise RuntimeError(f"LARGE_T0_MODE=local needs {_v}")
    REPO_DIR = os.environ["LARGE_T0_REPO"]
    OUT_ROOT = os.environ["LARGE_T0_OUT"]
    DRIVE_ROOT = OUT_ROOT
    DATA_DIR = os.path.join(OUT_ROOT, "data")
    DEVICE = os.environ["LARGE_T0_DEVICE"]
    if DEVICE not in ("cpu", "cuda"):
        raise RuntimeError(f"LARGE_T0_DEVICE = {DEVICE!r}: say cpu or cuda")
else:
    raise RuntimeError(f"LARGE_T0_MODE = {MODE!r}: set it to local")
ROWS_DIR = os.path.join(OUT_ROOT, "rows")
for _d in (OUT_ROOT, ROWS_DIR, DATA_DIR):
    os.makedirs(_d, exist_ok=True)
    _probe = os.path.join(_d, f".write_probe.{os.environ.get('JOB_ID', os.getpid())}")
    with open(_probe, "w") as _f:
        _f.write("probe")
    with open(_probe) as _f:
        assert _f.read() == "probe", f"{_d} read back something other than what was written"
    os.remove(_probe)
print(f"{MODEL_TAG}: mode {MODE}, rows -> {ROWS_DIR}, task items -> {DATA_DIR}, device {DEVICE}")

_head = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                       check=True).stdout.strip()
_bad = []
for _rel, _want in sorted(MODULE_MANIFEST.items()):
    _r = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", f"HEAD:{_rel}"], capture_output=True, text=True)
    _got = _r.stdout.strip() if _r.returncode == 0 else None
    if _got != _want:
        _bad.append(f"  {_rel}: {'NOT IN THE CLONE' if _got is None else _got[:12]}, generated against {_want[:12]}")
_dirty = subprocess.run(["git", "-C", REPO_DIR, "status", "--porcelain", "--", *sorted(MODULE_MANIFEST)],
                        capture_output=True, text=True, check=True).stdout.strip()
if _dirty:
    _bad.append(f"  locally modified:\n{_dirty}")
if _bad:
    raise RuntimeError(f"{REPO_DIR} ({_head}) is not the code this script was generated against:\n" + "\n".join(_bad)
                       + "\nPush those files as they were, or regenerate (make_large_t0.py).")
print(f"module check: all {len(MODULE_MANIFEST)} pinned files are the generated-against blobs ({_head})")

FEASIBILITY_DIR = os.path.join(REPO_DIR, "src")
sys.path.insert(0, FEASIBILITY_DIR)
os.environ["KVTYING_GAUGE_DIR"] = os.path.join(OUT_ROOT, "gauges")
os.environ["KVTYING_DATA_DIR"] = DATA_DIR
os.makedirs(os.environ["KVTYING_GAUGE_DIR"], exist_ok=True)

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.backends.cuda.matmul.allow_tf32 = True
if DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("DEVICE is cuda and there is no GPU. ⛔ No CPU fallback: say LARGE_T0_DEVICE=cpu if meant.")
DEV = torch.device(DEVICE)

import dt_arms
import dt_checkpoint
import dt_feasibility_arms
import dt_feasibility_train
import dt_grid_models
import dt_mla_arch
import kvlab
if dt_grid_models.registry_sha(MODEL_TAG) != REGISTRY_SHA:
    raise RuntimeError(f"the clone's registry gives {MODEL_TAG} sha {dt_grid_models.registry_sha(MODEL_TAG)[:16]}, "
                       f"this script was generated at {REGISTRY_SHA[:16]}. Regenerate it.")
GRID = dict(dt_grid_models.MODELS[MODEL_TAG])
dt_feasibility_train.use_model(MODEL_TAG)
MODEL, MODEL_REVISION = dt_feasibility_train.MODEL, GRID["revision"]
from huggingface_hub import model_info as _model_info
_main = _model_info(GRID["hf_id"]).sha
if _main != GRID["revision"]:
    raise RuntimeError(f"{GRID['hf_id']}'s main is now {_main}, not the registry's pinned {GRID['revision']}. "
                       f"kvlab.load_model reads main. Put this to the authors; do not re-pin silently.")
BUDGETS = [b for b in dt_grid_models.budgets(MODEL_TAG) if b["label"] in BUDGET_LABELS]
if [b["label"] for b in BUDGETS] != list(BUDGET_LABELS):
    raise RuntimeError(f"budgets {BUDGET_LABELS} not all in the registry's {dt_grid_models.budgets(MODEL_TAG)}")
from transformers import AutoConfig as _AutoConfig
_cfg = _AutoConfig.from_pretrained(GRID["hf_id"], revision=GRID["revision"])
import psutil as _psutil
_n_params_est = 2 * _cfg.vocab_size * _cfg.hidden_size + _cfg.num_hidden_layers * 12 * _cfg.hidden_size ** 2
_ram_min = int(1.9 * 4 * _n_params_est)
_ram = _psutil.virtual_memory().total
print(f"{MODEL} @ {MODEL_REVISION[:12]} (= main); ~{_n_params_est / 1e9:.2f} B parameters; host RAM "
      f"{_ram / 1e9:.0f} GB (minimum {_ram_min / 1e9:.0f}); budgets {[(b['label'], b['B']) for b in BUDGETS]}")
if _ram < _ram_min:
    raise RuntimeError(f"host RAM {_ram / 1e9:.0f} GB < {_ram_min / 1e9:.0f} GB. Ask for a larger node; never cut "
                       f"the grid.")
if DEVICE == "cuda":
    _vram = torch.cuda.get_device_properties(0).total_memory
    _vram_min = int(2 * 4 * _n_params_est * 1.1 + 6e9)
    print(f"device {torch.cuda.get_device_name(0)}, {_vram / 1e9:.0f} GB (minimum {_vram_min / 1e9:.0f})")
    if _vram < _vram_min:
        raise RuntimeError(f"{_vram / 1e9:.0f} GB of GPU memory < {_vram_min / 1e9:.0f} GB: the original and a "
                           f"converted model sit on the card together. Ask for a larger card.")
INIT_ARMS = list(METHODS.values())
WANTED_ARMS = INIT_ARMS
DRY_RUN = False

# %%
import hashlib
import os

import numpy as np
import torch
from datasets import load_dataset

import gam_core as gc
import kvlab

FISHER_N_DOC = 64
FISHER_SEQ_LEN = 512
FISHER_SEED_EVAL = 20260912
FISHER_DOC_OFFSET = 2000
FISHER_LABEL_SEED = 20261014
FISHER_EXCLUDE_TOP = 0.01
FISHER_EXCLUDED = []
FISHER_DIR = os.path.join(OUT_ROOT, "fisher")
os.makedirs(FISHER_DIR, exist_ok=True)

def _pile_split(tok, n_doc, skip):
    ev = load_dataset("NeelNanda/pile-10k", split="train")
    rng = np.random.default_rng(FISHER_SEED_EVAL)
    ids, pick, taken = [], [], 0
    for j in rng.permutation(len(ev)):
        if j < FISHER_DOC_OFFSET:
            continue
        e = tok(ev[int(j)]["text"])["input_ids"]
        if len(e) < FISHER_SEQ_LEN + 1:
            continue
        taken += 1
        if taken <= skip:
            continue
        ids.append(e[:FISHER_SEQ_LEN])
        pick.append(int(j))
        if len(ids) == n_doc:
            break
    if len(ids) != n_doc:
        raise RuntimeError(f"only {len(ids)} documents were long enough; need {n_doc}")
    h = {hashlib.sha256(ev[int(j)]["text"].encode()).hexdigest() for j in pick}
    return torch.tensor(ids, dtype=torch.long), pick, h

def fit_fisher(model, ids):
    L, H, d_k, d_v, dm, r = gc.geometry(model)
    layers = kvlab.get_layers(model)
    GK = np.zeros((L, H, d_k, d_k), dtype=np.float64)
    GV = np.zeros((L, H, d_v, d_v), dtype=np.float64)
    grabbed = {}

    def _hook(li):
        def fn(_m, _gi, go):
            g = go[0].detach().reshape(go[0].shape[0], go[0].shape[1], H, 3 * d_k).double()
            grabbed[li] = (g[..., d_k:2 * d_k].clone(), g[..., 2 * d_k:3 * d_k].clone())
        return fn

    handles = [lay.attention.query_key_value.register_full_backward_hook(_hook(li))
               for li, lay in enumerate(layers)]
    handles.append(model.get_input_embeddings().register_forward_hook(
        lambda _m, _i, o: o.requires_grad_(True)))
    model.eval()
    n_tok = 0
    try:
        for d in range(ids.shape[0]):
            chunk = ids[d:d + 1]
            model.zero_grad(set_to_none=True)
            _lg = model(chunk).logits[:, :-1].float()
            with torch.no_grad():
                _v = torch.multinomial(torch.softmax(_lg.reshape(-1, _lg.shape[-1]), dim=-1), 1,
                                       generator=torch.Generator().manual_seed(FISHER_LABEL_SEED + d))
            torch.nn.functional.cross_entropy(_lg.reshape(-1, _lg.shape[-1]), _v.view(-1)).backward()
            if len(grabbed) != len(layers):
                raise RuntimeError(f"only {len(grabbed)}/{len(layers)} qkv hooks fired")
            _nx = int(round(FISHER_EXCLUDE_TOP * chunk.shape[1]))
            FISHER_EXCLUDED.append([])
            for li in range(L):
                gk, gv = grabbed[li]
                _sc = (gk ** 2).sum((2, 3))[0] + (gv ** 2).sum((2, 3))[0]
                _top = torch.topk(_sc, _nx).indices
                _keep = torch.ones_like(_sc)
                _keep[_top] = 0.0
                FISHER_EXCLUDED[-1].append(sorted(_top.tolist()))
                gk, gv = gk * _keep[None, :, None, None], gv * _keep[None, :, None, None]
                GK[li] += np.einsum("bthi,bthj->hij", gk.numpy(), gk.numpy())
                GV[li] += np.einsum("bthi,bthj->hij", gv.numpy(), gv.numpy())
            n_tok += chunk.shape[1] - _nx
            grabbed.clear()
            if (d + 1) % 16 == 0:
                print(f"    {d + 1}/{ids.shape[0]} docs")
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
    return GK / n_tok, GV / n_tok

_fm, _ftok = kvlab.load_model(dt_feasibility_train.MODEL)
_, _epick, _ehash = _pile_split(_ftok, FISHER_N_DOC, skip=0)
_fids, _fpick, _fhash = _pile_split(_ftok, FISHER_N_DOC, skip=FISHER_N_DOC)
if _ehash & _fhash or set(_epick) & set(_fpick):
    raise RuntimeError("the Fisher fit corpus overlaps the eval corpus; the control is void")
print(f"fit corpus: {FISHER_N_DOC} docs, picks {_fpick[:4]} ... -- disjoint from eval "
      f"({len(_ehash & _fhash)} shared hashes, {len(set(_epick) & set(_fpick))} shared indices)")

FISHER_CACHE = os.path.join(FISHER_DIR, f"fisher_{dt_feasibility_train.MODEL.split('/')[-1]}_"
                                        f"s{FISHER_SEED_EVAL}_n{FISHER_N_DOC}"
                                        f"_L{FISHER_SEQ_LEN}_o{FISHER_DOC_OFFSET}"
                                        f"_truefisher_r{FISHER_LABEL_SEED}_x{FISHER_EXCLUDE_TOP:g}"
                                        f"_heldout.npz")
if os.path.exists(FISHER_CACHE):
    _z = np.load(FISHER_CACHE)
    _GK, _GV = _z["GK"], _z["GV"]
    _cached_e = set(_z["eval_sha256"].tolist())
    if _cached_e != _ehash:
        raise RuntimeError(
            f"the cached Fisher at {FISHER_CACHE} was fitted against a different corpus than the "
            f"one loaded now: {len(_cached_e - _ehash)} of its eval documents are absent from this "
            f"run's eval split, and {len(_ehash - _cached_e)} of this run's are absent from its. "
            f"Every constant in the filename matches, so the dataset itself has changed underneath "
            f"the key. Delete the cache and refit -- reusing it would build every Fisher arm "
            f"against a metric fitted on text this run does not contain.")
    print(f"loaded cached Fisher <- {FISHER_CACHE}")
else:
    print(f"fitting the TRUE Fisher (next tokens drawn from the model, @@TRUEF@@), each layer without each document's top {FISHER_EXCLUDE_TOP:.0%} tokens by gradient (@@TRUEX@@), on {FISHER_N_DOC} x {FISHER_SEQ_LEN} = "
          f"{FISHER_N_DOC * FISHER_SEQ_LEN} tokens (CPU, ~5 min) ...")
    _GK, _GV = fit_fisher(_fm, _fids)
    np.savez_compressed(FISHER_CACHE, GK=_GK, GV=_GV,
                        excluded_pos=np.array(FISHER_EXCLUDED, dtype=np.int16),
                        eval_sha256=np.array(sorted(_ehash)),
                        fit_sha256=np.array(sorted(_fhash)))
    print(f"saved -> {FISHER_CACHE}")
del _fm

FISHER = (_GK, _GV)
FISHER_EVAL_HASHES = _ehash
print(f"FISHER ready: GK {_GK.shape}, GV {_GV.shape}, "
      f"max|GK| {np.abs(_GK).max():.3e}, max|GV| {np.abs(_GV).max():.3e}")
print(f"  eval-split record stored in the cache ({len(_ehash)} sha256) -- the corpus cell "
      f"re-reads it from there, so the check survives the CPU -> GPU runtime switch")

# %%
import hashlib
import os

import numpy as np
import torch

import gam_core as gc
import kvlab

for _need in ("_pile_split", "FISHER_N_DOC", "FISHER_SEQ_LEN", "FISHER_SEED_EVAL",
              "FISHER_DOC_OFFSET", "_ehash", "_fhash", "_fids"):
    if _need not in globals():
        raise RuntimeError(
            f"{_need} is not defined -- run the @@FISHER@@ cell above first. Sigma is fitted on "
            f"exactly the disjoint split that cell built, by calling its own code, so that the two "
            f"metrics cannot end up fitted on different corpora while both filenames look correct.")

SIGMA_DIR = os.path.join(OUT_ROOT, "sigma")
os.makedirs(SIGMA_DIR, exist_ok=True)

def verify_sigma_input_space(model, tol=1e-6):
    layers = kvlab.get_layers(model)
    L, H, d_k, d_v, dm, r = gc.geometry(model)
    grab = {}
    h1 = layers[0].input_layernorm.register_forward_hook(
        lambda _m, _i, o: grab.__setitem__("ln", o.detach().double()))
    h2 = layers[0].attention.query_key_value.register_forward_hook(
        lambda _m, _i, o: grab.__setitem__("qkv", o.detach().double()))
    try:
        with torch.no_grad():
            model(torch.arange(16, dtype=torch.long).reshape(1, 16))
    finally:
        h1.remove()
        h2.remove()
    if len(grab) != 2:
        raise RuntimeError("the verification hooks did not both fire")
    x = grab["ln"].reshape(-1, dm).numpy()
    xa = np.concatenate([x, np.ones((x.shape[0], 1))], 1)
    qkv = grab["qkv"].reshape(grab["qkv"].shape[0], grab["qkv"].shape[1], H, 3 * d_k)
    K_ref = qkv[..., d_k:2 * d_k].reshape(-1, H, d_k).numpy()
    _, Kt, _, _ = gc.read_layer(layers[0], H, d_k, d_v, dm)
    dev = max(float(np.abs(xa @ Kt[i].T - K_ref[:, i, :]).max()) for i in range(H))
    scale = float(np.abs(K_ref).max())
    if dev > tol * max(scale, 1.0):
        raise RuntimeError(
            f"the hooked activation does NOT reproduce the module's keys (max dev {dev:.3e}, key "
            f"scale {scale:.3e}). Sigma would be the second moment of a different input space than "
            f"gc.read_layer's maps consume. Check that the hook is on input_layernorm and that the "
            f"constant column is appended LAST.")
    return dev, scale

def fit_sigma(model, ids, bs=2):
    layers = kvlab.get_layers(model)
    L, H, d_k, d_v, dm, r = gc.geometry(model)
    n = dm + 1
    SIG = [np.zeros((n, n), dtype=np.float64) for _ in range(L)]
    ntok = [0]

    def _hook(li):
        def fn(_m, _i, o):
            x = o.detach().double().reshape(-1, dm).numpy()
            xa = np.concatenate([x, np.ones((x.shape[0], 1))], 1)
            SIG[li] += xa.T @ xa
            if li == 0:
                ntok[0] += xa.shape[0]
        return fn

    handles = [lay.input_layernorm.register_forward_hook(_hook(li))
               for li, lay in enumerate(layers)]
    model.eval()
    try:
        with torch.no_grad():
            for d in range(0, ids.shape[0], bs):
                model(ids[d:d + bs])
                if (d + bs) % 16 == 0:
                    print(f"    {min(d + bs, ids.shape[0])}/{ids.shape[0]} docs", flush=True)
    finally:
        for h in handles:
            h.remove()
    if ntok[0] == 0:
        raise RuntimeError("no tokens were seen -- the layer-0 hook never fired")
    for li in range(L):
        SIG[li] /= float(ntok[0])
    c11 = SIG[0][-1, -1]
    if abs(c11 - 1.0) > 1e-9:
        raise RuntimeError(
            f"Sigma[-1, -1] = {c11:.6g}, must be exactly 1.0. That entry is E[1*1] for the "
            f"augmented constant coordinate, so the constant column was not appended and this is "
            f"the second moment of an un-augmented input space.")
    return SIG, ntok[0]

def sigma_shape_report(SIG):
    off, rel = [], []
    for S in SIG:
        S = (S + S.T) / 2.0
        fro = np.linalg.norm(S, "fro")
        c = np.trace(S) / S.shape[0]
        off.append(np.linalg.norm(S - np.diag(np.diag(S)), "fro") / fro)
        rel.append(np.linalg.norm(S - c * np.eye(S.shape[0]), "fro") / fro)
    return np.array(off), np.array(rel)

SIGMA_CACHE = os.path.join(SIGMA_DIR, f"sigma_{dt_feasibility_train.MODEL.split('/')[-1]}_"
                                      f"s{FISHER_SEED_EVAL}_n{FISHER_N_DOC}"
                                      f"_L{FISHER_SEQ_LEN}_o{FISHER_DOC_OFFSET}_heldout.npz")
if os.path.exists(SIGMA_CACHE):
    _z = np.load(SIGMA_CACHE)
    _SIG = [np.ascontiguousarray(s) for s in _z["SIG"]]
    _cached_e = set(_z["eval_sha256"].tolist())
    if _cached_e != _ehash:
        raise RuntimeError(
            f"the cached Sigma at {SIGMA_CACHE} was fitted against a different corpus than the one "
            f"loaded now: {len(_cached_e - _ehash)} of its eval documents are absent from this "
            f"run's eval split, and {len(_ehash - _cached_e)} of this run's are absent from its. "
            f"Every constant in the filename matches, so the dataset changed underneath the key. "
            f"Delete the cache and refit.")
    print(f"loaded cached Sigma <- {SIGMA_CACHE}")
    _sm, _ = kvlab.load_model(dt_feasibility_train.MODEL)
    _dev, _scale = verify_sigma_input_space(_sm)
    del _sm
else:
    _sm, _ = kvlab.load_model(dt_feasibility_train.MODEL)
    _sm.config.use_cache = False
    _dev, _scale = verify_sigma_input_space(_sm)
    print(f"input space verified: [LN(x), 1] rebuilds layer 0's keys to {_dev:.2e} "
          f"(key scale {_scale:.2e})")
    print(f"fitting Sigma on the DISJOINT split, {FISHER_N_DOC} x {FISHER_SEQ_LEN} = "
          f"{FISHER_N_DOC * FISHER_SEQ_LEN} tokens (CPU, ~3 min) ...")
    _SIG, _sntok = fit_sigma(_sm, _fids)
    np.savez_compressed(SIGMA_CACHE, SIG=np.stack(_SIG),
                        eval_sha256=np.array(sorted(_ehash)),
                        fit_sha256=np.array(sorted(_fhash)))
    print(f"saved -> {SIGMA_CACHE}  ({os.path.getsize(SIGMA_CACHE) / 1e6:.0f} MB)")
    del _sm

SIGMA = _SIG
SIGMA_EVAL_HASHES = _ehash
_off, _rel = sigma_shape_report(SIGMA)
print(f"SIGMA ready: {len(SIGMA)} layers x {SIGMA[0].shape}, "
      f"Sigma[-1,-1] = {SIGMA[0][-1, -1]:.9f}")
print(f"  off-diagonal mass   median {np.median(_off):.4f}  range [{_off.min():.4f}, {_off.max():.4f}]")
print(f"  rel. |Sigma - c*I|  median {np.median(_rel):.4f}  range [{_rel.min():.4f}, {_rel.max():.4f}]")
print(f"  (both near 0 would mean Sigma IS a multiple of I and this cell is dead weight -- "
      f"they are not, and the ~{100 * (1 - np.median(_off)):.0f}% that is diagonal is all the "
      f"gamma^2 proxy ever modelled)")
print(f"  eval-split record stored in the cache ({len(_ehash)} sha256) -- the corpus cell re-reads "
      f"it from there, so the check survives the CPU -> GPU runtime switch")

# %%
_base, _ = kvlab.load_model(dt_feasibility_train.MODEL)
DSTAR = {"budget_key": "B", "model_tag": MODEL_TAG, "base_model": dt_feasibility_train.MODEL,
         "base_fingerprint": dt_checkpoint._FINGERPRINT["mha"](_base), "w": 1.0}
del _base
DSTAR["mla"] = {"schema": dt_feasibility_arms.MLA_WIDTH_SCHEMA,
                "rule": "large_t0: fixed-width methods only; no argmin table computed (the rows hold B alone)",
                "rounding": "none (fixed width)",
                "base_fingerprint": DSTAR["base_fingerprint"],
                "fisher_sha256": dt_feasibility_train.fisher_digest(FISHER),
                "sigma_sha256": dt_feasibility_train.sigma_digest(SIGMA),
                "crosscheck_ok": None,
                "crosscheck_note": f"{MODEL_TAG}: no argmin table, so nothing to cross-check",
                "model_tag": MODEL_TAG,
                "by_B": {int(b["B"]): {"B": int(b["B"])} for b in BUDGETS}}
if "regression" in dt_grid_models.MODELS[MODEL_TAG]:
    raise RuntimeError(f"{MODEL_TAG} has a registry regression block: its table must reproduce it (crosscheck_ok "
                       f"True), which this script does not compute. Use a tag without one.")
print(f"width table: budgets {sorted(DSTAR['mla']['by_B'])}, fisher {DSTAR['mla']['fisher_sha256'][:16]}, sigma "
      f"{DSTAR['mla']['sigma_sha256'][:16]}, base {DSTAR['base_fingerprint']}")

# %%
S2NORM = None
_s2_wanted = sorted(a for a in INIT_ARMS if a in dt_feasibility_train.S2NORM_ARMS)
if _s2_wanted:
    import glob as _glob
    import dt_mla_mha2mla
    import kvlab as _kvlab

    for _need in ("_fids", "_fhash", "_ehash"):
        if _need not in globals():
            raise RuntimeError(
                f"{_s2_wanted} are in INIT_ARMS but {_need} is not defined -- run the @@FISHER@@ cell "
                f"above first. S2 is fitted on exactly the disjoint split that cell built, by using "
                f"its own ids, so the three measured objects in this notebook cannot end up fitted on "
                f"different corpora while every filename still looks right.")

    S2NORM_DIR = os.path.join(OUT_ROOT, "s2norm")
    os.makedirs(S2NORM_DIR, exist_ok=True)
    _s2_glob = os.path.join(S2NORM_DIR, f"s2norm_*_fit_{dt_mla_mha2mla.ids_sha256(_fids)[:16]}.npz")
    _s2_cands = sorted(_glob.glob(_s2_glob))
    if len(_s2_cands) > 1:
        raise RuntimeError(
            f"{len(_s2_cands)} S2 caches match {os.path.basename(_s2_glob)}: "
            f"{[os.path.basename(c) for c in _s2_cands]}. They share the fit ids but not the model "
            f"tag, so nothing here can say which teacher each belongs to. Remove the stale one(s).")
    if _s2_cands:
        _s2m, _ = _kvlab.load_model(dt_feasibility_train.MODEL)
        _s2m.config.use_cache = False
        _s2m.eval()
        S2NORM_CACHE = _s2_cands[0]
        S2NORM = dt_mla_mha2mla.load_s2norm_cache(S2NORM_CACHE, _s2m, _fids,
                                                  fit_doc_sha256=_fhash, eval_doc_sha256=_ehash)
        del _s2m
    elif DRY_RUN:
        S2NORM_CACHE = None
        print(f"⚠ @@S2@@ {_s2_wanted} requested and NO S2 cache matches "
              f"{os.path.basename(_s2_glob)}.")
        print(f"  DRY_RUN reads the cache and never fits: the fit is a full forward pass over "
              f"{tuple(_fids.shape)} tokens and it writes to Drive.")
        print(f"  S2NORM stays None. Nothing on a dry run consumes it. Set DRY_RUN = False and re-run "
              f"this cell to fit it into {S2NORM_DIR}.")
    else:
        _s2m, _ = _kvlab.load_model(dt_feasibility_train.MODEL)
        _s2m.config.use_cache = False
        _s2m.eval()
        dt_mla_mha2mla.verify_attn_input(_s2m, _fids[:2])
        print(f"@@S2@@ fitting the S2 norms on the DISJOINT fit split, {tuple(_fids.shape)} tokens "
              f"(CPU, one forward pass) ...")
        S2NORM = dt_mla_mha2mla.fit_s2norm(_s2m, _fids)
        S2NORM_CACHE = os.path.join(S2NORM_DIR, dt_mla_mha2mla.s2norm_cache_name(_s2m, _fids))
        dt_mla_mha2mla.save_s2norm_cache(S2NORM_CACHE, S2NORM, _s2m, _fids,
                                         fit_doc_sha256=_fhash, eval_doc_sha256=_ehash)
        del _s2m
    if S2NORM is not None:
        S2NORM_EVAL_HASHES = _ehash
        print(f"@@S2@@ S2NORM ready for {_s2_wanted}: q/k {S2NORM['q'].shape}, "
              f"n_tok {S2NORM['n_tok']}, digest {dt_mla_mha2mla.s2norm_digest(S2NORM)[:16]} "
              f"-> {S2NORM_CACHE}")
        print(f"  ⚠ ON THIS CHECKPOINT S2 IS DOMINATED BY ONE PLANE, and that is reported rather than "
              f"fixed (§4c.4): plane 6 turns at ~1e-3 rad/token and scores ~85 against 3-13 elsewhere, "
              f"so at G <= 4 almost every kept pair is plane 6 and the fast planes lose RoPE. It is "
              f"their method's own selection, and the uniform per-head rule would pick plane 6 too.")
else:
    print(f"@@S2@@ no MHA2MLA arm in INIT_ARMS ({dt_feasibility_train.S2NORM_ARMS}), so S2NORM stays "
          f"None -- init_branch filters it by S2NORM_ARMS and nothing else can receive one.")

# %%
import dt_mla_kl_standin_dead
dt_mla_kl_standin_dead.enable()
_zf = [tuple(int(x) for x in ij) for ij in np.argwhere(dt_mla_kl_standin_dead.dead_heads(FISHER))]
print(f"zero-Fisher heads (layer, head): {_zf}")

# %%
import dt_mla_kl_standin
KLS_DIR = os.path.join(OUT_ROOT, "klstandin")
os.makedirs(KLS_DIR, exist_ok=True)
_kls_cache = os.path.join(KLS_DIR, "klstandin_" + os.path.basename(FISHER_CACHE)[len("fisher_"):])
_kfz = np.load(FISHER_CACHE)
if not (np.array_equal(_kfz["GK"], FISHER[0]) and np.array_equal(_kfz["GV"], FISHER[1])):
    raise RuntimeError(f"FISHER is not {FISHER_CACHE}'s: the stand-in would be measured against another metric")
if set(_kfz["fit_sha256"].tolist()) != _fhash:
    raise RuntimeError("the Fisher cache was fitted on other documents than this run's fit split")
_kfd = dt_mla_kl_standin._O._digest(FISHER)
_klm, _ = kvlab.load_model(dt_feasibility_train.MODEL)
if os.path.exists(_kls_cache):
    _kz = np.load(_kls_cache, allow_pickle=False)
    if str(_kz["fisher_sha256"]) != _kfd:
        raise RuntimeError(f"{_kls_cache} was measured for Fisher {_kz['fisher_sha256']}, this one is {_kfd}")
    _kls_stats = {k: _kz[k] for k in ("theta", "M4", "c4", "Faar", "Fbbr", "gates", "max_abs_logit", "gate_tol")}
    _kls_stats.update(schema=str(_kz["schema"]), n_tok=int(_kz["n_tok"]), nrep=int(_kz["nrep"]))
    print(f"loaded the cached KL stand-in statistics <- {_kls_cache}")
else:
    print(f"measuring the KL stand-in on {FISHER_N_DOC} fit docs (CPU, the Fisher's pass again) ...")
    _kls_stats = dt_mla_kl_standin.measure(_klm, _fids, FISHER_LABEL_SEED, _kfz["excluded_pos"].tolist())
    np.savez_compressed(_kls_cache, fisher_sha256=np.array(_kfd), fit_sha256=_kfz["fit_sha256"],
                        **_kls_stats)
    print(f"saved -> {_kls_cache}")
KL_STANDIN = dt_mla_kl_standin.standin(_kls_stats, FISHER, _klm)
del _klm, _kfz
dt_mla_kl_standin.install(KL_STANDIN)
print(f"KL stand-in {KL_STANDIN['standin_sha256']} installed for Fisher {KL_STANDIN['fisher_sha256']}: median |A*| "
      f"{np.median(np.abs(KL_STANDIN['MU'])):.3f}, capture gates g0 {_kls_stats['gates'][0].max():.1e} "
      f"g1 {_kls_stats['gates'][1].max():.1e} g2 {_kls_stats['gates'][2].max():.1e}, b vs GK {KL_STANDIN['gk_rel_err']:.1e}")

# %%
FISHER = dt_mla_kl_standin_dead.patched(FISHER, KL_STANDIN)
DSTAR["mla"]["fisher_sha256"] = dt_feasibility_train.fisher_digest(FISHER)
print(f"FISHER patched at {KL_STANDIN.get('dead_heads', [])}: digest {KL_STANDIN['fisher_sha256'][:16]} "
      f"(original {KL_STANDIN.get('original_fisher_sha256', KL_STANDIN['fisher_sha256'])[:16]}); width table fisher "
      f"{DSTAR['mla']['fisher_sha256'][:16]}")

dt_feasibility_arms.check_mla_registry(INIT_ARMS)

# %%
def load_base(name=MODEL, revision=MODEL_REVISION, dtype=torch.float32):
    if revision is None:
        raise RuntimeError(f"{name}: no pinned revision. ⛔ Loading 'main' would make every number "
                           f"depend on whatever the repo holds today.")
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if GRID["model_type"] == "llama":
        tok.add_bos_token = False
    if GRID["model_type"] == "olmo":
        tok.add_bos_token = False
        tok.add_eos_token = False
    _p = "The cat sat on the mat. 12 + 7 = 19"
    if tok(_p).input_ids != tok(_p, add_special_tokens=False).input_ids:
        raise RuntimeError(f"{name}: the tokenizer still adds special tokens to a plain encode")
    m = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype,
                                             attn_implementation="eager")
    impl = getattr(m.config, "_attn_implementation", "unknown")
    if impl != "eager":
        raise RuntimeError(f"attention fell back to {impl!r}; the instrument needs eager")
    m.config.use_cache = False
    m.eval()
    return m, tok

teacher, tok = load_base()
for _p in teacher.parameters():
    _p.requires_grad_(False)
teacher.to(DEV)
teacher.eval()

# %%
import io as _io, re as _re

FEASIBILITY_TASKS = ["lambada", "piqa", "arc_easy", "boolq", "siqa", "openbookqa", "hellaswag",
                     "induction", "kv_synth_N50", "arith_1d",
                     "arc_challenge", "winogrande", "mmlu"]
CHANCE = {"lambada": 0.0, "piqa": 0.50, "arc_easy": 0.25, "boolq": 0.50, "siqa": 1 / 3,
          "openbookqa": 0.25, "hellaswag": 0.25,
          "induction": 0.0, "kv_synth_N50": 0.0, "arith_1d": 0.098,
          "arc_challenge": 0.25, "winogrande": 0.50, "mmlu": 0.25}
PRIMARY_METRIC = {"openbookqa": "acc_norm", "hellaswag": "acc_norm"}
SIZES = {"lambada": (500, 500), "induction": (500, 500), "kv_synth_N50": (500, 500),
         "arith_1d": (500, 500), "piqa": (500, 500), "openbookqa": (500, 500),
         "siqa": (500, 500), "arc_easy": (500, 500), "hellaswag": (500, 500), "boolq": (500, 500),
         "arc_challenge": (500, 500), "winogrande": (500, 500), "mmlu": (500, 500)}

def primary_metric(task):
    return PRIMARY_METRIC.get(task, "acc")

def n_for(task, phase):
    return SIZES[task][0 if phase == "periodic" else 1]

def _dl(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")

def _parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()

def build_lambada():
    out = []
    with _io.open(_dl("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl"),
                  "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ctx, last = json.loads(line)["text"].strip().rsplit(" ", 1)
            out.append({"ctx": ctx, "conts": [last], "gold": 0})
    return out

def build_piqa():
    rows = _parquet(_dl("baber/piqa", "piqa_validation.parquet"))
    return [{"ctx": "Question: " + d["goal"] + "\nAnswer:", "conts": [d["sol1"], d["sol2"]],
             "gold": int(d["label"])} for d in rows]

def build_arc_easy():
    rows = _parquet(_dl("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"))
    num2let = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    letters = ["A", "B", "C", "D", "E"]
    out = []
    for d in rows:
        key = num2let.get(d["answerKey"], d["answerKey"])
        if key not in letters:
            continue
        gold, texts = letters.index(key), list(d["choices"]["text"])
        if gold >= len(texts):
            continue
        out.append({"ctx": "Question: " + d["question"] + "\nAnswer:", "conts": texts, "gold": gold})
    return out

def build_boolq():
    rows = _parquet(_dl("aps/super_glue", "boolq/validation-00000-of-00001.parquet"))
    return [{"ctx": f"{d['passage']}\nQuestion: {d['question']}?\nAnswer:",
             "conts": ["no", "yes"], "gold": int(d["label"])} for d in rows]

def build_siqa():
    rows = _parquet(_dl("lighteval/siqa",
                        "data/validation-00000-of-00001-90bb85eab85fcfa8.parquet"))
    return [{"ctx": f"Question: {d['context']} {d['question']}\nAnswer:",
             "conts": [d["answerA"], d["answerB"], d["answerC"]],
             "gold": int(d["label"]) - 1} for d in rows]

def build_openbookqa():
    rows = _parquet(_dl("allenai/openbookqa", "main/test-00000-of-00001.parquet"))
    out = []
    for d in rows:
        labels, texts = list(d["choices"]["label"]), list(d["choices"]["text"])
        out.append({"ctx": d["question_stem"], "conts": texts, "gold": labels.index(d["answerKey"])})
    return out

def _hellaswag_preprocess(text):
    text = text.strip().replace(" [title]", ". ")
    return _re.sub(r"\[.*?\]", "", text).replace("  ", " ")

def build_hellaswag():
    rows = _parquet(_dl("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"))
    out = []
    for d in rows:
        query = _hellaswag_preprocess(d["activity_label"] + ": " + d["ctx_a"] + " "
                                      + d["ctx_b"].capitalize())
        out.append({"ctx": query, "conts": [_hellaswag_preprocess(e) for e in d["endings"]],
                    "gold": int(d["label"])})
    return out

_SYNTH_TOKEN_MAX = 50253
_SYNTH_VALUE_LO, _SYNTH_VALUE_HI = 100, 500

def _synth_key_pool(min_chars=4, min_id=2000):
    out = []
    for i in range(min_id, _SYNTH_TOKEN_MAX + 1):
        s = tok.decode([i])
        if not s.startswith(" "):
            continue
        w = s[1:]
        if len(w) >= min_chars and w.isalpha() and w.islower() and w.isascii():
            out.append((i, w))
    return out

def build_induction(n_items=2000, seq_len=48, prefix=4, m=8, seed=0):
    ids = [i for i, _ in _synth_key_pool()]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_items):
        s = [ids[j] for j in rng.choice(len(ids), size=seq_len, replace=False)]
        head = tok.decode(s[:prefix])
        target = tok.decode(s[prefix:prefix + m])
        out.append({"ctx": (tok.decode(s) + head).rstrip(), "conts": [target.lstrip()], "gold": 0})
    return out

def build_kv_synth_N50(n_items=2000, n_pairs=50, seed=0):
    words = [w for _, w in _synth_key_pool()]
    rng = np.random.default_rng(seed)
    values = list(range(_SYNTH_VALUE_LO, _SYNTH_VALUE_HI))
    out = []
    for _ in range(n_items):
        ks = rng.choice(len(words), size=n_pairs, replace=False)
        vs = rng.choice(len(values), size=n_pairs, replace=False)
        q = int(rng.integers(0, n_pairs))
        lines = "".join(f"The code for {words[k]} is {values[v]}.\n" for k, v in zip(ks, vs))
        out.append({"ctx": lines + f"The code for {words[ks[q]]} is",
                    "conts": [str(values[vs[q]])], "gold": 0})
    return out

def build_arith_1d(n_items=2000, k_shot=8, seed=0, op="plus"):
    rng = np.random.default_rng(seed)

    def one():
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        return a, b, a + b

    out = []
    for _ in range(n_items):
        shots = []
        for _ in range(k_shot):
            a, b, c = one()
            shots.append(f"\n\nQ: What is {a} {op} {b}?\n\nA: {c}")
        a, b, c = one()
        out.append({"ctx": "".join(shots) + f"\n\nQ: What is {a} {op} {b}?\n\nA:",
                    "conts": [str(c)], "gold": 0})
    return out

def build_arc_challenge():
    rows = _parquet(_dl("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"))
    num2let = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    letters = ["A", "B", "C", "D", "E"]
    out = []
    for d in rows:
        key = num2let.get(d["answerKey"], d["answerKey"])
        if key not in letters:
            continue
        gold, texts = letters.index(key), list(d["choices"]["text"])
        if gold >= len(texts):
            continue
        out.append({"ctx": "Question: " + d["question"] + "\nAnswer:", "conts": texts, "gold": gold})
    return out

def build_winogrande():
    rows = _parquet(_dl("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"))
    out = []
    for d in rows:
        s = d["sentence"]
        i = s.index("_")
        cont = s[i + 1:].strip()
        out.append({"ctx": [s[:i] + d["option1"], s[:i] + d["option2"]], "conts": [cont, cont],
                    "gold": int(d["answer"]) - 1})
    return out

def build_mmlu():
    rows = _parquet(_dl("cais/mmlu", "all/test-00000-of-00001.parquet"))
    out = []
    for d in rows:
        ch = list(d["choices"])
        if len(ch) != 4:
            raise RuntimeError(f"mmlu item with {len(ch)} choices, not 4: {d['question'][:80]!r}")
        head = ("The following are multiple choice questions (with answers) about "
                + " ".join(d["subject"].split("_")) + ".\n\n")
        body = d["question"].strip() + "".join(f"\n{l}. {c}" for l, c in zip("ABCD", ch)) + "\nAnswer:"
        out.append({"ctx": head + body, "conts": ["A", "B", "C", "D"], "gold": int(d["answer"])})
    return out

BUILDERS = {"lambada": build_lambada, "piqa": build_piqa, "arc_easy": build_arc_easy,
            "boolq": build_boolq, "siqa": build_siqa, "openbookqa": build_openbookqa,
            "hellaswag": build_hellaswag, "induction": build_induction,
            "kv_synth_N50": build_kv_synth_N50, "arith_1d": build_arith_1d,
            "arc_challenge": build_arc_challenge, "winogrande": build_winogrande,
            "mmlu": build_mmlu}

REBUILD = False

print(f"task caches under {DATA_DIR}")
TASK_ITEMS = {}
for t in FEASIBILITY_TASKS:
    p = os.path.join(DATA_DIR, f"{t}.json")
    if os.path.exists(p) and not REBUILD:
        items = json.load(open(p, encoding="utf-8"))
        src = "cached"
    else:
        items = BUILDERS[t]()
        with open(p, "w", encoding="utf-8") as f:
            json.dump(items, f)
        src = "BUILT "
    TASK_ITEMS[t] = items
    nopt = sorted({len(i["conts"]) for i in items})
    clen = int(np.mean([len(i["ctx"][0] if isinstance(i["ctx"], list) else i["ctx"]) for i in items]))
    print(f"  {src} {t:<14}{len(items):>6} items  options {str(nopt):<10} mean ctx {clen:>5} chars  "
          f"chance {CHANCE[t]:.3f}  n_per/n_end {SIZES[t]}")

for t in FEASIBILITY_TASKS:
    have, want = len(TASK_ITEMS[t]), n_for(t, "endpoint")
    if have < want:
        raise RuntimeError(f"{t}: endpoint n is {want} but only {have} items exist -- the subsample "
                           f"would silently return {have} and be logged as {want}")
print("\n✔ every task has at least its endpoint n items")
for t in FEASIBILITY_TASKS:
    _bad = [k for k, it in enumerate(TASK_ITEMS[t])
            if isinstance(it["ctx"], list) and len(it["ctx"]) != len(it["conts"])]
    if _bad:
        raise RuntimeError(f"{t}: {len(_bad)} items have a ctx list whose length is not the number "
                           f"of options (first: item {_bad[0]})")
print("✔ every per-option ctx list has one context per option")

# %%
MAX_BATCH = 16
MAX_BATCH_TOKENS = 1536
MAX_LEN = 2048

def subsample(items, n, seed=0):
    if n is None or n >= len(items):
        return items, list(range(len(items)))
    idx = sorted(np.random.default_rng(seed).permutation(len(items))[:n].tolist())
    return [items[i] for i in idx], idx

def _encode(ctx, cont):
    whole = tok(ctx + cont, add_special_tokens=False)["input_ids"]
    c = tok(ctx, add_special_tokens=False)["input_ids"]
    n = len(c)
    if whole[:n] != c:
        n = 0
        while n < min(len(whole), len(c)) and whole[n] == c[n]:
            n += 1
    return whole[:n], whole[n:]

def _requests(items):
    reqs = []
    for i, it in enumerate(items):
        for j, cont in enumerate(it["conts"]):
            ctx = it["ctx"][j] if isinstance(it["ctx"], list) else it["ctx"]
            ce, ke = _encode(ctx, " " + cont)
            if len(ke) == 0:
                ke, ce = ce[-1:], ce[:-1]
            inp = (ce + ke)[-(MAX_LEN + 1):][:-1]
            reqs.append({"i": i, "j": j, "inp": inp, "cont": ke,
                         "inplen": len(inp), "contlen": len(ke)})
    return reqs

def _batches(reqs):
    order = sorted(range(len(reqs)), key=lambda k: -reqs[k]["inplen"])
    cur = []
    for k in order:
        T = reqs[k]["inplen"]
        if cur and (len(cur) + 1 > MAX_BATCH or (len(cur) + 1) * T > MAX_BATCH_TOKENS):
            yield cur
            cur = []
        cur.append(k)
    if cur:
        yield cur

@torch.no_grad()
def score(model, items):
    device = next(model.parameters()).device
    reqs = _requests(items)
    lls = [[0.0] * len(it["conts"]) for it in items]
    grd = [[False] * len(it["conts"]) for it in items]
    for batch in _batches(reqs):
        T = max(reqs[k]["inplen"] for k in batch)
        inp = torch.zeros((len(batch), T), dtype=torch.long)
        for b, k in enumerate(batch):
            inp[b, :reqs[k]["inplen"]] = torch.tensor(reqs[k]["inp"], dtype=torch.long)
        out = model(inp.to(device)).logits.float()
        for b, k in enumerate(batch):
            rq = reqs[k]
            sl = torch.log_softmax(out[b, rq["inplen"] - rq["contlen"]:rq["inplen"], :], dim=-1)
            ct = torch.tensor(rq["cont"], dtype=torch.long, device=device)
            grd[rq["i"]][rq["j"]] = bool((sl.argmax(dim=-1) == ct).all())
            lls[rq["i"]][rq["j"]] = float(sl.gather(1, ct.unsqueeze(-1)).sum())
        del out
    return lls, grd

def evaluate_mc(items, lls, grd):
    assert all(len(it["conts"]) > 1 for it in items), \
        "evaluate_mc got single-continuation items -- argmax over one option always equals gold, so " \
        "accuracy would read 1.0 regardless of the model. Those go to greedy exact match."
    n = len(items)
    acc = np.zeros(n, dtype=bool); accn = np.zeros(n, dtype=bool); marg = np.zeros(n)
    for i, it in enumerate(items):
        g = it["gold"]
        v = np.array(lls[i], dtype=float)
        nb = np.array([max(len(c), 1) for c in it["conts"]], dtype=float)
        acc[i] = int(np.argmax(v)) == g
        accn[i] = int(np.argmax(v / nb)) == g
        other = np.delete(v, g)
        marg[i] = v[g] - (other.max() if len(other) else 0.0)
    return {"acc": acc, "acc_norm": accn, "margin": marg}

def evaluate_greedy(items, lls, grd):
    acc = np.array([bool(g[0]) for g in grd], dtype=bool)
    ll = np.array([v[0] for v in lls], dtype=float)
    return {"acc": acc, "acc_norm": acc, "margin": ll, "ll": ll, "ppl": float(np.exp(-ll.mean()))}

def evaluate(items, lls, grd):
    single = bool(items) and len(items[0]["conts"]) == 1
    return (evaluate_greedy if single else evaluate_mc)(items, lls, grd)

def summarise(m):
    out = {"n": int(len(m["acc"])), "acc": float(m["acc"].mean()),
           "acc_norm": float(m["acc_norm"].mean()), "margin": float(m["margin"].mean())}
    if "ppl" in m:
        out["ppl"] = m["ppl"]
    return out

def run_battery(model, phase, tasks=FEASIBILITY_TASKS, verbose=True):
    was_training = model.training
    model.eval()
    out = {}
    for t in tasks:
        n = n_for(t, phase)
        items, _idx = subsample(TASK_ITEMS[t], n, seed=0)
        t0 = time.time()
        lls, grd = score(model, items)
        s = summarise(evaluate(items, lls, grd))
        s.update(task=t, phase=phase, chance=CHANCE[t], primary=primary_metric(t),
                 primary_value=s[primary_metric(t)], secs=round(time.time() - t0, 1))
        out[t] = s
        if verbose:
            pv, ch = s["primary_value"], CHANCE[t]
            print(f"      {t:<14} n={s['n']:<5} {s['primary']}={pv:.4f} (chance {ch:.3f}, "
                  f"+{pv - ch:+.4f})  margin {s['margin']:+8.3f}  {s['secs']:>5.1f}s")
    if was_training:
        model.train()
    return out

T0_EXPECTED = {
    "optwide_G8":         {"lambada": 0.527, "piqa": 0.662, "arc_easy": 0.554, "siqa": 0.396,
                           "openbookqa": 0.290, "induction": 0.682, "kv_synth_N50": 0.696,
                           "arith_1d": 0.230},
    "optwide_G4":         {"lambada": 0.438, "piqa": 0.625, "arc_easy": 0.503, "siqa": 0.367,
                           "openbookqa": 0.288, "induction": 0.073, "kv_synth_N50": 0.126,
                           "arith_1d": 0.121},
    "optimal_G8":         {"lambada": 0.346, "piqa": 0.609, "arc_easy": 0.462, "siqa": 0.342,
                           "openbookqa": 0.260, "induction": 0.000, "kv_synth_N50": 0.010,
                           "arith_1d": 0.085},
    "pool_G8":            {"lambada": 0.000, "piqa": 0.539, "arc_easy": 0.303, "siqa": 0.341,
                           "openbookqa": 0.294, "induction": 0.000, "kv_synth_N50": 0.000,
                           "arith_1d": 0.000},
    "gauge3B_G8":         {"lambada": 0.000, "piqa": 0.529, "arc_easy": 0.321, "siqa": 0.347,
                           "openbookqa": 0.268, "induction": 0.000, "kv_synth_N50": 0.000,
                           "arith_1d": 0.000},
    "procrustes_simk_G8": {"lambada": 0.000, "piqa": 0.559, "arc_easy": 0.312, "siqa": 0.349,
                           "openbookqa": 0.268, "induction": 0.000, "kv_synth_N50": 0.000,
                           "arith_1d": 0.000},
}
T0_EXPECTED = {}
T0_TOL = 0.05

def check_t0(branch_key, got):
    exp = T0_EXPECTED.get(branch_key)
    if exp is None:
        return f"no t=0 reference for {branch_key} -- not gated", None
    rows, worst = [], 0.0
    for t, want in exp.items():
        if t not in got:
            continue
        have = got[t]["primary_value"]
        dev = abs(have - want)
        worst = max(worst, dev)
        rows.append((t, want, have, dev))
    lines = [f"    t=0 ACCEPTANCE vs the 2026-09-10 run ({branch_key}), tol {T0_TOL}, on each task's "
             f"PRIMARY metric:"]
    for t, want, have, dev in rows:
        flag = "OK " if dev <= T0_TOL else "⚠ OFF"
        lines.append(f"      {flag} {t:<14} ({primary_metric(t):<8}) was {want:.3f}  now {have:.3f}  "
                     f"|dev| {dev:.3f}")
    if worst > T0_TOL:
        lines.append(f"    ⚠ ⚠ worst deviation {worst:.3f} EXCEEDS {T0_TOL}. Either the port is wrong "
                     f"or this is a different checkpoint.")
        lines.append(f"       If induction and kv_synth_N50 are the tasks that moved and the MC tasks "
                     f"did not, suspect the OptimalGQAAttention operation order: correction must come "
                     f"BEFORE rotation. Nothing downstream is interpretable until this is resolved.")
    else:
        lines.append(f"    ✔ reproduces the previous run within {T0_TOL} (worst {worst:.3f}) -- the "
                     f"loader, the skeleton and the forward order are all confirmed.")
    return "\n".join(lines), worst

# %%
from datasets import load_dataset

CORPUS     = "pile"
N_EVAL_DOC = 64
SEQ_LEN    = 512
SEED_EVAL  = 20260912
DOC_OFFSET = 2000

SHUFFLE_BUF = 10_000

if CORPUS == "pile":
    TRAIN_SRC = "monology/pile-uncopyrighted"
    ev = load_dataset("NeelNanda/pile-10k", split="train")
    _eval_text = lambda j: ev[int(j)]["text"]
    _n_eval_src = len(ev)
elif CORPUS == "smoltalk":
    ROLE_TAGS = {"system": "\n<|system|>\n", "user": "\n<|user|>\n", "assistant": "\n<|assistant|>\n"}
    _render = lambda turns: "".join(ROLE_TAGS[t["role"]] + t["content"] for t in turns)
    ev = load_dataset("HuggingFaceTB/smoltalk", "all", split="test")
    TRAIN_SRC = "HuggingFaceTB/smoltalk"
    _eval_text = lambda j: _render(ev[int(j)]["messages"])
    _n_eval_src = len(ev)
else:
    raise ValueError(f"CORPUS must be 'pile' or 'smoltalk', got {CORPUS!r}")

rng = np.random.default_rng(SEED_EVAL)
eval_ids, eval_pick = [], []
for j in rng.permutation(_n_eval_src):
    if CORPUS == "pile" and j < DOC_OFFSET:
        continue
    e = tok(_eval_text(j))["input_ids"]
    if len(e) < SEQ_LEN + 1:
        continue
    eval_ids.append(e[:SEQ_LEN]); eval_pick.append(int(j))
    if len(eval_ids) == N_EVAL_DOC:
        break
if len(eval_ids) != N_EVAL_DOC:
    raise RuntimeError(f"only {len(eval_ids)} eval docs were long enough; need {N_EVAL_DOC}")
EVAL = torch.tensor(eval_ids, dtype=torch.long)
print(f"eval   {N_EVAL_DOC} docs x {SEQ_LEN} tok = {N_EVAL_DOC*SEQ_LEN} positions  "
      f"(corpus={CORPUS}, seed {SEED_EVAL})")

eval_hashes = {hashlib.sha256(_eval_text(j).encode()).hexdigest() for j in eval_pick}

if CORPUS == "pile":
    _fh = globals().get("FISHER_EVAL_HASHES")
    _fsrc = "the Fisher cell, this session"
    if _fh is None:
        import glob
        _fdir = DRIVE_ROOT + "/MyDrive/gaugemla/grid/l3_1b_tx1_kl/fisher"
        _cands = sorted(glob.glob(os.path.join(_fdir, "fisher_*_heldout.npz"))) \
            if os.path.isdir(_fdir) else []
        if len(_cands) == 1:
            _fh = set(np.load(_cands[0])["eval_sha256"].tolist())
            _fsrc = os.path.basename(_cands[0])
        elif len(_cands) > 1:
            raise RuntimeError(
                f"{len(_cands)} Fisher caches in {_fdir}: {[os.path.basename(c) for c in _cands]}. "
                f"Each was fitted on a different corpus, and nothing here can tell which one the "
                f"checkpoints were built against. Remove the stale one(s) before continuing.")

    _fisher_arms = [a for a in (globals().get("WANTED_ARMS") or ())
                    if "fisher" in a or a.startswith("mla_")]
    if _fh is None:
        if _fisher_arms:
            raise RuntimeError(
                f"no Fisher eval-split record is available, but {_fisher_arms} are in WANTED_ARMS. "
                f"Neither FISHER_EVAL_HASHES (this session) nor a cache in "
                f"{DRIVE_ROOT}/MyDrive/gaugemla/fisher was found, so there is NO WAY to show that "
                f"the metric those arms were built from was fitted on documents disjoint from the "
                f"ones scored here. That is the whole leakage control. Run the Fisher cell (it "
                f"writes the record into its own cache), or drop the Fisher arms.")
        print("       no Fisher arms in WANTED_ARMS and no Fisher cache -- eval-split cross-check "
              "not applicable")
    elif _fh != eval_hashes:
        raise RuntimeError(
            f"the Fisher's eval split and this cell's disagree ({_fsrc}): "
            f"{len(_fh - eval_hashes)} documents it thought were eval are not, and "
            f"{len(eval_hashes - _fh)} the other way. The four corpus constants have drifted "
            f"between the two cells, so the Fisher's 'disjoint' fit corpus may overlap the "
            f"documents scored here and the leakage control is void. Reconcile them before reading "
            f"any Fisher-arm number.")
    else:
        print(f"       Fisher's eval split MATCHES this one ({len(eval_hashes)} documents, from "
              f"{_fsrc}) -- its fit corpus is genuinely disjoint")

    _sh = globals().get("SIGMA_EVAL_HASHES")
    _ssrc = "the Sigma cell, this session"
    if _sh is None:
        import glob
        _sdir = DRIVE_ROOT + "/MyDrive/gaugemla/grid/l3_1b_tx1_kl/sigma"
        _scands = sorted(glob.glob(os.path.join(_sdir, "sigma_*_heldout.npz"))) \
            if os.path.isdir(_sdir) else []
        if len(_scands) == 1:
            _sh = set(np.load(_scands[0])["eval_sha256"].tolist())
            _ssrc = os.path.basename(_scands[0])
        elif len(_scands) > 1:
            raise RuntimeError(
                f"{len(_scands)} Sigma caches in {_sdir}: {[os.path.basename(c) for c in _scands]}. "
                f"Each was fitted on a different corpus and nothing here can tell which one the "
                f"checkpoints were built against. Remove the stale one(s).")

    _sigma_arms = [a for a in (globals().get("WANTED_ARMS") or ())
                   if "sigma" in a or a.startswith("mla_")]
    if _sh is None:
        if _sigma_arms:
            raise RuntimeError(
                f"no Sigma eval-split record is available, but {_sigma_arms} are in WANTED_ARMS. "
                f"Neither SIGMA_EVAL_HASHES (this session) nor a cache in {_sdir} was found, so "
                f"there is NO WAY to show the second moment those arms were built from was fitted "
                f"on documents disjoint from the ones scored here -- and Sigma is the least "
                f"determined object in the pipeline. Run the @@SIGMA@@ cell, or drop the arms.")
        print("       no Sigma arms in WANTED_ARMS and no Sigma cache -- eval-split cross-check "
              "not applicable")
    elif _sh != eval_hashes:
        raise RuntimeError(
            f"Sigma's eval split and this cell's disagree ({_ssrc}): "
            f"{len(_sh - eval_hashes)} documents it thought were eval are not, and "
            f"{len(eval_hashes - _sh)} the other way. Sigma's 'disjoint' fit corpus may overlap "
            f"the documents scored here, and the held-out number that licensed this arm would not "
            f"apply to the checkpoint actually built.")
    else:
        print(f"       Sigma's eval split MATCHES this one ({len(eval_hashes)} documents, from "
              f"{_ssrc}) -- its fit corpus is genuinely disjoint")

    _s2h = globals().get("S2NORM_EVAL_HASHES")
    _s2src = "the @@S2@@ block, this session"
    _s2fit = None
    if _s2h is None:
        import glob
        _s2dir = DRIVE_ROOT + "/MyDrive/gaugemla/grid/l3_1b_tx1_kl/s2norm"
        _s2cands = sorted(glob.glob(os.path.join(_s2dir, "s2norm_*.npz"))) \
            if os.path.isdir(_s2dir) else []
        if len(_s2cands) == 1:
            _s2z = np.load(_s2cands[0], allow_pickle=False)
            if "eval_doc_sha256" not in _s2z.files:
                raise RuntimeError(
                    f"the S2 cache {os.path.basename(_s2cands[0])} records no eval_doc_sha256, so "
                    f"there is no way to show the statistic MHA2MLA's selection came from was fitted "
                    f"on documents disjoint from the ones scored here. It was written without the fit "
                    f"and eval hash sets; delete it and re-run the @@S2@@ cell, which passes both.")
            _s2h = set(_s2z["eval_doc_sha256"].tolist())
            _s2fit = set(_s2z["fit_doc_sha256"].tolist()) if "fit_doc_sha256" in _s2z.files else None
            _s2src = os.path.basename(_s2cands[0])
        elif len(_s2cands) > 1:
            raise RuntimeError(
                f"{len(_s2cands)} S2 caches in {_s2dir}: {[os.path.basename(c) for c in _s2cands]}. "
                f"Each was fitted on different ids or a different teacher and nothing here can tell "
                f"which one the checkpoints were built against. Remove the stale one(s).")

    _s2_arms = [a for a in (globals().get("WANTED_ARMS") or ()) if a.endswith("_s2norm")]
    if _s2h is None:
        if _s2_arms:
            raise RuntimeError(
                f"no S2 eval-split record is available, but {_s2_arms} are in WANTED_ARMS. Neither "
                f"S2NORM_EVAL_HASHES (this session) nor a cache in {DRIVE_ROOT}/MyDrive/gaugemla/s2norm "
                f"was found, so there is NO WAY to show that the activation statistic those arms' "
                f"rotary selection came from was fitted on documents disjoint from the ones scored "
                f"here. Run the @@S2@@ block in the init cell (it writes the record into its own "
                f"cache), or drop the MHA2MLA arms.")
        print("       no MHA2MLA arm in WANTED_ARMS and no S2 cache -- eval-split cross-check not "
              "applicable")
    elif _s2h != eval_hashes:
        raise RuntimeError(
            f"the S2 statistic's eval split and this cell's disagree ({_s2src}): "
            f"{len(_s2h - eval_hashes)} documents it thought were eval are not, and "
            f"{len(eval_hashes - _s2h)} the other way. Its 'disjoint' fit corpus may overlap the "
            f"documents scored below, so MHA2MLA's kept rotary pairs may have been chosen on the "
            f"eval set and that arm's numbers would not be its method's.")
    elif _s2fit is not None and _s2fit & eval_hashes:
        raise RuntimeError(
            f"the S2 cache ({_s2src}) records {len(_s2fit & eval_hashes)} FIT documents that are also "
            f"eval documents here. The fit split itself overlaps the scored set -- this is the leak "
            f"directly, not a drift between two beliefs about what eval is.")
    else:
        print(f"       S2's eval split MATCHES this one ({len(eval_hashes)} documents, from {_s2src})"
              + (f" and its {len(_s2fit)}-document fit split is disjoint from it"
                 if _s2fit is not None else " (fit set not recorded)")
              + " -- MHA2MLA's rotary selection is genuinely held out")

# %%
@torch.no_grad()
def kl_docs(t_model, s_model, ids, bs=2):
    out = []
    for i in range(0, ids.shape[0], bs):
        chunk = ids[i:i+bs].to(DEV)
        lt = torch.log_softmax(t_model(chunk).logits.float(), dim=-1)
        ls = torch.log_softmax(s_model(chunk).logits.float(), dim=-1)
        out.extend((lt.exp() * (lt - ls)).sum(-1).mean(dim=1).double().cpu().tolist())
        del lt, ls
    return np.array(out)

_self = kl_docs(teacher, teacher, EVAL)
EPS_NUM = float(np.abs(_self).max())
print(f"EPS_NUM   KL(teacher||teacher) over {EVAL.shape[0]} docs: max |KL| = {EPS_NUM:.3e}")
if EPS_NUM > 1e-3:
    raise RuntimeError(f"self-KL {EPS_NUM:.3e} is too large; the instrument is not trustworthy")
print("          This is the NUMERICAL floor -- what 'identical' reads as. The SAMPLING floor is the")
print("          SE column in the summary. They are DIFFERENT quantities and both get quoted.")
print("          Neither is a threshold for whether an effect MATTERS; that needs a criterion from")
print("          the theory, not from this run's variance.")

# %%
import dt_mla_care_par
dt_mla_care_par.enable()

# %%
import gc as _pygc

@torch.no_grad()
def eval_orig(s_model, ids, bs=2):
    kl_or, ce = [], []
    for i in range(0, ids.shape[0], bs):
        chunk = ids[i:i + bs].to(DEV)
        ls = torch.log_softmax(s_model(chunk).logits.float(), dim=-1)
        lo = torch.log_softmax(teacher(chunk).logits.float(), dim=-1)
        kl_or.extend((lo.exp() * (lo - ls)).sum(-1).mean(dim=1).double().cpu().tolist())
        del lo
        nll = -ls[:, :-1].gather(-1, chunk[:, 1:, None]).squeeze(-1)
        ce.extend(nll.mean(dim=1).double().cpu().tolist())
        del ls
    return np.array(kl_or), np.array(ce)

EVAL_TASKS = ('lambada', 'arc_easy', 'piqa', 'hellaswag', 'openbookqa', 'winogrande', 'arc_challenge', 'boolq',
              'siqa', 'mmlu')

def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()

def full_tasks(model):
    out = {}
    for t in EVAL_TASKS:
        items = TASK_ITEMS[t]
        t0 = time.time()
        lls, grd = score(model, items)
        m = evaluate(items, lls, grd)
        s = summarise(m)
        p = primary_metric(t)
        x = m[p].astype(np.float64)
        s.update(task=t, primary=p, primary_value=s[p], stderr=float(x.std(ddof=1) / math.sqrt(len(x))),
                 chance=CHANCE[t], items_sha=_sha(items), secs=round(time.time() - t0, 1))
        out[t] = s
        print(f"      {t:<14} n={s['n']:<6} {p:<8} {s[p]:.4f} ± {s['stderr']:.4f}"
              + (f"   ppl {s['ppl']:.3f}" if "ppl" in s else "") + f"   {s['secs']:>6.1f}s", flush=True)
    return out

def _write_row(name, row):
    p = os.path.join(ROWS_DIR, f"{name}.json")
    tmp = f"{p}.tmp.{os.environ.get('JOB_ID', os.getpid())}"
    data = (json.dumps(row, indent=1) + "\n").encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    with open(p, "rb") as f:
        if f.read() != data:
            raise RuntimeError(f"{p}: read back something other than what was written")

COMMON = {"tag": MODEL_TAG, "model": MODEL, "model_revision": MODEL_REVISION, "registry_sha": REGISTRY_SHA,
          "script_sha256": SCRIPT_SHA, "repo_head": _head, "mode": MODE, "device": str(DEV),
          "device_name": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu",
          "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
          "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
          "fisher_sha256": DSTAR["mla"]["fisher_sha256"], "sigma_sha256": DSTAR["mla"]["sigma_sha256"],
          "fisher_label_seed": FISHER_LABEL_SEED, "fisher_exclude_top": FISHER_EXCLUDE_TOP,
          "kl_standin_sha256": KL_STANDIN["standin_sha256"], "eps_num": EPS_NUM, "n_doc": int(EVAL.shape[0]),
          "seq_len": int(EVAL.shape[1]), "job_id": os.environ.get("JOB_ID")}

if not os.path.exists(os.path.join(ROWS_DIR, "original.json")):
    print(f"\n=== original ({MODEL})", flush=True)
    _t = time.time()
    _k, _ce = eval_orig(teacher, EVAL)
    row = dict(COMMON, method="original", arm=None, B=None, G=None, frac=1.0, kl_orig_mean=float(_k.mean()),
               ce_mean=float(_ce.mean()), ce_se=float(_ce.std(ddof=1) / np.sqrt(len(_ce))),
               ce_per_doc=[float(x) for x in _ce])
    if TASKS:
        row["tasks"] = full_tasks(teacher)
    row["wall_s"] = round(time.time() - _t, 1)
    _write_row("original", row)
    print(f"    original: self-KL {row['kl_orig_mean']:.1e}, CE {row['ce_mean']:.4f}", flush=True)
else:
    print("=== original: measured -- SKIPPED")

ROWS = {}
for _b in BUDGETS:
    for method, arm in METHODS.items():
        name = f"{method}_B{_b['B']}"
        if os.path.exists(os.path.join(ROWS_DIR, f"{name}.json")):
            ROWS[name] = json.load(open(os.path.join(ROWS_DIR, f"{name}.json"), encoding="utf-8"))
            print(f"=== {name}: measured -- SKIPPED")
            continue
        print(f"\n=== {name}  ({arm} at {_b['label']}, B = {_b['B']}, G = {_b['G']})", flush=True)
        _t = time.time()
        student, _ = kvlab.load_model(MODEL)
        if dt_checkpoint._FINGERPRINT["mha"](student) != DSTAR["base_fingerprint"]:
            raise RuntimeError("the base model is not the one the width table was computed from")
        student, prov, gbl = dt_feasibility_arms.build_and_restructure(
            student, MODEL, arm, _b["G"], dstar=DSTAR, metric=FISHER,
            sigma=SIGMA if arm in dt_feasibility_train.SIGMA_ARMS else None,
            s2norm=S2NORM if arm in dt_feasibility_train.S2NORM_ARMS else None,
            route_sigma=SIGMA if arm in dt_feasibility_train.MLA_ARCH_ARMS else None, B=_b["B"])
        if gbl is not None:
            raise RuntimeError(f"{arm} returned a head grouping; no method here searches one")
        _build_s = time.time() - _t
        fp = dt_feasibility_arms.fingerprint(student, arm)
        wrec = student.mla_width_record
        student.to(DEV)
        student.eval()
        _k, _ce = eval_orig(student, EVAL)
        row = dict(COMMON, method=method, arm=arm, B=_b["B"], G=_b["G"], frac=_b["frac"], label=_b["label"],
                   w=wrec["w"], d_c=wrec["d_c"], provenance=prov, fingerprint=fp,
                   mla_inputs=student.mla_inputs, t0_probe=student.mla_t0_probe,
                   kl_orig_mean=float(_k.mean()), kl_orig_se=float(_k.std(ddof=1) / np.sqrt(len(_k))),
                   kl_orig_per_doc=[float(x) for x in _k], ce_mean=float(_ce.mean()),
                   ce_se=float(_ce.std(ddof=1) / np.sqrt(len(_ce))), ce_per_doc=[float(x) for x in _ce],
                   build_s=round(_build_s, 1))
        print(f"    {name}: KL_orig {row['kl_orig_mean']:.4f} ± {row['kl_orig_se']:.4f}   CE {row['ce_mean']:.4f}   "
              f"w {row['w']}  d_c {row['d_c']}   (built in {_build_s:.0f}s)", flush=True)
        if TASKS:
            row["tasks"] = full_tasks(student)
        row["wall_s"] = round(time.time() - _t, 1)
        _write_row(name, row)
        ROWS[name] = row
        del student
        _pygc.collect()
        if DEV.type == "cuda":
            torch.cuda.empty_cache()

print(f"\n{MODEL_TAG}: KL to the original at conversion, nats/token, mean ± s.e. over {EVAL.shape[0]} documents")
for _b in BUDGETS:
    for method in METHODS:
        r = ROWS[f"{method}_B{_b['B']}"]
        print(f"  {_b['label']:>6}  {method:<9} {r['kl_orig_mean']:8.4f} ± {r['kl_orig_se']:.4f}"
              + (f"   tasks avg {np.mean([r['tasks'][t]['primary_value'] for t in EVAL_TASKS]):.4f}" if TASKS else ""))

if os.environ.get("LARGE_T0_MODULE_LIST"):
    _root = os.path.normcase(os.path.abspath(FEASIBILITY_DIR))
    _mods = sorted({"src/" + os.path.basename(m.__file__)
                    for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and
                    os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == _root})
    with open(os.environ["LARGE_T0_MODULE_LIST"], "w", encoding="utf-8") as _f:
        json.dump({"tag": MODEL_TAG, "modules": _mods}, _f, indent=1)
    print(f"{len(_mods)} pipeline modules imported -> {os.environ['LARGE_T0_MODULE_LIST']}")

if TEST:
    _refs = TEST_REFS
    _b = BUDGETS[0]
    print(f"\nREPRODUCTION TEST, {MODEL_TAG} at {_b['label']}: this run against the paper's rows ({_refs['budget']})")
    _now = {m: ROWS[f"{m}_B{_b['B']}"]["kl_orig_mean"] for m in METHODS}
    _was = {m: _refs[m]["kl_orig_mean"] for m in METHODS}
    for m in METHODS:
        print(f"  {m:<9} now {_now[m]:.4f}   paper row {_was[m]:.4f}   {100 * (_now[m] / _was[m] - 1):+.2f}%")
    _rank_now = sorted(METHODS, key=_now.get)
    _rank_was = sorted(METHODS, key=_was.get)
    print(f"  ranking now   {_rank_now}\n  ranking paper {_rank_was}")
    _worst = max(abs(_now[m] / _was[m] - 1) for m in METHODS)
    print(f"  largest relative difference {100 * _worst:.2f}% (the paper rows are GPU TF32 runs; a few % is the grid's"
          f" known TF32 drift); ranking {'AGREES' if _rank_now == _rank_was else 'DIFFERS'}")
print("done")
