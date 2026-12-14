# results: the 50M training runs, GaugeMLA's task evaluation and the larger models at conversion

**Only `kl_standin_50m/` is GaugeMLA, our method.** The `mla_w{64,16}_ours_unrope_cost` runs in `<model>_gc/` are
its ablation $A_p^{\mathrm{mean}}$, GaugeMLA un-roping by the averaged rotation instead of $A^{\mathrm{KL}}_{ip}$ (the earlier version of the method).

| folder | what it is |
|---|---|
| `kl_standin_50m/<model>/` | GaugeMLA (arm `mla_w64_ours_unrope_cost_kl`, or `mla_w16_ours_unrope_cost_kl` on the grouped-query models), trained for 50M tokens at 25, 12.5 and 6.25% of the KV cache |
| `kl_standin_eval/<model>/` | GaugeMLA's t = 0 initialisations and saved 50M models, and the original model, on the full splits of the ten tasks |
| `<model>_gc/` | TransMLA, MHA2MLA and CARE (arms `mla_w16_*_native_*` on the grouped-query models, each following its authors' released code), and the ablation $A_p^{\mathrm{mean}}$ (arm `mla_w{64,16}_ours_unrope_cost`) |
| `large_model_conversion/<model>/` | GaugeMLA, TransMLA, MHA2MLA and CARE on three larger models, scored at conversion only, with no training: see [Larger models at conversion](#larger-models-at-conversion) |

Every run distils for 50M tokens toward the model's teacher, with the gradient clipped at 1.0, on the same evaluation
documents and training stream. GaugeMLA and $A_p^{\mathrm{mean}}$ start from the same $F_i$ and $\Sigma$ (Fisher label
seed 20261014) and differ only in how each un-roped rotary plane is read out: GaugeMLA by $A^{\mathrm{KL}}_{ip}$ under the KL objective
$A^{\mathrm{KL}}_{ip} = (F^{aa}_{ip})^{-1} F^{ab}_{ip}$, $A_p^{\mathrm{mean}}$ by the plane's average rotation over
the causal offsets.

## Files

- `kl_standin_50m/<model>/G<G>.jsonl` and `<model>_gc/runs/<stamp>/kd_*_<branch>_s42.jsonl` have one row per
  evaluation point: KL to the teacher and to the original model with standard errors and per-document values, CE, the
  task battery at selected points, and gradient norms. Beside them are each run's manifest and reference, the t = 0
  checkpoints' records (`init/`) and the saved models' configs (`models/`).
- On the grouped-query models TransMLA, MHA2MLA and CARE were trained after $A_p^{\mathrm{mean}}$, under a stamp of
  their own (`<model>_gc/runs/grid-<model>_nv-…/`, with the initialisation record `init/_cells_native.json`). The
  other stamp's `_manifest.json` and `_cells.json` still list the earlier builds these replace
  (`mla_w16_transmla_sigma`, `mla_w16_mha2mla_s2norm`), whose runs are not included.
- `kl_standin_eval/<model>/` holds `G<G>_t0.json`, `G<G>_50M.json` and `original.json`.
- `NAMES.txt` in `kl_standin_50m/` and `kl_standin_eval/` gives each model's G per budget (G = 4, 2, 1 is 25, 12.5,
  6.25% on Pythia-410m) and the original file names.
- Weights and fitted matrices (`.npz`) are not included; the initialisation scripts rebuild them.

## Models and teachers

| `<model>` | model | teacher |
|---|---|---|
| `olmo1b` | allenai/OLMo-1B-hf | allenai/OLMo-7B-hf (float32) |
| `p410m` | EleutherAI/pythia-410m | EleutherAI/pythia-2.8b (float32) |
| `slm1p6b` | stabilityai/stablelm-2-1_6b | stabilityai/stablelm-2-12b (float32) |
| `q0p5b` | Qwen/Qwen1.5-0.5B | Qwen/Qwen1.5-4B (float32) |
| `l3_1b` | meta-llama/Llama-3.2-1B | meta-llama/Llama-3.1-8B (float32) |
| `tl1b` | TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T | meta-llama/Llama-2-7b-hf (float32) |
| `sm360m` | HuggingFaceTB/SmolLM-360M | HuggingFaceTB/SmolLM2-1.7B (float32) |

## The task battery

The run rows log 13 tasks: the paper's ten (LAMBADA, ARC-Easy, ARC-Challenge, PIQA, HellaSwag, OpenBookQA,
WinoGrande, BoolQ, SIQA and MMLU) and three synthetic probes the paper does not report:

- `induction`: a random 48-token sequence followed by its first 4 tokens again; the model must continue it with the
  next 8 tokens by copying.
- `kv_synth_N50`: fifty lines of the form "The code for ⟨word⟩ is ⟨number⟩.", then one of the words again; the model
  must recall its number.
- `arith_1d`: eight worked examples of one-digit addition, then a new pair of digits to add.

## Larger models at conversion

`large_model_conversion/<model>/rows/` holds every method's scores at conversion on three larger models. Nothing is
trained, so there is no teacher.

| `<model>` | model |
|---|---|
| `p6p9b` | EleutherAI/pythia-6.9b |
| `l2_7b` | meta-llama/Llama-2-7b-hf |
| `l3_8b` | meta-llama/Llama-3.1-8B |

- `original.json` is the original model. `<method>_B<B>.json` is one method (GaugeMLA, TransMLA, MHA2MLA or CARE) at
  one KV cache budget, where B is the width cached per token per layer and the row's `label` is the budget (25%,
  12.5% or 6.25%).
- Each row has the KL to the original model on the 64 evaluation passages (`kl_orig_mean`, its standard error and the
  per-document values), the cross-entropy, and `tasks`, the ten tasks on their full splits with LAMBADA's perplexity.
- GaugeMLA is built from one draw of $F_i$ (Fisher label seed 20261014). Every method of a model reads the same fits
  of $F_i$ and $\Sigma$ (`fisher_sha256`, `sigma_sha256`).

## KL at conversion and after 50M tokens

<!-- generated by make_readme_tables.py from the paper's tables; every number re-derived from results/ -->

### KL to the teacher

**KL to the teacher, at t = 0 and after 50M tokens of knowledge distillation.**

| model | method | 6.25%, t = 0 | 6.25%, 50M | 12.5%, t = 0 | 12.5%, 50M | 25%, t = 0 | 25%, 50M |
|---|---|---|---|---|---|---|---|
| Pythia-410m | GaugeMLA | **3.384** | **0.662** | **1.236** | **0.461** | **0.500** | **0.379** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 3.421 | 0.669 | 1.371 | 0.464 | 0.621 | 0.379 |
|  | TransMLA | 4.561 | 0.681 | 2.990 | 0.481 | 1.134 | 0.395 |
|  | MHA2MLA | 4.768 | 0.774 | 3.930 | 0.541 | 2.862 | 0.431 |
|  | CARE | 4.567 | 0.681 | 2.919 | 0.482 | 1.090 | 0.412 |
| StableLM-2-1.6B | GaugeMLA | **2.099** | **0.534** | **0.856** | **0.432** | **0.449** | **0.376** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 2.117 | 0.537 | 0.912 | 0.434 | 0.534 | 0.379 |
|  | TransMLA | 2.976 | 0.541 | 0.975 | 0.441 | 0.497 | 0.383 |
|  | MHA2MLA | 7.901 | 0.698 | 4.534 | 0.561 | 3.857 | 0.480 |
|  | CARE | 2.913 | 0.542 | 0.976 | 0.442 | 0.497 | 0.384 |
| Qwen1.5-0.5B | GaugeMLA | **3.919** | **0.746** | **1.515** | **0.540** | **0.693** | **0.463** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 4.037 | 0.755 | 1.697 | 0.545 | 0.877 | 0.469 |
|  | TransMLA | 5.222 | 0.765 | 4.766 | 0.565 | 2.442 | 0.482 |
|  | MHA2MLA | 6.512 | 1.097 | 4.888 | 0.829 | 3.977 | 0.688 |
|  | CARE | 5.247 | 0.766 | 4.686 | 0.566 | 2.424 | 0.482 |
| OLMo-1B | GaugeMLA | **2.651** | **0.463** | **1.160** | **0.388** | **0.651** | **0.348** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 3.091 | 0.469 | 2.304 | 0.397 | 2.142 | 0.358 |
|  | TransMLA | 5.011 | 0.484 | 4.173 | 0.408 | 3.329 | 0.380 |
|  | MHA2MLA | 7.210 | 0.581 | 7.762 | 0.487 | 4.762 | 0.439 |
|  | CARE | 5.043 | 0.486 | 4.058 | 0.409 | 3.314 | 0.387 |
| SmolLM-360M | GaugeMLA | **3.989** | **1.305** | **2.802** | **0.763** | **1.686** | **0.544** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 4.279 | 1.328 | 3.235 | 0.798 | 2.457 | 0.580 |
|  | TransMLA | 4.209 | 1.669 | 3.792 | 1.054 | 3.514 | 0.777 |
|  | MHA2MLA | 7.602 | 2.041 | 8.100 | 1.476 | 9.313 | 1.056 |
|  | CARE | 4.198 | 1.665 | 3.785 | 1.055 | 3.516 | 0.777 |
| TinyLlama-1.1B | GaugeMLA | **4.401** | **0.859** | **3.576** | **0.523** | **2.931** | **0.371** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 4.237 | 0.860 | 3.701 | 0.528 | 3.318 | 0.379 |
|  | TransMLA | 4.455 | 1.033 | 4.305 | 0.585 | 4.016 | 0.421 |
|  | MHA2MLA | 7.844 | 1.410 | 7.976 | 0.929 | 6.908 | 0.661 |
|  | CARE | 4.453 | 1.034 | 4.239 | 0.590 | 4.019 | 0.421 |
| Llama-3.2-1B | GaugeMLA | 5.837 | **0.789** | **3.678** | **0.590** | **2.180** | **0.479** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 5.711 | 0.802 | 4.833 | 0.601 | 3.974 | 0.491 |
|  | TransMLA | 5.569 | 0.993 | 5.158 | 0.766 | 5.106 | 0.640 |
|  | MHA2MLA | 7.400 | 1.325 | 6.527 | 1.065 | 5.294 | 0.857 |
|  | CARE | **5.553** | 0.995 | 5.079 | 0.768 | 5.143 | 0.639 |

### KL to the original model

**KL to the original model, at t = 0 and after 50M tokens of knowledge distillation.**

| model | method | 6.25%, t = 0 | 6.25%, 50M | 12.5%, t = 0 | 12.5%, 50M | 25%, t = 0 | 25%, 50M |
|---|---|---|---|---|---|---|---|
| Pythia-410m | GaugeMLA | **3.083** | **0.367** | **0.927** | **0.168** | **0.177** | **0.086** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 3.119 | 0.375 | 1.065 | 0.170 | 0.302 | 0.087 |
|  | TransMLA | 4.253 | 0.387 | 2.684 | 0.185 | 0.823 | 0.101 |
|  | MHA2MLA | 4.465 | 0.481 | 3.626 | 0.247 | 2.556 | 0.140 |
|  | CARE | 4.259 | 0.387 | 2.613 | 0.185 | 0.778 | 0.118 |
| StableLM-2-1.6B | GaugeMLA | **1.797** | **0.241** | **0.540** | **0.139** | **0.119** | **0.081** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 1.815 | 0.245 | 0.598 | 0.141 | 0.208 | 0.083 |
|  | TransMLA | 2.680 | 0.250 | 0.660 | 0.146 | 0.167 | 0.088 |
|  | MHA2MLA | 7.601 | 0.408 | 4.237 | 0.270 | 3.556 | 0.185 |
|  | CARE | 2.616 | 0.251 | 0.662 | 0.147 | 0.168 | 0.088 |
| Qwen1.5-0.5B | GaugeMLA | **3.501** | **0.399** | **1.075** | **0.198** | **0.224** | **0.123** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 3.618 | 0.408 | 1.264 | 0.203 | 0.420 | 0.129 |
|  | TransMLA | 4.812 | 0.417 | 4.354 | 0.220 | 2.012 | 0.141 |
|  | MHA2MLA | 6.094 | 0.741 | 4.468 | 0.480 | 3.556 | 0.341 |
|  | CARE | 4.836 | 0.418 | 4.273 | 0.221 | 1.994 | 0.141 |
| OLMo-1B | GaugeMLA | **2.418** | **0.282** | **0.909** | **0.208** | **0.378** | **0.168** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 2.861 | 0.289 | 2.071 | 0.215 | 1.903 | 0.175 |
|  | TransMLA | 4.785 | 0.301 | 3.946 | 0.224 | 3.098 | 0.194 |
|  | MHA2MLA | 6.985 | 0.394 | 7.541 | 0.301 | 4.536 | 0.252 |
|  | CARE | 4.817 | 0.303 | 3.831 | 0.224 | 3.083 | 0.201 |
| SmolLM-360M | GaugeMLA | **3.598** | **0.944** | **2.405** | **0.397** | **1.282** | **0.175** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 3.887 | 0.966 | 2.841 | 0.433 | 2.060 | 0.210 |
|  | TransMLA | 3.817 | 1.308 | 3.401 | 0.689 | 3.119 | 0.409 |
|  | MHA2MLA | 7.212 | 1.679 | 7.701 | 1.112 | 8.905 | 0.691 |
|  | CARE | 3.806 | 1.305 | 3.394 | 0.690 | 3.121 | 0.408 |
| TinyLlama-1.1B | GaugeMLA | **4.166** | **0.674** | **3.343** | **0.339** | **2.696** | **0.189** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 4.001 | 0.674 | 3.464 | 0.345 | 3.080 | 0.199 |
|  | TransMLA | 4.219 | 0.843 | 4.068 | 0.400 | 3.779 | 0.236 |
|  | MHA2MLA | 7.608 | 1.219 | 7.741 | 0.741 | 6.672 | 0.473 |
|  | CARE | 4.217 | 0.844 | 4.002 | 0.404 | 3.783 | 0.237 |
| Llama-3.2-1B | GaugeMLA | 5.484 | **0.481** | **3.323** | **0.285** | **1.824** | **0.176** |
|  | $A_p^{\mathrm{mean}}$ (ablation) | 5.359 | 0.493 | 4.483 | 0.295 | 3.623 | 0.190 |
|  | TransMLA | 5.217 | 0.678 | 4.804 | 0.453 | 4.754 | 0.330 |
|  | MHA2MLA | 7.043 | 1.006 | 6.173 | 0.747 | 4.937 | 0.545 |
|  | CARE | **5.202** | 0.680 | 4.726 | 0.454 | 4.790 | 0.329 |

GaugeMLA is our method; $A_p^{\mathrm{mean}}$ is its un-roping ablation (the earlier GaugeMLA, which un-ropes by the mean rotation over the offsets), shown beside it and left out of the bolding. Bold is the lowest of GaugeMLA, TransMLA, MHA2MLA and CARE for that model, budget, time and KL. At t = 0, GaugeMLA and $A_p^{\mathrm{mean}}$ are the initialisation each run trained from; the paper reports the mean over five draws of $F_i$.
