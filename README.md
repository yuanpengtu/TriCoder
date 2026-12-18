<div align="center">

# TriCoder: One Visual Coder for 3D Modeling, 2D Graphics, and Scientific Plots

[Yuanpeng Tu](https://yuanpengtu.github.io/)<sup>1</sup>, Zhe Wang<sup>2</sup>, Shanlin Sun<sup>2</sup>, Yunpeng Chen<sup>3</sup>

<sup>1</sup>The University of Hong Kong &nbsp;·&nbsp; <sup>2</sup>University of California, Irvine &nbsp;·&nbsp; <sup>3</sup>National University of Singapore

[![Paper](https://img.shields.io/badge/Paper-ResearchGate-00ccbb?style=flat-square)](https://www.researchgate.net/publication/419454146_TriCoder_One_Visual_Coder_for_3D_Modeling_2D_Graphics_and_Scientific_Plots)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72ff?style=flat-square)](https://yuanpengtu.github.io/tricoder/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-TriCoder--8B-ffc107?style=flat-square)](https://huggingface.co/Tuyuanpeng/TriCoder)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-b31b1b?style=flat-square)](supplementary.pdf)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

<p align="center"><img src="assets/teaser.png" width="100%"></p>

## 🔥 News

- **[2026/12]** The paper is available on [ResearchGate](https://www.researchgate.net/publication/419454146_TriCoder_One_Visual_Coder_for_3D_Modeling_2D_Graphics_and_Scientific_Plots).
- **[2026/12]** Code, checkpoints ([🤗 Tuyuanpeng/TriCoder](https://huggingface.co/Tuyuanpeng/TriCoder)) and supplementary material are released.

## 💡 TL;DR

One 8B vision-language model, trained with mixed LoRA SFT and then multi-task GRPO on seven benchmarks, improves over its own SFT start on **3D modeling** (Blender Python), **2D visual-to-code** (charts, web pages, molecules, SVG) and **scientific plots** (Python, R, LaTeX) at once, with **no multi-task tax**. What matters is **consistency between training and evaluation**: *execute as you evaluate*, and *sample what you differentiate*.

## ✨ Highlights

- **One generalist, three program families.** No task-specific heads, loss weights, advantage normalization or gradient projection; at equal data it matches the 2D and 3D specialists and beats the plot specialist.
- **Two consistency rules.** Rewards come from running each program in the benchmark's own sandbox, and rollouts are sampled from the distribution the learner differentiates; a truncated sampler with a full-softmax learner collapsed our first run within about 100 steps.
- **Gains over its SFT start in every family:** +7.5 text-to-3D executability, +17.0 / +10.2 / +21.6 plot MMOS in Python / R / LaTeX, +14.9 Image2Struct, and parity with the 2D-only VinciCoder-8B on 2D.
- **An honest look at 3D.** RL sharpens rather than expands (nine in ten outputs on unseen 3D generators copy a training program); a frozen test-time geometry fit adds 20.4 points of tight-Chamfer accuracy, and a model-free visual hull shows the 3D metrics mostly reward silhouettes.

<p align="center"><img src="assets/transfer.png" width="85%"></p>
<p align="center"><sub><b>Where the gains come from.</b> (a) Gain over SFT-clean when RL uses only one family's share of the data or all of it. (b) TriCoder minus the specialist trained on the same per-family data.</sub></p>

<p align="center"><img src="assets/qualitative.png" width="100%"></p>
<p align="center"><sub><b>Qualitative results, drawn at random.</b> Target, SFT-orig and TriCoder renders with each benchmark's per-problem metric.</sub></p>

## 📦 What is in this repository

Code release for the paper *TriCoder: One Visual Coder for 3D Modeling, 2D Graphics, and Scientific Plots*. It contains

* **`tricoder/`** – training and evaluation code
  * `training/sft/` – LoRA / full fine-tuning of Qwen3-VL-8B-based models
    (manifest loader, multimodal collator, FSDP trainer, checkpoint/resume/export);
  * `training/grpo.py` – multi-task GRPO launcher around the pinned EasyR1 trainer
    (the shared-sampler fix, task mix, seeds, ablation switches);
  * `rewards/` – the reward functions (2D DINOv2 render similarity, SVG SSIM
    term, 3D four-view DINOv2 + F-score, FigCodeBench-routed plot rewards,
    structure-term ablations), all executed in the benchmark's own sandbox;
  * `sandbox/` – the execution sandbox: a local bubblewrap/systemd runner, a
    pluggable executor-service client with a reference local executor, the
    Blender 5.0 runner for 3DCodeBench programs and its runtime builder;
  * `eval/` – evaluation harnesses for 3DCodeBench, ChartMimic, Design2Code,
    Image2Struct, ChemDraw, UniSVG and FigCodeBench (Python/R/LaTeX), the frozen
    VLM judge, and the case-paired statistics used for every table;
  * `data/` – data preparation: asset download/verification, 3DCodeData split and
    manifests, RL corpus conversion, the R/TikZ translation pipeline, the stage-2
    RL supplement, the 50/30/20 RL task mix and the decontaminated SFT manifests;
  * `io/storage.py` – a local-filesystem object store behind every `store://` URI.
* **`testtime3d/`** – test-time geometry fitting and sample selection for
  image-to-3D (silhouette fit, part fit, DeformFit ablation, DINO selection,
  visual-hull baseline, Uni3D scoring) and the pre-registered dev->test protocol
  (Rule L, Rule S, frozen test evaluation).
* **`configs/`** – the SFT experiment config, the GRPO recipe, source registry,
  pinned 3DCodeBench target inventory, DINOv2 payload hashes and FigCodeBench tiers.
* **`scripts/`** – thin command-line entry points (`python scripts/<name>.py --help`).

All modules can also be run as `python -m <module>` from the repository root.

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
# a CUDA build of PyTorch for your platform (experiments: torch 2.8, CUDA 12.8)
pip install -r requirements.txt -r requirements-eval.txt
# GRPO trainer: VinciCoder's EasyR1 fork at the pinned revision
git clone https://github.com/DocTron-hub/VinciCoder third_party/VinciCoder
git -C third_party/VinciCoder checkout 6367f85fa9267fc59ce880beaac0cf4fa5a58553
# official 3DCodeBench evaluator (core/ and metrics/)
git clone https://github.com/gaoypeng/3dcodebench third_party/3dcodebench
git -C third_party/3dcodebench checkout 42c7780ed3fcbd466f17f058f62e7996233777f7
export TRICODER_3DCB_EVALUATOR=$PWD/third_party/3dcodebench
# official Design2Code and UniSVG scorers (not redistributed; executed from these checkouts)
git clone https://github.com/NoviScl/Design2Code third_party/Design2Code
git -C third_party/Design2Code checkout 7a575e4c33f417c4be5c64072b8f5798de0d0f99
export TRICODER_D2C_EVALUATOR=$PWD/third_party/Design2Code
git clone https://github.com/Ryanlijinke/unisvg.github.io third_party/unisvg
git -C third_party/unisvg checkout 9117dc28aa83123c6f50fc98aacabdd8772fc912
export TRICODER_UNISVG_EVALUATOR=$PWD/third_party/unisvg
export TRICODER_STORE_ROOT=/path/to/object_store     # backs every store:// URI
```

Environment variables used across the package:

| Variable | Meaning |
|---|---|
| `TRICODER_STORE_ROOT` | local directory that backs `store://` URIs (runtime archives, checkpoints, published artifacts) |
| `TRICODER_SANDBOX_CLIENT_ID` | client id passed to the sandbox executor CLI (default `tricoder`) |
| `TRICODER_SANDBOX_CLI_SHA256` | optional pin of the executor CLI binary used by GRPO |
| `TRICODER_BLENDER_RUNTIME_URI`, `TRICODER_BLENDER_RUNTIME_SHA256` | Blender squashfs runtime for 3D programs |
| `TRICODER_ACCELERATOR_DEVICE_NAMES` | optional comma-separated allow-list of CUDA device names |
| `TRICODER_3DCB_EVALUATOR` | official 3DCodeBench evaluator checkout |
| `TRICODER_D2C_EVALUATOR` | official Design2Code checkout; its scoring functions are executed with small runtime patches that do not change scores (`tricoder/eval/design2code.py`) |
| `TRICODER_UNISVG_EVALUATOR` | official UniSVG evaluation checkout; `evaluate_images` and `fix_svg` are executed from its `evaluation.py` |
| `TRICODER_TT3D_WORKDIR`, `TRICODER_ASSETS`, `TRICODER_BLENDER` | test-time 3D workspace, model weights and Blender binary (`testtime3d/paths.py`) |

### Execution sandbox

Every generated program, in training and in evaluation, runs only in the
sandbox, with each benchmark's own rendering scripts and limits no looser than
the benchmark's. Two interchangeable backends exist:

* `--render-backend local` (`tricoder/sandbox/local.py`): bubblewrap
  (`--unshare-all`, no network) inside a `systemd-run --user` unit with memory,
  PID and wall-time limits; needs `bwrap`, `systemd-run`, a Python runtime with
  `requirements-render.txt`, a Playwright Chromium and a TeX Live tree.
* `--render-backend sandbox` (`tricoder/sandbox/service.py`): requests are sent
  through an executor CLI that speaks a small JSONL protocol (documented in
  `tricoder/sandbox/local_executor.py`). `scripts/sandbox_executor.py` is a
  reference implementation that runs each request as a local subprocess; run it
  as root inside a disposable VM or container, because the trusted wrappers
  create unprivileged, network-private systemd units (and the Blender wrapper
  loop-mounts the read-only runtime image). Runtime archives
  (`store://tricoder/<name>/runtime.tar.gz`, `tricoder/sandbox/runtimes.py`) are
  pinned by SHA-256.

**Assembling the 2D/plot runtimes from public packages.** The runtime archives we used are not
included (see "Known gaps"), but equivalent runtimes can be assembled from public packages:
a Python environment with `requirements-render.txt` (RDKit included) plus `epam.indigo` for
ChemDraw programs that import Indigo; Chromium via `playwright install chromium`; a TeX Live
2020 tree with Poppler (`pdftoppm`); and R with the packages FigCodeBench's R references load
(mostly `ggplot2`). Point the sandbox at them and update the SHA-256 pins in
`tricoder/sandbox/runtimes.py`. Renders may differ slightly from ours where package versions differ.

Build the Blender 5.0.1 runtime image for 3D programs with
`python scripts/build_blender_runtime.py --help` (official Linux tarball plus
`requirements-blender-sandbox.txt`).

## Data preparation (public benchmarks and training data)

`python -m tricoder.data.prepare_assets --help` downloads and SHA-verifies the
pinned public snapshots (Qwen3-VL-8B-Instruct, DINOv2-L, ChartMimic, UniSVG,
Design2Code / Design2Code-hf, Image2Struct-latex, CoSyn-400K chemical) into
`<project>/models` and `<project>/datasets` and writes the verified inventories
that the evaluation modules check. The remaining sources:

| Benchmark / data | Source (revision) | Expected layout under `--dataset-root` |
|---|---|---|
| 3DCodeBench + 3DCodeData | `hf://datasets/YipengGao/3DCode` (`0db485b`) | `3DCode/3DCodeBench/<Category>_seed0/`, `3DCode/3DCodeData/data/train.parquet` |
| ChartMimic | `ChartMimic/ChartMimic` (`92ba5b97`, dataset `0c46ca51`) | `ChartMimic/dataset-iclr.tar.gz`, `ChartMimic/dimentions_info.jsonl` |
| Design2Code | `SALT-NLP/Design2Code-hf` (`9d23e96b`) | `Design2Code-hf/data/*.parquet`, `Design2Code/_verified_inventory.json`, `models/openai-clip-vit-b-32/` |
| Image2Struct | `stanford-crfm/image2struct-latex-v1` | `Image2Struct-latex/plot/validation-*.parquet` |
| ChemDraw | `allenai/CoSyn-400K` (chemical validation split) | `CoSyn-400K/chemical/validation-*.parquet` |
| UniSVG | `lili24/UniSVG` (`0f702efb`) | `UniSVG/test.json`, `UniSVG/png.zip`, `models/clip-vit-large-patch14-336`, `models/lpips` |
| FigCodeBench | `hf://datasets/CCZZJJ/FigCodeBench` (`96844b8b`) + `github.com/zijianchen98/FigCodeBench` (`89f78161`) | `FigCodeBench/figcodebench-<rev>.tar`, `FigCodeBench/FigCodeBench-<rev>.tar.gz` |
| VinciCoder SFT / RL data | `DocTron-Hub/VinciCoder-1.6M-SFT` (`974a038`), `DocTron-Hub/VinciCoder-42k-RL` (`ec76524`) | see `tricoder/data/prepare_rl.py`, `prepare_rl_corpus.py` |

Training data pipeline (each step is a module with `--help`):

1. **3D split and manifests.** `tricoder.data.normalize_3dcode_source` /
   `audit_3dcode_dataset` read 3DCodeData; `build_3dcode_split` makes the
   lineage-grouped train/validation/test split (official test instances and
   target hashes excluded; `configs/3dcodebench_official_target_inventory.json`);
   `row_evidence` executes every retained target once in the sandbox Blender
   runtime and records its four views; `build_3dcode_manifests` writes the
   text-to-3D / image-to-3D records in the official single-shot format.
2. **R / TikZ plot programs.** `tricoder.data.rplot_pilot` and `tikz_pilot`
   generate translations of VinciCoder Python plotting programs;
   `tricoder.data.translation.*` replays them in a clean sandbox
   (`replay_renders`), filters them by render similarity and FigCodeBench /
   3DCodeBench near-duplicates (`filter_pairs`, `decontam`) and exports SFT rows
   (`export_pairs`) and RL problems (`export_rl`).
3. **Decontaminated SFT manifests.** `tricoder.data.sft_decontam_manifest`
   removes the frozen drop list (3D instances identical to test problems,
   near-blank instances, replay rows, one RL prompt) and applies the repair of
   truncated plotting programs.
4. **RL data.** `tricoder.data.prepare_rl` / `prepare_rl_corpus` convert the
   VinciCoder RL corpus (with held-out exclusions); `stage2_supplement` adds the
   R, TikZ, Python-plot and 3D rows; `rl_mix` builds the fixed task mix
   (2D/3D/plots = 50/30/20, 237 steps x 256 prompts = 60,672 prompts).

## Supervised fine-tuning

`configs/experiments.json` is the frozen SFT experiment description. TriCoder's
SFT is run `C-lora`: start from `DocTron-Hub/VinciCoder-8B-SFT`, LoRA rank 64
(alpha 64, dropout 0) on the language model's attention and MLP projections,
vision encoder and projector frozen, learning rate 4e-4, 145M-token budget,
mixture by supervised tokens 3D 0.8 (text/image 50/50) + 2D 0.2, context
34,816 tokens, up to 4,096 image tokens, bf16, seed 42.

```bash
python scripts/sft_runtime_config.py --help   # strict runtime config for one run
python scripts/train_sft.py --config configs/experiments.json --run-id C-lora \
    --data-dir DATA --model-a MODELS/Qwen3-VL-8B-Instruct --model-b MODELS/VinciCoder-8B-SFT \
    --readiness-dir READINESS --source-uri store://tricoder/data --output-uri store://tricoder/runs/sft \
    --train-dir /scratch/train --results results.json --max-wall-seconds 86400
```

`train_sft.py` writes the runtime config and runs the trainer
(`tricoder.training.sft.cli --execute`) under `torch.distributed.run` on the
node's GPUs; checkpoints, the inference export and the summary are published
under `--output-uri`.

## Multi-task GRPO

`tricoder/training/grpo.py` validates every input against SHA-256 pins, then
launches EasyR1 with the locked recipe `configs/grpo_virl_8b.yaml`: GRPO with
group-normalized advantages, 256 prompts x 8 rollouts per step, one optimizer
step per batch (`ppo_epochs=1`, global batch 256, so the importance ratio is 1
and clipping never activates), no KL term, AdamW bf16, constant learning rate
1e-6, full-parameter updates including the vision tower, 10,240 response tokens.
With `--stage2-supplement-receipt` (the multi-task run) it applies the shared
sampler: **every task samples at temperature 0.7 with top-p 1 and no top-k, and
the actor computes log-probabilities at the same temperature** (see the comment
at the override in `build_plan`). Rollouts whose rendering failed for
infrastructure reasons get their group's mean reward, i.e. zero advantage
(`tricoder.rewards.grpo_reward.mask_render_failures`).

Rewards (`tricoder/rewards/grpo_reward.py:compute_score`) are
`0.1 * format + 0.9 * visual`; unparsable code earns 0 and a program that fails
to run or render earns only the format term:

* 2D: VinciCoder's DINOv2 render similarity (`tricoder/rewards/reward.py`); with
  `--svg-ssim`, SVG rows use `0.8 * DINOv2 + 0.1 * SSIM` for the visual part;
* 3D: the program runs in the sandbox Blender runtime from the four reference
  viewpoints; visual = `0.85 * mean four-view DINOv2 + 0.15 * F-score@0.05`
  (`tricoder/rewards/reward_3d.py`);
* plots (R, FigCodeBench-worded LaTeX and Python): rendered with FigCodeBench's
  own worker, timeouts and per-language runtime archives, then DINOv2.

Example (main run; the second seed adds `--train-seed 2`):

```bash
python scripts/train_grpo.py --execute --runtime gpu4 --nnodes 8 \
  --actor-gpus-per-node 4 --tensor-parallel-size 4 --reward-gpus 4 \
  --conversion-receipt RL/conversion/receipt.json \
  --checkpoint-manifest SFT/checkpoint_manifest.json --gate-manifest gates.json \
  --dino-model-path MODELS/dinov2-large --image-dir RL/images \
  --render-backend sandbox --sandbox-cli ./executor.sh \
  --sandbox-runtime-uri store://tricoder/<sandbox-runtime>/runtime.tar.gz \
  --sandbox-runtime-sha256 <sha256 of that archive> \
  --render-worker tricoder/sandbox/render_worker.py \
  --render-runtime . --browser-root . --tex-root . \
  --stage2-supplement-receipt RL/mix/receipt.json --svg-ssim \
  --output-dir runs/grpo_seed1
```

`--runtime` selects the host shape: `gpu4` (4 GPUs per node, the setting we used), `gpu2` (2 GPUs per node) or `local`. Without `--execute` the launcher only prints the validated plan. The checkpoint
manifest (`kind`, model id/revision, payload hashes) and the gate manifest
(`frozen_manifest`, `token_inventory`, `overlap_protocol`, `scorer_parity`,
`model_compatibility` evidence documents) are described in the module
docstring. Multi-node runs need an existing Ray cluster (`RAY_ADDRESS`); one
additional node hosts the reward workers. Ablation switches used in the
analysis: `--adv-norm`, `--adv-task-balance`, `--task-subset`, `--coverage`
(temperature 1.0, 16 x 128), `--geometry`, `--part-geometry`,
`--image-silhouette`, `--swd-geometry`, `--structure-references`,
`--xlang-synergy`, `--grad-conflict`, `--reward-aggregation gdpo`.

The reward logs per-route diagnostics every step (`routes()`: share of
zero-variance groups, median group std, share of groups with no executed
rollout). The collapse alarm from the paper fires when, for two consecutive
steps, any of these holds against its median over the preceding window: actor
gradient norm > 2x, mean token entropy > 1.3x, or response truncation rate > 3%
and > 2x (the monitoring script itself is not included).

## Evaluation

3DCodeBench (official protocol: temperature 0.7, 16,384 tokens, up to three
resamples while the answer does not parse; three sampling seeds via
`--seed-base 0/1/2`):

```bash
python scripts/eval_3dcodebench.py --model CKPT --label tricoder --task image_to_3d \
  --benchmark-root DATA/3DCode/3DCodeBench --reference-root REFS \
  --evaluator-root $TRICODER_3DCB_EVALUATOR --sandbox-cli ./executor.sh \
  --siglip2 MODELS/siglip2 --uni3d-repo MODELS/uni3d_repo --uni3d-ckpt MODELS/uni3d/model.pt \
  --output-dir out/3dcb_image_s0 --seed-base 0
```

2D suite and FigCodeBench (greedy; failures stay in the denominator):

```bash
python scripts/eval_2d_plots.py --benchmark figcodebench --model CKPT --dataset-root DATA \
  --output-dir out/fcb --sandbox-cli ./executor.sh --render-worker tricoder/sandbox/render_worker.py \
  --sandbox-runtime-uri ... --sandbox-runtime-sha256 ... \
  --sandbox-python-runtime-uri ... --sandbox-python-runtime-sha256 ...
# --benchmark: chartmimic | design2code | image2struct | chemdraw | unisvg |
#              figcodebench | figcodebenchr | figcodebenchlatex (and *dev dev sets)
python scripts/eval_judge.py --help     # ChartMimic high-level / FigCodeBench MMOS judge
python scripts/tables_3dcodebench.py --help   # paired bootstrap (10k) + exact McNemar
python scripts/tables_2d_plots.py --help
```

UniSVG reports the official score (average over rendered SVGs) and a strict
score (render failures count as 0).

## Reproducing the main table

Each column of the main table is one checkpoint evaluated with the commands
above; the two table scripts then recompute every cell from the per-item
outputs (`scores.jsonl`, judge scores, 3D `metrics.json`) and check each run
against its own summary.

| Column | Checkpoint |
|---|---|
| VinciCoder-8B-SFT, VinciCoder-8B, Qwen3-VL-8B | public Hugging Face releases |
| SFT-orig / SFT-clean | `C-lora` SFT (above) on the original / decontaminated manifests |
| RL-orig | GRPO from SFT-orig, step 237 |
| TriCoder | GRPO from SFT-clean, step 237, two RL seeds (default seed and `--train-seed 2`) |

```bash
# 2D suite and plots: CONFIG maps benchmark -> {"runs": {name: eval_dir}, "judges": {name: judge_scores.jsonl}}.
# TriCoder is the per-item mean of the two RL seeds.
python scripts/tables_2d_plots.py CONFIG.json --mean TriCoder=seed1,seed2 --pair sft_clean TriCoder --out 2d.json
# 3DCodeBench: three sampling seeds per checkpoint (six for TriCoder), paired against SFT-clean.
python scripts/tables_3dcodebench.py EVAL_DIRS... \
  --seeds TriCoder=s1_0,s1_1,s1_2,s2_0,s2_1,s2_2 --seeds SFTclean=c_0,c_1,c_2 \
  --pair SFTclean TriCoder --out 3d_text.json
```

The official UniSVG score of TriCoder is the mean of the two seeds' official
scores; every other TriCoder cell is the per-item mean. RL checkpoints are
saved as FSDP shards: merge them to a Hugging Face model with the model merger
of the pinned EasyR1 checkout (`third_party/VinciCoder`) before evaluation. Released checkpoints (Hugging Face format, step 237): [Tuyuanpeng/TriCoder](https://huggingface.co/Tuyuanpeng/TriCoder) (RL seed 1 at the root, RL seed 2 in `seed2/`).

## Test-time fitting and selection for image-to-3D (`testtime3d/`)

The scripts find evaluation runs by their `--label` (directories `eval_3dcbimage_<label>_*`): `sft_orig`, `sft_clean`, `tricoder_seed1`, `tricoder_seed2`, and `tricoder_dev_s80` for the second RL dev run used by Rule L. K=8 samples go under `runs/k8_out/` and their scores under `runs/k8_score/`.

Workspace layout and paths: `testtime3d/paths.py`. Pipeline:

1. `scripts/tt3d_generate.py` – K samples per problem with the official
   sampling protocol (temperature 0.7, 16,384 tokens, resample while the answer
   does not parse); `devk_import.py` lays them out as evaluation runs.
2. `scripts/tt3d_fit_dev.py` – global fit: per-axis proportions solved from the
   four input silhouettes with the benchmark's analytic camera (`silhouette.py`,
   `fit_methods.py`), written into an executable program tail (`tail.py`),
   re-exported and scored (`simulate_a2.py`: export and Chamfer helpers).
3. `scripts/tt3d_partfit.py` – part-level silhouette fit (`partfit.py`);
   `scripts/tt3d_pick_best.py` keeps a fit only if its executed silhouette IoU
   beats the starting program (reference-free).
4. `scripts/tt3d_deformfit.py` – DeformFit (`deformfit.py`), kept as an ablation.
5. Selection among K samples: `scripts/tt3d_dino_select.py` (DINOv3/DINOv2
   render similarity to the inputs) and the IoU selector in `rule_s.py`.
6. Baselines and metrics: `scripts/tt3d_visual_hull.py` (visual hull of the four
   input silhouettes), `scripts/tt3d_uni3d.py` (official Uni3D 3D-3D cosine),
   `aniso_cd.py` / `aniso_final.py` (proportion-invariant Chamfer analysis).

### Fair dev->test protocol (pre-registered before any dev result for the fit levels)

* All selection uses the dev split (212 problems from held-out generators); the
  test set is evaluated **once** on the frozen pipeline (three sampling seeds),
  and numbers are reported as they come out. Earlier test-set exposure is not
  used as evidence.
* Primary metrics: RO@1 (right object: Chamfer <= 0.05 AND Uni3D >= 0.33, both
  thresholds set on reference pairs only; failures miss) and Uni3D (failures 0);
  secondary: Chamfer <= 0.01 / <= 0.05. Case-paired bootstrap 95% intervals
  (10,000 resamples).
* **Rule L** (`rule_l.py`, fit levels global -> +parts -> +shape, evaluated
  sequentially on dev, pooled over two RL checkpoints, paired by case x run):
  adopt a level over the previous one iff (a) the lower bound of the dRO@1 95%
  interval is > 0 and (b) the upper bound of the dUni3D 95% interval is >= 0.
  A level that fails is dropped together with all later levels built on it.
* **Rule S** (`rule_s.py`, K = 8 samples per dev problem from the same model,
  compute matched): compare {IoU-after-fit selector, DINO render-similarity
  selector, random renderable sample, oracle@8} on identical samples. The IoU
  selector replaces the DINO selector on test only if RO@8(IoU) - RO@8(DINO)
  has a 95% lower bound > 0; otherwise test uses the DINO selector and the IoU
  selector is reported as an ablation.
* The visual hull of the four input views (same camera knowledge) is reported
  as a baseline with no selection role.
* `test_eval.py` runs the frozen pipeline on test once (`embed`, `pairs`,
  `report`); `report` also writes `runs/test_report.json` (report numbers,
  per-case arrays, selected picks).

### Paper tables and figures (test-time 3D)

* `testtime3d/paper_tables/fill_results.py` – turns `runs/test_report.json` into
  the LaTeX result macros and the appendix test table (written to `$TRICODER_PAPER_DIR`).
* `testtime3d/paper_tables/pergen_dev.py` – per-generator dev table (program /
  fit vs. visual hull) from the dev simulation outputs.
* `testtime3d/figures/clay_render.py` – Blender (background) clay renderer for
  gallery tiles; `render_batch.py` runs it in parallel Blender processes
  (`$TRICODER_BLENDER`); `gal_common.py` shared gallery helpers (render cache
  `$TRICODER_FIG_RENDERS`); `style.py` shared figure style (output `$TRICODER_FIG_OUT`).
* `testtime3d/figures/gal_fit.py` (global/part fit gallery), `gal_select.py`
  (selection among K samples), `gal_vh.py` (visual hull vs. fit), `gal_copy.py`
  (programs as generated on held-out-generator dev problems), `gal_test.py` (frozen
  test gallery, reads `runs/test_report.json`), `supp_fitstats.py` (fit
  statistics), `supp_sim.py` (sensitivity of the sampler-mismatch toy simulation),
  `fig_collapse.py` (collapse figure: schematic, simulation, logged first-run statistics).

## Known gaps

The following parts depended on infrastructure that is not released; each is
either a documented placeholder or must be supplied by the user:

* **Sandbox runtime archives.** The TeX Live, Chromium/Playwright, RDKit/Indigo
  and FigCodeBench R/LaTeX/Python runtime archives referenced in
  `tricoder/sandbox/runtimes.py`, `tricoder/rewards/grpo_reward.py` and
  `tricoder/eval/figcodebench.py` were composed from a base VM image and are not
  included (their builders depended on that image). Only the Blender runtime
  builder is included. With other archives the SHA-256 pins must be updated.
* **Executor service.** The original sandbox service is replaced by the
  reference subprocess executor `tricoder/sandbox/local_executor.py`, which must
  run as root inside a disposable VM/container.
* **Native research trainer and native SFT export.** Code paths behind
  `--native-config` / `--native-*` in `grpo.py` and the native DCP-export
  validation in `sft_export_transport.py` raise `NotImplementedError`; start RL
  from an HF-format checkpoint (`kind` `published_vincicoder_sft` or
  `tricoder_3dcode_trained_export`).
* **Cluster job wrappers and gate-manifest builders.** Job submission, node
  staging and the helpers that assembled checkpoint/gate manifests for
  `grpo.py` and runtime configs for `train_sft.py` on the cluster are not
  included; the manifest formats are documented in the module docstrings.
* **Part-reference packing tool** for the text-to-3D part-geometry ablation
  (`--part-geometry`) is not included.
* The 3DCodeData split, row evidence and RL mix depend on intermediate
  artifacts (drop lists, keep lists, pool files) produced by the pipeline
  above; their pinned SHA-256 values refer to our runs. The seed string of the
  RL mix draw (`tricoder/data/rl_mix.py:SEED`) differs from the one used in our runs, so
  a re-run draws different repeated rows than ours.

## License

MIT (see `LICENSE`). Files adapted from third-party projects keep their original notices; see
`THIRD_PARTY_LICENSES.md`. Design2Code and UniSVG scoring code is not redistributed: their official
repositories are cloned at pinned revisions (see the install section).

## Citation

```bibtex
@misc{tu2026tricoder,
  title   = {TriCoder: One Visual Coder for 3D Modeling, 2D Graphics, and Scientific Plots},
  author  = {Tu, Yuanpeng and Wang, Zhe and Sun, Shanlin and Chen, Yunpeng},
  year    = {2026},
  url     = {https://www.researchgate.net/publication/419454146_TriCoder_One_Visual_Coder_for_3D_Modeling_2D_Graphics_and_Scientific_Plots}
}
```
