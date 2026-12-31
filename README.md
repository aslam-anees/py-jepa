# pyjepa

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/pyjepa?period=total&units=NONE&left_color=BLACK&right_color=BLUE&left_text=downloads)](https://pepy.tech/projects/pyjepa)

Train joint embedding models on images, video, time series and action-conditioned trajectories. Start with tensors and use the same PyTorch modules in a custom training loop.

```bash
python -m pip install -U pyjepa
pyjepa debug ijepa
pyjepa studio                   # local dashboard on Python 3.11+
```

[Robot and sensor guide](https://github.com/aslam-anees/py-jepa/blob/src/docs/robotics.md) · [Studio guide](https://github.com/aslam-anees/py-jepa/blob/src/docs/0.6.md) · [Compatibility notes](https://github.com/aslam-anees/py-jepa/blob/src/docs/0.5.md) · [Verify CUDA in Colab](https://colab.research.google.com/github/aslam-anees/py-jepa/blob/src/examples/colab_cuda.ipynb)

![Studio Planner showing sampled futures for a robot arm and the cost across three rounds](https://raw.githubusercontent.com/aslam-anees/py-jepa/src/docs/images/studio-planner.jpg)

**Try the planner** · Open Studio, choose **Planner → Robot arm** and press Play. Watch the model compare candidate moves, then switch to **Act** to see the result. The built-in worlds run on CPU.

## Studio workspaces · 0.7.0

Run `python -m pip install "pyjepa[robo,matlab,vla]"` and start `pyjepa studio`. Each extra is optional.

| Workspace | What you can do |
| --- | --- |
| **JEPA** | Train, compare and inspect representations and world models. |
| **VLA** | Train a small vision-language-action policy in simulation or query an external vla-eval server. |
| **Robotics** | Simulate a MuJoCo arm and gripper, record ROS clips, plan paths and compare feedback controllers. |

**Try a physics experiment** · Open **Robotics → Simulator → MuJoCo pen**. Change grip force and replay the same poses with two pen thicknesses. View [the experiment and results](https://github.com/aslam-anees/py-jepa/blob/src/docs/pen.md) or inspect a Unitree Dex5s evaluation JSON. In **VLA → Policy lab**, blend two learned instructions and compare trajectories. **Studio → Inputs** supports optional camera snapshots and microphone recordings.

[Try the three workspaces](https://github.com/aslam-anees/py-jepa/blob/src/docs/workspaces.md) · [Train on simulated and recorded clips](https://github.com/aslam-anees/py-jepa/blob/src/docs/robo.md)

### Why did the gripper drop the block?

Install `pyjepa[robo]`. In Studio, press **⌘K** or **Ctrl+K**, search **Lift**, then try **0.2 N** and **one retry**. Compare measured pad forces with lift and slip. Export the trace as NumPy or MATLAB data.

```python
from pyjepa import robo

trial = robo.grasp(0.2, retries=1, diagnostics=True)
print(trial["lifted"], trial["pad_force"][-1])  # left and right normal forces in N
```

[Watch the narrated simulation demo](https://github.com/aslam-anees/py-jepa/releases/download/v0.7.0/pyjepa-0.7.0.mp4)

## Train from a tensor

This small CPU example exercises training, inference and export. Replace the random input with normalized images for real training.

```python
import torch
from pyjepa import Experiment

images = torch.randn(8, 3, 32, 32)
run = Experiment("ijepa", encoder="vit_micro", img_size=32, patch_size=8)
state = run.fit(images, batch_size=4, device="cpu", output_dir="runs/images")
print(state.extra["history"])
features = run.predict(images, normalize=True)
print(run.debug(images))
run.save("images.pt")
restored = Experiment.load("images.pt")
torch.testing.assert_close(features, restored.predict(images, normalize=True))
```

| Model | Input to training | Use |
| --- | --- | --- |
| `ijepa` | N × C × H × W | Masked image features |
| `vjepa` | N × C × T × H × W | Masked video features |
| `lejepa` | N × views × C × H × W | Multi-view alignment with SIGReg |
| `temporal` | N × time × channels | Future latent prediction |
| `lewm` | Loader of pixel sequences and actions | Planning with `build_lewm` and `train_lewm` |

### Multi-view images

Use two or more transformations that preserve the meaning of each example. The second dimension groups views of the same image. Use single images for inference.

```python
views = torch.stack([images, images.flip(-1)], dim=1)
run = Experiment("lejepa", encoder="vit_micro", img_size=32, patch_size=8,
                 encoder_kwargs={"depth": 3}, projection_dim=64)
run.fit(views, output_dir="runs/views")
features = run.predict(images)
```

This compact [LeJEPA](https://arxiv.org/abs/2511.08544) variant aligns projections to their view centroid and regularizes each view across the batch. For other backbones use `LeJEPA(encoder, projector=...)` with a PyTorch module returning vectors or token sequences.

### Multivariate time series

```python
series = torch.randn(32, 48, 3)
run = Experiment("temporal", channels=3, horizon=4, hidden_dim=64)
run.fit(series, batch_size=8, device="cpu", output_dir="runs/temporal")
features = run.predict(series[:, :-4])
with torch.no_grad():
    future = run.model.forecast(series[:, :-4])  # (32, 4, 64)
```

TemporalJEPA is a compact recurrent design inspired by [forward prediction in time-series JEPA](https://arxiv.org/abs/2606.07031). A causal GRU encodes the prefix. Each training target comes from one held-out observation. Forecasts are embeddings. Fit a supervised readout to obtain values in the original units. Split by time before making windows to avoid leakage. Both SIGReg models need at least two samples per training batch.

### Train from a folder

Install `pyjepa[vision]` and point the model at your images. The original trainers and Experiment remain available.

```python
import pyjepa as pj
run = pj.JEPA("ijepa", encoder="vit_small")
run.fit("images/train", epochs=10, callbacks=[pj.CollapseMonitor()], output_dir="runs/photos")
print(run.evaluate("images/val"))
features = run.encode("images/val")
```

Run `pyjepa doctor ijepa` for a short training check. Use `pj.Trainer(run, epochs=10).fit(train_loader, val_loader)` with existing loaders or call `run.training_step(batch).loss.backward()` in a PyTorch loop.

### Customize and debug

- Use `run.model` directly, set `encoder_kwargs` and `predictor_kwargs`, or pass a mask collator to `fit(collate_fn=...)`. Save serializable options and register custom factories before loading.
- Pass `validation_data`, `on_step(trainer, metrics)` or `on_epoch_end(trainer)` to `fit`. Set `debug=True` for autograd anomaly detection. Set `progress=False` to hide the live bar.
- Use a separate output directory per experiment. `resume=True` continues from the last completed epoch up to the requested total. New checkpoints include optimizer and schedule state. Older snapshots lack some state. Use `save_every_epochs=0` to disable automatic checkpoints.
- `pyjepa debug --checkpoint images.pt --json` checks synthetic inference. Use `run.debug(real_batch)` to check actual feature diversity. Effective rank depends on batch size and is a diagnostic, not an accuracy score.
- Hub presets initialize **random weights**. Use your own trained exports for downstream tasks.

[More examples and troubleshooting](https://github.com/aslam-anees/py-jepa/blob/src/docs/experiment.md) · [Training configs](https://github.com/aslam-anees/py-jepa/tree/src/configs)

---

## See a run in Studio

Run `pyjepa studio runs/` alongside training. Select a run to inspect loss, prediction error and representation spread. The charts below come from an 18-epoch LeWM run on the two-room task.

![Studio Training showing loss, prediction error and SIGReg over 1,134 training steps](https://raw.githubusercontent.com/aslam-anees/py-jepa/src/docs/images/studio-training.jpg)

In **Simulator**, change how often the model sees a new frame. Push the robot halfway through the trajectory to see how predictions recover. Open **Sensor** to drop readings, add noise and compare the estimate with the true path.

![Studio Simulator overlaying actual and predicted paths in two rooms alongside prediction error over time](https://raw.githubusercontent.com/aslam-anees/py-jepa/src/docs/images/studio-simulator.jpg)

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture Overview](#architecture-overview)
- [Supported Hardware](#supported-hardware)
- [Training Guide](#training-guide)
- [Finetuning](#finetuning)
- [Planning](#planning)
- [Inference](#inference)
- [Custom Models](#custom-models)
- [Configuration](#configuration)
- [CLI Reference](#cli-reference)
- [Performance Notes](#performance-notes)
- [Citation](#citation)

---

## Overview

`pyjepa` supports these three vision architectures alongside LeJEPA and TemporalJEPA.

| Model | Paper | Key idea |
|-------|-------|----------|
| **I-JEPA** | Assran et al., CVPR 2023 | Predict representations of masked image regions in latent space (not pixel space). An EMA target encoder prevents collapse. |
| **V-JEPA** | Bardes et al., arXiv 2024 | Extends I-JEPA to video with 3-D spatiotemporal masking (tube + multi-block). |
| **LeWM** | Maes, Le Lidec et al., arXiv 2026 | End-to-end JEPA world model trained from raw pixels with just two losses: prediction MSE and SIGReg. No EMA encoder. |

All three share the same `VisionTransformer` encoder backbone, the same optimizer and scheduler utilities, and a common checkpoint format. You can pre-train with I-JEPA, finetune a classifier head, and then adapt the encoder into a LeWM world model — with no code changes beyond swapping the training wrapper.

---

## Installation

Install on Python 3.9 or newer with a compatible PyTorch wheel. Python 3.11–3.13 are recommended. Set the data paths in the example configs before using the training CLI.

### From PyPI

```bash
pip install pyjepa
```

Install with optional extras for your use case:

```bash
pip install "pyjepa[sim]"       # Gymnasium collection
pip install "pyjepa[nvidia]"    # Newton and Warp on Python 3.11+
pip install "pyjepa[serve]"     # HTTP inference
pip install "pyjepa[matlab]"    # MAT-file exchange
pip install "pyjepa[export]"    # ONNX and SafeTensors
pip install "pyjepa[vision]"    # torchvision + Pillow for image datasets
pip install "pyjepa[video]"     # av + decord for video loading
pip install "pyjepa[data]"      # h5py + datasets for trajectory data
pip install "pyjepa[train]"     # wandb + tensorboard experiment tracking
pip install "pyjepa[planning]"  # scipy for advanced planning utilities
pip install "pyjepa[robo]"      # MuJoCo, ROS bags and rosbridge
pip install "pyjepa[vla]"       # vla-eval client and server
pip install "pyjepa[all]"       # above extras, excludes separate OpenVLA and FineART environments
```

Studio is included on Python 3.11+. Newton, Warp, Gymnasium and MATLAB support are optional. Live MATLAB functions require a separate matching MATLAB Engine installation, even with `[all]`.

### From Source

```bash
git clone https://github.com/aslam-anees/py-jepa.git
cd py-jepa
pip install -e ".[dev]"       # editable install + dev tools (pytest, ruff, black)
```

### Apple Silicon (macOS, M1/M2/M3/M4)

No extra configuration needed. `pyjepa` auto-detects the MPS (Metal Performance Shaders) backend and uses it transparently. Install PyTorch 2.1+ from [pytorch.org](https://pytorch.org) with the standard macOS wheel — the MPS backend is included.

```bash
pip install torch torchvision  # MPS included in standard macOS PyTorch wheel
pip install "pyjepa[vision]"
```

### Windows (CUDA)

Install the CUDA-enabled PyTorch wheel for your toolkit version first:

```bash
# Example for CUDA 12.1 — see pytorch.org for the correct command for your setup
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "pyjepa[all]"
```

---

## Quick Start

### I-JEPA Image Pre-training

```python
import torch
from torch.utils.data import DataLoader
import pyjepa

# Build model (encoder + EMA target + predictor)
model = pyjepa.create_jepa("ijepa", encoder="vit_small", img_size=224)

# Mask collator: 1 context mask + 4 prediction targets per image
collator = pyjepa.MultiBlockMaskCollator([{"num_blocks": 4}], crop_size=224, patch_size=16)

loader = DataLoader(your_dataset, batch_size=256, collate_fn=collator)

# One-call training
pyjepa.train_ijepa(model, loader, epochs=300, lr=1e-3, output_dir="./output/ijepa")
```

### V-JEPA Video Pre-training

```python
import pyjepa

model = pyjepa.create_jepa(
    "vjepa", encoder="vit_small", img_size=224,
    num_frames=16, tubelet_size=2
)
collator = pyjepa.MultiBlock3DMaskCollator(
    [{"num_blocks": 4}],
    crop_size=224, patch_size=16, num_frames=16, tubelet_size=2
)
loader = DataLoader(your_video_dataset, batch_size=32, collate_fn=collator)
pyjepa.train_vjepa(model, loader, epochs=200, lr=6e-4, output_dir="./output/vjepa")
```

### LeWM World Model Training

```python
from pyjepa import vit_small, build_lewm, train_lewm
from pyjepa.data import TrajectoryDataset

# Build world model
encoder = vit_small(img_size=84, patch_size=12)
model = build_lewm(encoder, action_dim=4, emb_dim=384, history_size=3)

# Trajectory dataset: episodes of (observations, actions)
dataset = TrajectoryDataset(episodes, keys=["pixels", "action"],
                            window=8)  # history_size + num_preds
loader = DataLoader(dataset, batch_size=128)
train_lewm(model, loader, epochs=100, lr=3e-4, sigreg_weight=0.1, num_preds=5,
           output_dir="./output/lewm")
```

### LeWM Planning with CEM

```python
import torch
from pyjepa import build_lewm, vit_micro, CEMPlanner, PlanConfig

model = build_lewm(vit_micro(img_size=84, patch_size=12), action_dim=4,
                   emb_dim=96, pred_depth=1, history_size=3)
model.eval()

# Current observation window and goal image
info = {
    "pixels": torch.randn(1, 3, 3, 84, 84),   # (B, T_ctx, C, H, W)
    "past_actions": torch.randn(1, 2, 4),  # transitions between observed frames
    "goal":   torch.randn(1, 1, 3, 84, 84),   # (B, 1, C, H, W)
}

planner = CEMPlanner(PlanConfig(
    horizon=10, action_dim=4,
    num_samples=32, num_elites=8, num_iters=2,
))
best_action_seq = planner(model, info)   # (H, A)
action_to_execute = best_action_seq[0]  # first action
```

---

## Architecture Overview

### I-JEPA

I-JEPA (Image JEPA) trains a `VisionTransformer` encoder end-to-end with a masked prediction objective in latent space. Given an image, a context block is encoded by the online encoder; 4 target blocks are encoded by an EMA (exponential moving average) copy of the encoder. A lightweight cross-attention predictor maps context embeddings to predicted target embeddings.

The training objective is:

```
L_JEPA = (1/M) * sum_m ||predictor(enc(x_ctx), mask_m) - sg(enc_ema(x, mask_m))||^2
```

where `sg(·)` is stop-gradient on the EMA branch. The variance regularizer `VR(z) = mean(relu(1 - sqrt(var(z) + eps)))` can optionally penalize representation collapse.

### V-JEPA

V-JEPA extends I-JEPA to video by replacing 2-D spatial masking with 3-D spatiotemporal masking. Masks are sampled as volumetric blocks (tubes) across the temporal dimension; the predictor must recover embeddings of masked space-time regions conditioned on the visible context. The architecture is otherwise identical — the `VisionTransformer` switches to 3-D tubelet patch embeddings when `num_frames > 1`.

### LeWM (LeWorldModel)

LeWM trains a world model entirely end-to-end from pixels with two losses:

```
L = ||AR_predictor(enc(x_t), a_t) - enc(x_{t+1})||^2  +  lambda * SIGReg(enc(x))
```

**SIGReg** (Sketched Isotropic Gaussian Regularizer) prevents representation collapse by matching the empirical characteristic function of latent embeddings to that of a standard Gaussian, using random 1-D projections:

```
SIGReg(Z) = (1/K) * sum_k | (1/N) * sum_n exp(i * w_k^T z_n) - exp(-||w_k||^2/2) |^2
```

The autoregressive predictor (`ARPredictor`) is a causal Transformer conditioned on action embeddings via AdaLN-zero blocks, making next-state predictions that are used directly for model-predictive planning.

---

## Supported Hardware

| Backend | Device string | AMP dtype | `torch.compile` | Notes |
|---------|--------------|-----------|-----------------|-------|
| NVIDIA CUDA | `cuda` / `cuda:N` | `float16` or `bfloat16` (SM80+) | Supported | Flash-Attention 2 via SDPA |
| Apple Silicon MPS | `mps` | `float32` (MPS autocast experimental) | Not recommended | Math SDPA kernel; no cuda.sdp_kernel context |
| CPU | `cpu` | `float32` | Supported (slow) | Fallback for testing |
| AMD ROCm | `cuda` (HIP) | `float16` | Supported | Detected via `torch.version.hip` |
| Intel XPU | `xpu` | — | — | Basic support via `torch.xpu` |

`pyjepa` auto-selects the device via `PYJEPA_DEVICE` environment variable or `get_device()`:

```python
import pyjepa
device = pyjepa.get_device()              # auto: CUDA → MPS → CPU
device = pyjepa.get_device("mps")        # explicit
device = pyjepa.get_device("cuda:1")     # specific GPU

info = pyjepa.DeviceInfo.from_current()  # structured hardware snapshot
print(info)  # shows memory, bf16, sdpa, compile support
```

---

## Training Guide

### IJEPATrainer

```python
from pyjepa.training import IJEPATrainer, IJEPAConfig, TrainConfig

train_cfg = TrainConfig(
    output_dir="./output/ijepa",
    device="auto",          # or "cuda", "mps", "cpu"
    epochs=300,
    amp_dtype="float16",    # "float16", "bfloat16", "float32"
    grad_clip=10.0,
    compile_model=False,    # True only on CUDA; MPS not supported
    save_every_epochs=10,
    keep_last_ckpts=3,
)

ijepa_cfg = IJEPAConfig(
    lr=1e-3,
    start_lr=2e-4,
    final_lr=1e-6,
    weight_decay=0.04,
    warmup_epochs=40,
    momentum_start=0.996,   # EMA momentum schedule
    momentum_end=1.0,
    loss_exp=1.0,
    reg_coeff=0.0,          # variance regularizer weight
)

trainer = IJEPATrainer(
    model, train_cfg, ijepa_cfg,
    iterations_per_epoch=len(loader),
)

@trainer.on_step
def log_step(trainer, metrics):
    print(trainer.state.step, float(metrics["loss"]))

@trainer.on_epoch_end
def log_epoch(trainer):
    print(trainer.metrics.summary())

trainer.fit(loader)
```

### LeWMTrainer

```python
from pyjepa.training import LeWMTrainer, LeWMConfig, TrainConfig

lewm_cfg = LeWMConfig(
    lr=3e-4,
    history_size=3,
    num_preds=5,
    sigreg_weight=0.1,
    sigreg_knots=17,
    sigreg_num_proj=1024,
)
trainer = LeWMTrainer(model, TrainConfig(output_dir="./output/lewm"), lewm_cfg)
trainer.fit(loader)
```

Each training batch must contain a `window = history_size + num_preds` observation window. Configure your `TrajectoryDataset` accordingly:

```python
dataset = TrajectoryDataset(episodes, keys=["pixels", "action"],
                            window=history_size + num_preds)
```

### One-Call Training

For simple use cases that do not need custom callbacks:

```python
pyjepa.train_ijepa(model, loader, epochs=300, lr=1e-3, output_dir="./out")
pyjepa.train_vjepa(model, loader, epochs=200, lr=6e-4, output_dir="./out")
pyjepa.train_lewm(model, loader, epochs=100, lr=3e-4, sigreg_weight=0.1, num_preds=5,
                  history_size=3, output_dir="./out")
```

### Config-Driven Training (YAML)

```bash
pyjepa train ijepa --config configs/ijepa_base.yaml
pyjepa train vjepa --config configs/vjepa_base.yaml
pyjepa train lewm  --config configs/lewm_base.yaml
pyjepa train lejepa -c configs/lejepa.yaml
pyjepa train temporal -c configs/temporal.yaml
pyjepa debug temporal --json
pyjepa summary vit_micro
pyjepa export -m ijepa-vit-tiny -f pt2 -o encoder.pt2
```

Load and extend configs programmatically:

```python
from pyjepa import load_config, save_config

cfg = load_config("configs/ijepa_base.yaml", overrides={"training.lr": 5e-4})
print(cfg.training.lr)     # 0.0005
print(cfg["training.lr"])  # also works
```

### Distributed Training

`pyjepa` uses `torch.distributed` for multi-GPU training. Launch with `torchrun`:

```bash
torchrun --nproc_per_node=8 train.py --config configs/ijepa_base.yaml
```

Initialize in your script:

```python
from pyjepa.utils.distributed import init_distributed, AllReduce
init_distributed()  # reads RANK/WORLD_SIZE/MASTER_ADDR from environment
```

---

## Finetuning

### Linear Probe

```python
from pyjepa.training.finetune import LinearProbeTrainer, FinetuneConfig

ft_cfg = FinetuneConfig(
    num_classes=1000,
    head="linear",            # "linear" or "attentive"
    freeze_encoder=True,
    lr=1e-3,
    label_smoothing=0.1,
)
trainer = LinearProbeTrainer(ijepa_model.encoder, train_cfg, ft_cfg)
trainer.fit(train_loader, val_loader)
```

### Attentive Pooler

The attentive pooler uses learned query tokens + cross-attention over patch tokens — stronger than a single CLS token:

```python
ft_cfg = FinetuneConfig(num_classes=1000, head="attentive", freeze_encoder=True)
```

### One-Call Finetuning

```python
pyjepa.finetune_classifier(
    encoder=model.encoder,
    train_loader=train_loader,
    val_loader=val_loader,
    num_classes=1000,
    head="attentive",
    freeze_encoder=True,
    epochs=100,
    lr=1e-3,
    output_dir="./output/finetune",
)
```

The `AttentivePooler` and `AttentiveClassifier` are also available as standalone modules:

```python
from pyjepa import AttentivePooler, AttentiveClassifier

pooler = AttentivePooler(embed_dim=384, num_heads=6, num_query_tokens=1)
cls = AttentiveClassifier(embed_dim=384, num_heads=6, num_classes=1000)
```

---

## Planning

All planners share a unified `PlanConfig` and implement `__call__(model, info, action_init) -> Tensor(H, A)`.

```python
from pyjepa import PlanConfig, CEMPlanner, MPPIPlanner, RandomShootingPlanner

cfg = PlanConfig(
    horizon=10,          # planning horizon (number of steps)
    action_dim=4,        # action space dimension
    num_samples=512,     # candidate trajectories per iteration
    num_elites=64,       # elite fraction (CEM only)
    num_iters=5,         # optimization iterations
    action_min=-1.0,     # action bounds
    action_max=1.0,
    temperature=0.1,     # softmax temperature (MPPI only)
)

cem  = CEMPlanner(cfg)
mppi = MPPIPlanner(cfg)
rs   = RandomShootingPlanner(cfg)
```

**Cross-Entropy Method (CEM):** Iteratively refits a diagonal Gaussian to the top-K lowest-cost candidates. Deterministic convergence, good for short horizons.

**MPPI:** Soft-min reweighting — every candidate contributes to the mean update proportional to `exp(-cost / temperature)`. No hard cutoff; smoother gradient.

**Random Shooting:** Single-shot sampling. Cheap; useful as a warm-start for CEM or as a baseline.

### WorldModelPolicy

`WorldModelPolicy` wraps any world model + planner into a stateful policy that can be stepped at each environment interaction:

```python
from pyjepa.planning import WorldModelPolicy, PlanConfig, CEMPlanner

# Reuse model and info from the LeWM planning example above.
cfg = PlanConfig(horizon=10, action_dim=4, num_samples=32, num_elites=8)
policy = WorldModelPolicy(model, CEMPlanner(cfg), cfg)
action = policy.act(info)
assert action.shape == (1, 4)
policy.reset()  # at the next episode boundary
```

---

## Inference

### Embedding Images and Video

```python
from pyjepa import Encoder, embed_image, embed_video

# Stateful wrapper with optional pooling and L2 normalization
enc = Encoder(ijepa_model.encoder, device="mps", pooling="mean", normalize=True)
feats = enc.embed_image(images)    # (B, D)
feats = enc.embed_video(video)     # (B, D)

# Functional helpers (no state)
feats = embed_image(ijepa_model.encoder, images)
feats = embed_video(vjepa_model.encoder, video_clips)
```

### Latent Rollout

```python
from pyjepa import rollout_latent
from pyjepa.inference import Rollout

# Functional: roll out a full action sequence at once
initial = {"pixels": obs_tensor}  # (B, T, C, H, W)
predicted_embs = rollout_latent(lewm_model, initial, actions, history_size=3)
# returns (B, T_total, D)

# Stateful: step one action at a time
roll = Rollout(lewm_model, history_size=3)
roll.reset(initial_obs_tensor)
emb_1 = roll.step(action_1)
emb_2 = roll.step(action_2)
```

### Surprise Scoring

The surprise score measures how well the world model predicts the next observation — a proxy for physical plausibility or anomaly detection:

```python
from pyjepa import surprise_score

# Per-step prediction error along a trajectory
scores = surprise_score(lewm_model, info, history_size=3, reduction="per_step")
# (B, T)

# Mean error over whole trajectory
mean_err = surprise_score(lewm_model, info, reduction="mean")
# (B,)
```

---

## Custom Models

### Registering a Custom Encoder

```python
from pyjepa import register_encoder, create_encoder
from pyjepa.models.vit import VisionTransformer

@register_encoder("my_vit_128")
def my_vit(**kwargs):
    return VisionTransformer(
        img_size=128, patch_size=8,
        embed_dim=512, depth=10, num_heads=8,
        **kwargs
    )

# Now usable everywhere by name
enc = create_encoder("my_vit_128")
model = pyjepa.create_jepa("ijepa", encoder="my_vit_128", img_size=128, patch_size=8)
```

### Registering a Custom Predictor

```python
from pyjepa import register_predictor
import torch.nn as nn

@register_predictor("my_mlp_predictor")
class MLPPredictor(nn.Module):
    def __init__(self, embed_dim, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4),
                                 nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))

    def forward(self, x, masks_x=None, masks=None):
        return [self.net(xi) for xi in x]
```

### Listing Available Models

```python
import pyjepa
print(pyjepa.available_encoders())   # ['vit_base', 'vit_giant', 'vit_huge', ...]
print(pyjepa.available_predictors()) # ['ar_predictor', 'vit_predictor']
print(pyjepa.available_jepas())      # user-registered JEPAs
```

---

## Configuration

Example I-JEPA config (`configs/ijepa_base.yaml`):

```yaml
model:
  type: ijepa
  encoder: vit_base
  predictor: vit_predictor
  img_size: 224
  patch_size: 16
  pred_depth: 6
  pred_embed_dim: 384

mask:
  type: multiblock
  num_enc_masks: 1
  num_pred_masks: 4
  enc_mask_scale: [0.85, 1.0]
  pred_mask_scale: [0.15, 0.2]
  aspect_ratio: [0.75, 1.5]

training:
  output_dir: ./output/ijepa_base
  device: auto
  epochs: 300
  batch_size: 512
  lr: 0.001
  weight_decay: 0.04
  warmup_epochs: 40
  momentum_start: 0.996
  momentum_end: 1.0
  amp_dtype: float16
  grad_clip: 10.0
  save_every_epochs: 10
```

Example LeWM config (`configs/lewm_base.yaml`):

```yaml
model:
  type: lewm
  encoder: vit_small
  img_size: 84
  patch_size: 12
  action_dim: 4
  history_size: 3
  emb_dim: 384
  action_emb_dim: 64
  pred_depth: 6
  pred_heads: 6
  pred_mlp_dim: 1024

training:
  output_dir: ./output/lewm_base
  device: auto
  epochs: 100
  batch_size: 128
  lr: 0.0003
  history_size: 3
  num_preds: 5
  sigreg_weight: 0.1
  amp_dtype: float16
  grad_clip: 1.0
```

---

## CLI Reference

```bash
# Show device and version info
pyjepa info

# List all registered encoders, predictors, and jepas
pyjepa list

# Train with a YAML config
pyjepa train ijepa --config configs/ijepa_base.yaml
pyjepa train vjepa --config configs/vjepa_base.yaml
pyjepa train lewm  --config configs/lewm_base.yaml
pyjepa train lejepa -c configs/lejepa.yaml
pyjepa train temporal -c configs/temporal.yaml
pyjepa debug temporal --json
pyjepa summary vit_micro
pyjepa export -m ijepa-vit-tiny -f pt2 -o encoder.pt2
```

---

## Performance Notes

### Automatic Mixed Precision

`pyjepa` selects AMP dtype automatically based on hardware:

- **CUDA SM80+ (A100, H100):** `bfloat16` (more stable range, no loss scaling needed)
- **CUDA SM70- (V100, T4):** `float16` with gradient scaler
- **MPS (Apple Silicon):** `float32` (MPS autocast is experimental; disabled by default)
- **CPU:** `float32`

Override with:

```python
trainer = IJEPATrainer(model, TrainConfig(amp_dtype="bfloat16"), ijepa_cfg)
```

### torch.compile

`torch.compile` is enabled on CUDA only. On Apple Silicon MPS, it is disabled by default due to graph-break issues with attention masking. Check at runtime:

```python
from pyjepa.device import supports_compile
print(supports_compile())  # True on CUDA, False on MPS-only machines
```

### DataLoader on Apple Silicon

```python
from pyjepa.device import pin_memory_supported, get_device
device = get_device()

loader = DataLoader(
    dataset, batch_size=256,
    num_workers=4,
    pin_memory=pin_memory_supported(device),  # True only on CUDA
)
```

### Gradient Scaler

`get_grad_scaler()` returns a real `GradScaler` on CUDA with fp16, and a no-op scaler on MPS/CPU/bfloat16, so training loop code is device-agnostic:

```python
from pyjepa.device import get_grad_scaler
scaler = get_grad_scaler(device, enabled=(amp_dtype == "float16"))

with pyjepa.autocast(device, dtype=torch.float16):
    loss = model(batch)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## Citation

If you use `pyjepa` in your research, please cite the relevant works:

### I-JEPA

```bibtex
@inproceedings{assran2023ijepa,
  title     = {Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture},
  author    = {Mahmoud Assran and Quentin Duval and Ishan Misra and Piotr Bojanowski
               and Pascal Vincent and Michael Rabbat and Yann LeCun and Nicolas Ballas},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023},
}
```

### V-JEPA

```bibtex
@article{bardes2024vjepa,
  title   = {V-JEPA: Latent Video Prediction for Visual Representation Learning},
  author  = {Adrien Bardes and Quentin Garrido and Jean Ponce and Xinlei Chen
             and Michael Rabbat and Yann LeCun and Mido Assran and Nicolas Ballas},
  journal = {arXiv preprint arXiv:2404.08471},
  year    = {2024},
}
```

### LeWM (LeWorldModel)

```bibtex
@article{maes2026lewm,
  title   = {LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Quentin Maes and Etienne Le Lidec and others},
  journal = {arXiv preprint arXiv:2603.19312},
  year    = {2026},
  url     = {https://le-wm.github.io/},
}
```

---

## License

Use PyJEPA to train and deploy AI models, build robotics applications, run research experiments and ship commercial software. You can also adapt PyJEPA to your workflow and share your changes under the [PolyForm Perimeter License 1.0.1](https://polyformproject.org/licenses/perimeter/1.0.1).

[License](https://github.com/aslam-anees/py-jepa/blob/v0.7.0/LICENSE) · [Third-party notices](https://github.com/aslam-anees/py-jepa/blob/v0.7.0/NOTICE)
