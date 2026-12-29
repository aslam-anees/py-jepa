"""Command-line interface for pyjepa.

Usage::

    pyjepa info                         Show hardware, device, and build info
    pyjepa list                         List all registered encoders, predictors, models
    pyjepa summary <encoder>            Print model architecture and parameter count
    pyjepa train ijepa -c config.yaml   Train I-JEPA from a YAML config
    pyjepa train vjepa -c config.yaml   Train V-JEPA
    pyjepa train lewm  -c config.yaml   Train LeWM world model
    pyjepa benchmark [--device auto]    Run a quick forward-pass throughput benchmark
    pyjepa version                      Print version string

Environment variables::

    PYJEPA_DEVICE     Override device selection (e.g. "cuda:1", "mps", "cpu")
    PYJEPA_LOG        Set log level (DEBUG, INFO, WARNING, ERROR)
    PYJEPA_SEED       Global random seed (default: 0)
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
import time
from pathlib import Path

from ._version import __version__

# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _cmd_version(args: argparse.Namespace) -> int:
    print(f"pyjepa {__version__}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Print detailed hardware report with recommendations."""
    from .device import device_info, get_device
    from .utils.formatting import format_device_info

    info = device_info(get_device(args.device or "auto"))
    print(format_device_info(info))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """List all registered model components."""
    from .models import available_encoders, available_jepas, available_predictors
    from .utils.formatting import _hrule

    w = 76
    print(_hrule(w, "-"))
    print(" pyjepa -- Registered Components")
    print(_hrule(w, "-"))

    encoders = available_encoders()
    predictors = available_predictors()
    builtins = ["ijepa", "vjepa", "lewm", "lejepa", "temporal"]
    extras = sorted(set(available_jepas()) - set(builtins))

    print(f"\n  Encoders ({len(encoders)}):")
    from .models.vit import VIT_EMBED_DIMS

    for name in encoders:
        dim = VIT_EMBED_DIMS.get(name, "?")
        print(f"    {name:<16} embed_dim={dim}")

    print(f"\n  Predictors ({len(predictors)}):")
    for name in predictors:
        print(f"    {name}")

    print(f"\n  Models ({len(builtins) + len(extras)}):")
    descs = {
        "lejepa": "Multi-view image alignment with SIGReg",
        "temporal": "Causal time-series prediction in latent space",
        "ijepa": "Image JEPA -- masked prediction in latent space with EMA target encoder",
        "vjepa": "Video JEPA -- spatiotemporal masking for video representation learning",
        "lewm": "LeWorldModel -- end-to-end world model from pixels (MSE + SIGReg)",
    }
    for name in builtins:
        print(f"    {name:<16} {descs.get(name, '')}")
    for name in extras:
        print(f"    {name:<16} (user-registered)")

    print(f"\n  Losses:")
    print(f"    {'JEPALoss':<16} L2/L4 prediction loss with optional variance regularizer")
    print(f"    {'SIGReg':<16} Sketched Isotropic Gaussian Regularizer (collapse prevention)")
    print(f"    {'VICRegLoss':<16} Variance-Invariance-Covariance regularizer")

    print(f"\n  Planners:")
    print(f"    {'CEMPlanner':<16} Cross-Entropy Method -- iterative Gaussian refit to elites")
    print(f"    {'MPPIPlanner':<16} Model Predictive Path Integral -- soft-min reweighting")
    print(f"    {'RandomShooting':<16} Single-shot random sampling baseline")

    print(_hrule(w, "-"))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    """Print a model summary with parameter counts."""
    from .models import create_encoder
    from .utils.formatting import model_summary

    kwargs = dict(img_size=args.img_size, patch_size=args.patch_size)
    if args.num_frames > 1:
        kwargs["num_frames"] = args.num_frames
        kwargs["tubelet_size"] = args.tubelet_size

    try:
        model = create_encoder(args.encoder, **kwargs)
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(model_summary(model, depth=args.depth))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run a quick throughput benchmark on the selected device."""
    import torch

    from .device import device_info, get_device
    from .models import create_encoder
    from .utils.formatting import _banner, _hrule, _kv_table

    device = get_device(args.device or "auto")
    info = device_info(device)
    encoder_name = args.encoder or "vit_small"
    img_size = args.img_size
    batch_size = args.batch_size
    warmup = 5
    iters = 20

    print(_banner("pyjepa -- Throughput Benchmark", width=76))
    print(
        _kv_table(
            [
                ("Encoder:", encoder_name),
                ("Image size:", f"{img_size}x{img_size}"),
                ("Batch size:", str(batch_size)),
                ("Device:", str(device)),
                ("Backend:", info.backend),
            ]
        )
    )
    print()

    model = create_encoder(encoder_name, img_size=img_size, patch_size=16).to(device).eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    # Warmup
    print("  Warming up...", end="", flush=True)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
    print(" done.")

    # Benchmark
    print(f"  Running {iters} forward passes...", end="", flush=True)
    times = []
    with torch.no_grad():
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            times.append(time.perf_counter() - t0)
    print(" done.\n")

    avg_ms = 1000 * sum(times) / len(times)
    min_ms = 1000 * min(times)
    max_ms = 1000 * max(times)
    imgs_per_sec = batch_size / (sum(times) / len(times))
    total_params = sum(p.numel() for p in model.parameters())

    print(
        _kv_table(
            [
                ("Parameters:", f"{total_params:,}"),
                ("Avg latency:", f"{avg_ms:.1f} ms/batch"),
                ("Min latency:", f"{min_ms:.1f} ms/batch"),
                ("Max latency:", f"{max_ms:.1f} ms/batch"),
                ("Throughput:", f"{imgs_per_sec:.1f} images/sec"),
            ]
        )
    )
    print(_hrule(76, "-"))
    return 0


def _cmd_debug(args):
    import json

    import torch

    from .device import get_device
    from .experiment import Experiment

    if args.checkpoint:
        run = Experiment.load(args.checkpoint)
    else:
        run = Experiment(args.kind, img_size=32, patch_size=8, num_frames=4 if args.kind == "vjepa" else 1)
    run.model.to(get_device(args.device))
    shape = [8 if size is None else size for size in run.shape]
    report = run.debug(torch.randn(4, *shape))
    report["device"] = str(next(run.model.parameters()).device)
    if args.json:
        print(json.dumps(report))
    else:
        print(f"PyJEPA  /  {run.kind}  /  synthetic inference")
        for key, value in report.items():
            print(
                f"  {key.replace('_', ' '):<18} {value:.5g}"
                if isinstance(value, float)
                else f"  {key.replace('_', ' '):<18} {value}"
            )
    return int(not report["finite"] or report.get("collapsed", False))


def _cmd_train(args: argparse.Namespace) -> int:
    from .device import seed_all
    from .utils.config import Config, load_config
    from .utils.logging import get_logger

    raw = load_config(args.config)
    seed = int(raw.get("seed", raw.get("training.seed", os.getenv("PYJEPA_SEED", "0"))))
    seed_all(seed)
    if raw.get("model.type", args.kind) != args.kind:
        raise ValueError("model.type does not match the requested training kind")
    if args.kind in ("lejepa", "temporal"):
        import torch

        from .experiment import Experiment

        if not raw.get("data.path"):
            raise ValueError("Set data.path to a saved float32 tensor in the YAML file")
        options = raw.get("model", Config()).to_dict()
        options.pop("type", None)
        run = Experiment(args.kind, **options)
        x = torch.load(raw.data.path, map_location="cpu", weights_only=True)
        training = dict(raw.get("training", {}))
        training.setdefault("seed", seed)
        run.fit(x, **training)
        run.save(Path(training.get("output_dir", "runs/experiment")) / "experiment.pt")
        return 0

    cfg = Config({**raw.get("model", {}), **raw.get("training", {}), **raw})
    cfg.seed = seed
    if not cfg.get("data.path" if args.kind == "lewm" else "data.root"):
        raise ValueError("Set data.path for HDF5 or data.root for images/video in the YAML file")
    if "mask" in raw:
        mask = raw.mask
        cfg.mask_type = mask.type
        cfg.masks = mask.get(
            "masks",
            [
                dict(
                    spatial_scale=mask.get("pred_mask_scale", [0.15, 0.2]),
                    aspect_ratio=mask.get("aspect_ratio", [0.75, 1.5]),
                    num_blocks=mask.get("num_pred_masks", 1),
                )
            ],
        )
    return {"ijepa": _run_ijepa, "vjepa": _run_vjepa, "lewm": _run_lewm}[args.kind](cfg, get_logger())


def _training_options(cfg):
    from .training import IJEPAConfig, LeWMConfig, TrainConfig

    family = LeWMConfig if "action_dim" in cfg else IJEPAConfig
    keys = set(TrainConfig.__dataclass_fields__) | set(family.__dataclass_fields__)
    return {
        key: cfg[key]
        for key in keys
        if key in cfg
        and key not in ("epochs", "output_dir", "device", "lr", "reg_coeff", "sigreg_weight", "history_size")
    }


def _run_ijepa(cfg, logger) -> int:
    from torch.utils.data import DataLoader

    from .data import ImageDataset, build_image_transform
    from .masks import MultiBlockMaskCollator
    from .models import create_jepa
    from .training import train_ijepa
    from .utils.formatting import model_summary

    transform = build_image_transform(img_size=cfg.get("img_size", 224))
    dataset = ImageDataset(cfg.data.root, transform=transform)
    collator = MultiBlockMaskCollator(
        cfgs_mask=cfg.get("masks", [{"spatial_scale": [0.15, 0.2]}, {"spatial_scale": [0.15, 0.2]}]),
        crop_size=cfg.get("img_size", 224),
        patch_size=cfg.get("patch_size", 16),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.get("batch_size", 64),
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collator,
        drop_last=True,
    )

    model = create_jepa(
        "ijepa",
        encoder=cfg.get("encoder", "vit_small"),
        predictor=cfg.get("predictor", "vit_predictor"),
        img_size=cfg.get("img_size", 224),
        patch_size=cfg.get("patch_size", 16),
        pred_depth=cfg.get("pred_depth", 6),
        pred_embed_dim=cfg.get("pred_embed_dim", 384),
        **{
            k: cfg[k]
            for k in (
                "use_sdpa",
                "use_mask_tokens",
                "uniform_power",
                "zero_init_mask_tokens",
                "encoder_kwargs",
                "predictor_kwargs",
            )
            if k in cfg
        },
        num_mask_tokens=cfg.get("num_mask_tokens", len(cfg.get("masks", [{}, {}]))),
    )
    print(model_summary(model, depth=1))

    train_ijepa(
        model,
        loader,
        epochs=cfg.get("epochs", 100),
        lr=cfg.get("lr", 1e-3),
        reg_coeff=cfg.get("reg_coeff", 0.0),
        output_dir=cfg.get("output_dir", "runs/ijepa"),
        device=cfg.get("device", "auto"),
        **_training_options(cfg),
    )
    return 0


def _run_vjepa(cfg, logger) -> int:
    from torch.utils.data import DataLoader

    from .data import VideoDataset, build_video_transform
    from .masks import MultiBlock3DMaskCollator, RandomTubeMaskCollator
    from .models import create_jepa
    from .training import train_vjepa
    from .utils.formatting import model_summary

    transform = build_video_transform(img_size=cfg.get("img_size", 224))
    dataset = VideoDataset(
        cfg.data.root,
        num_frames=cfg.get("num_frames", 16),
        frame_stride=cfg.get("frame_stride", 4),
        transform=transform,
    )

    mask_type = cfg.get("mask_type", "multiblock3d")
    masks_cfg = cfg.get("masks", [{"spatial_scale": [0.15, 0.2], "temporal_scale": [1.0, 1.0]}])
    if mask_type == "tube":
        collator = RandomTubeMaskCollator(
            cfgs_mask=masks_cfg,
            crop_size=cfg.get("img_size", 224),
            num_frames=cfg.get("num_frames", 16),
            patch_size=cfg.get("patch_size", 16),
            tubelet_size=cfg.get("tubelet_size", 2),
        )
    else:
        collator = MultiBlock3DMaskCollator(
            cfgs_mask=masks_cfg,
            crop_size=cfg.get("img_size", 224),
            num_frames=cfg.get("num_frames", 16),
            patch_size=cfg.get("patch_size", 16),
            tubelet_size=cfg.get("tubelet_size", 2),
        )

    loader = DataLoader(
        dataset,
        batch_size=cfg.get("batch_size", 8),
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collator,
        drop_last=True,
    )

    model = create_jepa(
        "vjepa",
        encoder=cfg.get("encoder", "vit_base"),
        predictor=cfg.get("predictor", "vit_predictor"),
        img_size=cfg.get("img_size", 224),
        patch_size=cfg.get("patch_size", 16),
        num_frames=cfg.get("num_frames", 16),
        tubelet_size=cfg.get("tubelet_size", 2),
        pred_depth=cfg.get("pred_depth", 6),
        pred_embed_dim=cfg.get("pred_embed_dim", 384),
        **{
            k: cfg[k]
            for k in (
                "use_sdpa",
                "use_mask_tokens",
                "uniform_power",
                "zero_init_mask_tokens",
                "encoder_kwargs",
                "predictor_kwargs",
            )
            if k in cfg
        },
        num_mask_tokens=cfg.get("num_mask_tokens", len(masks_cfg)),
    )
    print(model_summary(model, depth=1))

    train_vjepa(
        model,
        loader,
        epochs=cfg.get("epochs", 100),
        lr=cfg.get("lr", 1e-3),
        reg_coeff=cfg.get("reg_coeff", 0.0),
        output_dir=cfg.get("output_dir", "runs/vjepa"),
        device=cfg.get("device", "auto"),
        **_training_options(cfg),
    )
    return 0


def _run_lewm(cfg, logger) -> int:
    from torch.utils.data import DataLoader

    from .data import HDF5TrajectoryDataset
    from .models import build_lewm, create_encoder
    from .training import train_lewm
    from .utils.formatting import model_summary

    dataset = HDF5TrajectoryDataset(
        cfg.data.path,
        window=cfg.get("window", cfg.get("history_size", 3) + cfg.get("num_preds", 1)),
        frameskip=cfg.get("frameskip", 1),
        action_mode=cfg.get("action_mode", "stack"),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.get("batch_size", 32),
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        drop_last=True,
    )

    encoder = create_encoder(
        cfg.get("encoder", "vit_small"),
        img_size=cfg.get("img_size", 64),
        patch_size=cfg.get("patch_size", 16),
    )
    model = build_lewm(
        encoder,
        action_dim=cfg.action_dim * (dataset.frameskip if dataset.action_mode == "stack" else 1),
        history_size=cfg.get("history_size", 3),
        pred_depth=cfg.get("pred_depth", 6),
        emb_dim=cfg.get("emb_dim", 384),
        **{
            k: cfg[k]
            for k in (
                "action_emb_dim",
                "pred_heads",
                "pred_dim_head",
                "pred_mlp_dim",
                "pred_hidden_dim",
                "projector_hidden",
                "use_projector",
                "use_pred_proj",
            )
            if k in cfg
        },
    )
    print(model_summary(model, depth=1))

    train_lewm(
        model,
        loader,
        epochs=cfg.get("epochs", 100),
        lr=cfg.get("lr", 1e-4),
        sigreg_weight=cfg.get("sigreg_weight", 0.09),
        history_size=cfg.get("history_size", 3),
        output_dir=cfg.get("output_dir", "runs/lewm"),
        device=cfg.get("device", "auto"),
        **_training_options(cfg),
    )
    return 0


# ---------------------------------------------------------------------------
# v0.3.0 -- production subcommands
# ---------------------------------------------------------------------------


def _cmd_hub(args: argparse.Namespace) -> int:
    """List pretrained models in the hub or show info for one."""
    from .hub import hub_info, list_pretrained
    from .utils.formatting import _hrule

    if args.model:
        info = hub_info(args.model)
        print(_hrule(76, "-"))
        print(f"  Model: {info['id']}")
        print(_hrule(76, "-"))
        for k, v in info.items():
            if k != "id":
                print(f"  {k:<16} {v}")
        print(_hrule(76, "-"))
        return 0

    models = list_pretrained()
    print(_hrule(76, "-"))
    print(f"  pyjepa Hub -- {len(models)} pretrained / preset models")
    print(_hrule(76, "-"))
    for m in models:
        info = hub_info(m)
        print(f"  {m:<28} ({info['family']}) {info['description']}")
    print(_hrule(76, "-"))
    print("  Load any of these with:  pyjepa.from_pretrained(<id>)")
    print(_hrule(76, "-"))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Launch the FastAPI inference server."""
    from .serve import serve

    serve(
        model_id=args.model,
        host=args.host,
        port=args.port,
        device=args.device,
        workers=args.workers,
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Export a model to PT2, ONNX, TorchScript, SafeTensors, or CoreML."""
    import torch

    from .export import to_coreml, to_onnx, to_pt2, to_safetensors, to_torchscript
    from .hub import from_pretrained

    model = from_pretrained(args.model)
    if args.format != "safetensors":
        model = getattr(model, "encoder", model)
    shape = tuple(int(x) for x in args.input_shape.split(","))
    example = torch.randn(*shape)

    if args.format == "pt2":
        to_pt2(model, args.output, example)
    elif args.format == "onnx":
        to_onnx(model, args.output, example_input=example, opset_version=args.opset)
    elif args.format == "torchscript":
        to_torchscript(model, args.output, method=args.method, example_input=example)
    elif args.format == "safetensors":
        to_safetensors(model, args.output)
    elif args.format == "coreml":
        to_coreml(model, args.output, example_input=example)
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    """Quantize a model to INT8 (dynamic by default)."""
    import torch

    from .hub import from_pretrained
    from .quantize import compare_sizes, dynamic_quantize

    model = from_pretrained(args.model)
    qmodel = dynamic_quantize(model)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(qmodel.state_dict(), out_path)
    stats = compare_sizes(model, qmodel)
    from .utils.formatting import _hrule

    print(_hrule(60, "-"))
    print("  Quantization complete")
    print(_hrule(60, "-"))
    for k, v in stats.items():
        print(f"  {k:<10} {v}")
    print(f"  saved to   {out_path}")
    print(_hrule(60, "-"))
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    """Run a full profile on a model: params, FLOPs, latency, top layers."""
    import torch

    from .hub import from_pretrained
    from .profiler import profile

    model = from_pretrained(args.model)
    # For JEPA/V-JEPA/LeWM models, the inference path is the encoder
    if hasattr(model, "encoder") and not args.full:
        target = model.encoder
        print(f"  Profiling .encoder (use --full to profile the whole model)")
    else:
        target = model
    shape = tuple(int(x) for x in args.input_shape.split(","))
    example = torch.randn(*shape)
    report = profile(target, example, device=args.device, warmup=args.warmup, iters=args.iters)
    print(report)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate saved (features, labels) tensors or encode samples first."""
    import torch

    from .evaluator import Evaluator
    from .hub import from_pretrained

    def loader(path):
        samples, labels = torch.load(path, map_location="cpu", weights_only=True)
        return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(samples, labels), batch_size=32)

    model = from_pretrained(args.model) if args.model else torch.nn.Identity()
    evaluator = Evaluator(getattr(model, "encoder", model), device=args.device)
    print(evaluator.knn(loader(args.train), loader(args.val), k=args.k))
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyjepa",
        description=("Train, inspect and export joint embedding models."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            inspection:
              pyjepa info                            Show hardware and device details
              pyjepa list                            List encoders, predictors, models
              pyjepa debug temporal --json           Check a synthetic batch
              pyjepa summary vit_small               Print encoder architecture summary
              pyjepa hub                             List all pretrained / preset models
              pyjepa hub ijepa-vit-tiny              Show info for one hub model

            training:
              pyjepa train ijepa -c ijepa.yaml       Train I-JEPA from config
              pyjepa train vjepa -c vjepa.yaml       Train V-JEPA from config
              pyjepa train lewm  -c lewm.yaml        Train LeWM world model

            optimization:
              pyjepa benchmark                       Forward-pass throughput test
              pyjepa profile -m ijepa-vit-tiny       FLOPs, latency, top layers
              pyjepa quantize -m ijepa-vit-tiny      INT8 quantization

            deployment:
              pyjepa export -m ijepa-vit-tiny -f onnx -o model.onnx
              pyjepa export -m ijepa-vit-tiny -f pt2 -o model.pt2
              pyjepa serve  -m ijepa-vit-tiny --port 8000    REST API

            environment variables:
              PYJEPA_DEVICE    Override device (cuda, cuda:0, mps, cpu)
              PYJEPA_LOG       Set log level (DEBUG, INFO, WARNING, ERROR)
              PYJEPA_SEED      Global random seed (default: 0)
              PYJEPA_HOME      Cache directory (default: ~/.cache/pyjepa)

            documentation: https://github.com/aslam-anees/py-jepa
        """),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pyjepa {__version__}",
        help="Print version and exit.",
    )
    sub = parser.add_subparsers(dest="cmd", title="commands")
    from .studio import start

    studio = sub.add_parser("studio", help="Start the local PyJEPA Studio")
    studio.add_argument("runs", nargs="?", default="runs")
    studio.add_argument("--port", type=int, default=8400)
    studio.add_argument("--no-browser", action="store_true")
    studio.set_defaults(func=start)

    # -- version --
    p_ver = sub.add_parser("version", help="Print version string.")
    p_ver.set_defaults(func=_cmd_version)

    # -- info --
    p_info = sub.add_parser(
        "info",
        help="Show hardware, device, and build information.",
        description=(
            "Prints a detailed report of the detected hardware, including device type, "
            "memory, supported dtypes, SDPA availability, and torch.compile compatibility. "
            "Also shows device-specific recommendations for optimal training."
        ),
    )
    p_info.add_argument(
        "--device",
        "-d",
        type=str,
        default=None,
        help='Device to inspect. Default: auto-detect. Examples: "cuda", "mps", "cpu".',
    )
    p_info.set_defaults(func=_cmd_info)

    # -- list --
    p_list = sub.add_parser(
        "list",
        help="List all registered encoders, predictors, models, losses, and planners.",
    )
    p_list.set_defaults(func=_cmd_list)

    # -- summary --
    p_summary = sub.add_parser(
        "summary",
        help="Print model architecture summary with parameter counts.",
        description=(
            "Instantiate an encoder by name and print a layer-by-layer summary "
            "with parameter counts. Useful for quickly comparing model sizes."
        ),
    )
    p_summary.add_argument("encoder", type=str, help="Encoder name, e.g. vit_small, vit_base, vit_huge.")
    p_summary.add_argument("--img-size", type=int, default=224, help="Input image size (default: 224).")
    p_summary.add_argument("--patch-size", type=int, default=16, help="Patch size (default: 16).")
    p_summary.add_argument(
        "--num-frames", type=int, default=1, help="Number of frames for video (default: 1)."
    )
    p_summary.add_argument("--tubelet-size", type=int, default=2, help="Tubelet size for video (default: 2).")
    p_summary.add_argument("--depth", type=int, default=2, help="Depth of submodule display (default: 2).")
    p_summary.set_defaults(func=_cmd_summary)

    # -- benchmark --
    p_bench = sub.add_parser(
        "benchmark",
        help="Run a quick forward-pass throughput benchmark.",
        description=(
            "Creates a model and runs timed forward passes to measure throughput. "
            "Reports latency (ms/batch) and throughput (images/sec). Useful for "
            "comparing devices (CUDA vs MPS vs CPU) and model sizes."
        ),
    )
    p_bench.add_argument("--device", "-d", type=str, default=None, help="Device to benchmark on.")
    p_bench.add_argument(
        "--encoder", "-e", type=str, default="vit_small", help="Encoder to benchmark (default: vit_small)."
    )
    p_bench.add_argument("--img-size", type=int, default=224, help="Input image size (default: 224).")
    p_bench.add_argument("--batch-size", "-b", type=int, default=8, help="Batch size (default: 8).")
    p_bench.set_defaults(func=_cmd_benchmark)

    debug = sub.add_parser("debug", help="Check synthetic inference, finiteness and embedding diversity.")
    debug.add_argument("kind", nargs="?", default="ijepa", choices=["ijepa", "vjepa", "lejepa", "temporal"])
    debug.add_argument("--checkpoint", type=Path, help="Experiment.save file, overrides kind")
    debug.add_argument("--device", default="cpu")
    debug.add_argument("--json", action="store_true")
    debug.set_defaults(func=_cmd_debug)

    # -- train --
    p_train = sub.add_parser(
        "train",
        help="Train a JEPA or world model from a YAML config file.",
        description=(
            "Launch a training run from a YAML configuration. "
            "The config file specifies model architecture, dataset paths, training "
            "hyperparameters, and hardware settings. See configs/ for annotated examples."
        ),
    )
    p_train.add_argument(
        "kind",
        choices=["ijepa", "vjepa", "lewm", "lejepa", "temporal"],
        help="Model family to train.",
    )
    p_train.add_argument(
        "--config",
        "-c",
        required=True,
        type=Path,
        help="Path to YAML config file.",
    )
    p_train.set_defaults(func=_cmd_train)

    # -- hub --
    p_hub = sub.add_parser(
        "hub",
        help="List or inspect models in the pyjepa hub.",
        description="List all available pretrained / preset models, or show details for one.",
    )
    p_hub.add_argument("model", nargs="?", default=None, help="Optional model id to inspect.")
    p_hub.set_defaults(func=_cmd_hub)

    # -- serve --
    p_serve = sub.add_parser(
        "serve",
        help="Launch a FastAPI inference server.",
        description="Self-hosted REST API for embedding / inference. Requires fastapi, uvicorn, pydantic.",
    )
    p_serve.add_argument("--model", "-m", required=True, help="Hub model id (e.g. ijepa-vit-tiny).")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_serve.add_argument("--port", "-p", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--device", "-d", default=None, help="Device override.")
    p_serve.add_argument("--workers", type=int, default=1, help="Uvicorn workers (default: 1).")
    p_serve.set_defaults(func=_cmd_serve)

    # -- export --
    p_export = sub.add_parser(
        "export",
        help="Export a model to PT2, ONNX, TorchScript, SafeTensors, or CoreML.",
        description="Convert a pyjepa model to a production-ready inference format.",
    )
    p_export.add_argument("--model", "-m", required=True, help="Hub model id or local dir.")
    p_export.add_argument(
        "--format", "-f", required=True, choices=["pt2", "onnx", "torchscript", "safetensors", "coreml"]
    )
    p_export.add_argument("--output", "-o", required=True, help="Output file path.")
    p_export.add_argument(
        "--input-shape",
        default="1,3,224,224",
        help='Example input shape, comma-separated (default: "1,3,224,224").',
    )
    p_export.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    p_export.add_argument(
        "--method", choices=["trace", "script"], default="trace", help="TorchScript export method."
    )
    p_export.set_defaults(func=_cmd_export)

    # -- quantize --
    p_quant = sub.add_parser(
        "quantize",
        help="Quantize a model to INT8.",
        description="Apply dynamic INT8 quantization to a model and save the result.",
    )
    p_quant.add_argument("--model", "-m", required=True, help="Hub model id or local dir.")
    p_quant.add_argument("--output", "-o", required=True, help="Output state_dict path.")
    p_quant.set_defaults(func=_cmd_quantize)

    # -- profile --
    p_prof = sub.add_parser(
        "profile",
        help="Profile a model: params, FLOPs, latency, top layers.",
        description="Run a comprehensive profiling pass for performance analysis.",
    )
    p_prof.add_argument("--model", "-m", required=True, help="Hub model id or local dir.")
    p_prof.add_argument(
        "--input-shape", default="1,3,224,224", help='Example input shape (default: "1,3,224,224").'
    )
    p_prof.add_argument("--device", "-d", default=None, help="Device override.")
    p_prof.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    p_prof.add_argument("--iters", type=int, default=20, help="Measurement iterations (default: 20).")
    p_prof.add_argument(
        "--full", action="store_true", help="Profile the whole JEPA model rather than just the encoder."
    )
    p_prof.set_defaults(func=_cmd_profile)

    from .doctor import command

    doctor = sub.add_parser("doctor", help="Check a training batch on a disposable model copy")
    doctor.add_argument(
        "kind", nargs="?", default="ijepa", choices=["ijepa", "vjepa", "temporal", "lejepa", "lewm"]
    )
    doctor.add_argument("--checkpoint", type=Path, help="Experiment export overriding kind")
    doctor.add_argument("--data", type=Path, help="Saved tensor or trajectory dictionary")
    doctor.add_argument("--steps", type=int, default=5)
    doctor.add_argument("--epochs", type=int, default=1)
    doctor.add_argument("--batches", type=int, default=1)
    doctor.add_argument("--lr", type=float, default=0.001)
    doctor.add_argument("--device", default="cpu")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=command)

    # -- evaluate --
    p_eval = sub.add_parser(
        "evaluate",
        help="Run a downstream evaluation (see API docs).",
    )
    for split in ("train", "val"):
        p_eval.add_argument("--" + split, required=True, help="Torch file containing (samples, labels)")
    p_eval.add_argument("--model", help="Optional local model directory for raw samples")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("-k", "--k", type=int, default=20)
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _make_parser()
    args = parser.parse_args(argv)

    if args.cmd is None:
        parser.print_help()
        return 0

    try:
        return args.func(args)
    except (
        FileExistsError,
        FileNotFoundError,
        ValueError,
        FloatingPointError,
        ImportError,
        KeyError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
