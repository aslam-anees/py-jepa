"""pyjepa — a unified library for JEPA, V-JEPA, LeWM, and physical-intelligence research.

Quick start::

    import pyjepa

    # 1. Build a model
    model = pyjepa.create_jepa("ijepa", encoder="vit_small", img_size=224)

    # 2. Train on your data
    pyjepa.train_ijepa(model, train_loader, epochs=100)

    # 3. Embed
    feats = pyjepa.embed_image(model.encoder, images)

For world-modeling / planning, see :func:`build_lewm`, :func:`train_lewm`, and
the :mod:`pyjepa.planning` subpackage.

The library is organized so that every level (models, losses, training, planning)
can be used independently — if you have a custom data pipeline or optimizer,
you can drop only the model + loss into your own loop.
"""

# Avoid re-import for tab completion; import these lazily
from . import (  # noqa: F401
    data,
    distributed,
    estimate,
    explain,
    export,
    inference,
    io,
    loggers,
    losses,
    masks,
    models,
    nn,
    planning,
    quantize,
    sim,
    training,
    utils,
)
from . import serve as _serve_module
from ._version import __version__

# Re-export the most useful entry points at the top level
from .device import (
    DeviceInfo,
    autocast,
    device_info,
    get_device,
    get_grad_scaler,
    seed_all,
    to_device,
)
from .diagnostics import embedding_stats
from .evaluator import EvalResult, Evaluator
from .experiment import JEPA, Experiment
from .hub import from_preset, from_pretrained, hub_info, list_pretrained, register_model, save_pretrained
from .inference import (
    Encoder,
    Rollout,
    embed_image,
    embed_video,
    rollout_latent,
    surprise_score,
)
from .io import open_model as open
from .losses import JEPALoss, SIGReg, VarianceRegularizer, VICRegLoss, prediction_loss
from .masks import (
    MultiBlock3DMaskCollator,
    MultiBlockMaskCollator,
    RandomPatchMaskCollator,
    RandomTubeMaskCollator,
)
from .models import (
    IJEPA,
    VJEPA,
    ActionEmbedder,
    ARPredictor,
    LeWM,
    MLPProjector,
    MultiMaskWrapper,
    PredictorMultiMaskWrapper,
    VisionTransformer,
    VisionTransformerPredictor,
    available_encoders,
    available_jepas,
    available_predictors,
    build_lewm,
    create_encoder,
    create_jepa,
    create_predictor,
    register_encoder,
    register_jepa,
    register_predictor,
    vit_base,
    vit_giant,
    vit_huge,
    vit_large,
    vit_micro,
    vit_small,
    vit_tiny,
)
from .models.regularized import LeJEPA, TemporalJEPA
from .nn import AttentiveClassifier, AttentivePooler
from .optim import (
    EMA,
    CosineWDSchedule,
    LinearSchedule,
    MomentumScheduler,
    WarmupCosineSchedule,
    build_optimizer,
    build_param_groups,
)

# v0.3.0 — production grade additions
from .pipelines import Pipeline, available_pipelines, pipeline
from .planning import (
    CEMConfig,
    CEMPlanner,
    MPPIConfig,
    MPPIPlanner,
    PlanConfig,
    RandomPolicy,
    RandomShootingPlanner,
    WorldModelPolicy,
)
from .profiler import ProfileReport, profile
from .registry import (
    create_environment,
    create_loss,
    create_mask,
    create_planner,
    register_environment,
    register_loss,
    register_mask,
    register_planner,
)
from .training import (
    BaseTrainer,
    FinetuneConfig,
    IJEPAConfig,
    IJEPATrainer,
    LeWMConfig,
    LeWMTrainer,
    LinearProbeTrainer,
    TrainConfig,
    TrainState,
    VJEPAConfig,
    VJEPATrainer,
    finetune_classifier,
    train_ijepa,
    train_lewm,
    train_vjepa,
)
from .training.callbacks import Callback, Checkpoint, CollapseMonitor, EarlyStopping, RunLogger
from .training.regularized import ObjectiveTrainer
from .training.unified import Trainer
from .utils import Config, load_config, model_summary, save_config

_exports = [
    "CollapseMonitor",
    "explain",
    "register_mask",
    "create_mask",
    "register_planner",
    "create_planner",
    "register_loss",
    "create_loss",
    "register_environment",
    "create_environment",
    "Callback",
    "Checkpoint",
    "EarlyStopping",
    "RunLogger",
    "JEPA",
    "open",
    "sim",
    "Trainer",
    "embedding_stats",
    "LeJEPA",
    "TemporalJEPA",
    "ObjectiveTrainer",
    "Experiment",
    "ARPredictor",
    "ActionEmbedder",
    "AttentiveClassifier",
    "AttentivePooler",
    "BaseTrainer",
    "IJEPAConfig",
    "LeWMConfig",
    "VJEPAConfig",
    "FinetuneConfig",
    "CEMConfig",
    "CEMPlanner",
    "Config",
    "CosineWDSchedule",
    "DeviceInfo",
    "EMA",
    "Encoder",
    "IJEPA",
    "IJEPATrainer",
    "JEPALoss",
    "LeWM",
    "LeWMTrainer",
    "LinearProbeTrainer",
    "LinearSchedule",
    "MLPProjector",
    "MPPIConfig",
    "MPPIPlanner",
    "MomentumScheduler",
    "MultiBlock3DMaskCollator",
    "MultiBlockMaskCollator",
    "MultiMaskWrapper",
    "PlanConfig",
    "PredictorMultiMaskWrapper",
    "RandomPatchMaskCollator",
    "RandomPolicy",
    "RandomShootingPlanner",
    "RandomTubeMaskCollator",
    "Rollout",
    "SIGReg",
    "TrainConfig",
    "TrainState",
    "VICRegLoss",
    "VJEPA",
    "VJEPATrainer",
    "VarianceRegularizer",
    "VisionTransformer",
    "VisionTransformerPredictor",
    "WarmupCosineSchedule",
    "WorldModelPolicy",
    "__version__",
    # v0.3.0 production-grade
    "EvalResult",
    "Evaluator",
    "Pipeline",
    "ProfileReport",
    "available_pipelines",
    "distributed",
    "export",
    "from_pretrained",
    "from_preset",
    "hub_info",
    "list_pretrained",
    "loggers",
    "pipeline",
    "profile",
    "quantize",
    "register_model",
    "save_pretrained",
    "autocast",
    "available_encoders",
    "available_jepas",
    "available_predictors",
    "build_lewm",
    "build_optimizer",
    "build_param_groups",
    "create_encoder",
    "create_jepa",
    "create_predictor",
    "device_info",
    "embed_image",
    "embed_video",
    "finetune_classifier",
    "get_device",
    "get_grad_scaler",
    "load_config",
    "model_summary",
    "prediction_loss",
    "register_encoder",
    "register_jepa",
    "register_predictor",
    "rollout_latent",
    "save_config",
    "seed_all",
    "surprise_score",
    "to_device",
    "train_ijepa",
    "train_lewm",
    "train_vjepa",
    "vit_base",
    "vit_giant",
    "vit_huge",
    "vit_large",
    "vit_small",
    "vit_micro",
    "vit_tiny",
]

# Keep old explicit imports available while making wildcard imports predictable.
__all__ = [
    "JEPA",
    "open",
    "sim",
    "Experiment",
    "Trainer",
    "TrainConfig",
    "Callback",
    "Checkpoint",
    "EarlyStopping",
    "CollapseMonitor",
    "RunLogger",
    "create_jepa",
    "register_jepa",
    "build_lewm",
    "pipeline",
    "from_preset",
    "from_pretrained",
    "save_pretrained",
    "embedding_stats",
    "PlanConfig",
    "WorldModelPolicy",
    "explain",
]

from types import ModuleType as _ModuleType

_legacy = {
    key: globals()[key]
    for key in _exports
    if key not in __all__ and not key.startswith("_") and not isinstance(globals()[key], _ModuleType)
}
for _key in _legacy:
    del globals()[_key]


def __getattr__(name):
    import warnings

    if name not in _legacy:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _legacy[name]
    target = getattr(value, "__module__", None)
    if target:
        warnings.warn(
            f"Use from {target} import {name}. The pyjepa.{name} shortcut is deprecated.",
            DeprecationWarning,
            stacklevel=2,
        )
    return value


def __dir__():
    return sorted(set(globals()) | set(_legacy))
