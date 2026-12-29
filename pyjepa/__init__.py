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
from .inference import (
    Encoder,
    Rollout,
    embed_image,
    embed_video,
    rollout_latent,
    surprise_score,
)
from .losses import JEPALoss, SIGReg, VICRegLoss, VarianceRegularizer, prediction_loss
from .masks import (
    MultiBlock3DMaskCollator,
    MultiBlockMaskCollator,
    RandomPatchMaskCollator,
    RandomTubeMaskCollator,
)
from .models import (
    IJEPA,
    LeWM,
    VJEPA,
    ARPredictor,
    ActionEmbedder,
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
    vit_small,
    vit_micro,
    vit_tiny,
)
from .nn import AttentiveClassifier, AttentivePooler
from .optim import (
    CosineWDSchedule,
    EMA,
    LinearSchedule,
    MomentumScheduler,
    WarmupCosineSchedule,
    build_optimizer,
    build_param_groups,
)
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
from .training import (
    BaseTrainer,IJEPAConfig,LeWMConfig,VJEPAConfig,FinetuneConfig,
    IJEPATrainer,
    LeWMTrainer,
    LinearProbeTrainer,
    TrainConfig,
    TrainState,
    VJEPATrainer,
    finetune_classifier,
    train_ijepa,
    train_lewm,
    train_vjepa,
)
from .utils import Config, load_config, model_summary, save_config

# v0.3.0 — production grade additions
from .pipelines import pipeline, available_pipelines, Pipeline
from .hub import from_preset,from_pretrained, save_pretrained, list_pretrained, hub_info, register_model
from .evaluator import Evaluator, EvalResult
from .profiler import profile, ProfileReport
from . import quantize, export, distributed, loggers, serve as _serve_module

# Avoid re-import for tab completion; import these lazily
from . import data, inference, losses, masks, models, nn, planning, training, utils  # noqa: F401

from .diagnostics import embedding_stats
from .experiment import Experiment,JEPA
from .training.unified import Trainer
from .training.callbacks import Callback,Checkpoint,EarlyStopping,RunLogger
from .models.regularized import LeJEPA, TemporalJEPA
from .training.regularized import ObjectiveTrainer

from .registry import register_mask,create_mask,register_planner,create_planner,register_loss,create_loss,register_environment,create_environment

__all__ = ['register_mask','create_mask','register_planner','create_planner','register_loss','create_loss','register_environment','create_environment',"Callback","Checkpoint","EarlyStopping","RunLogger","JEPA","Trainer",
    "embedding_stats",
    "LeJEPA",
    "TemporalJEPA",
    "ObjectiveTrainer",
    "Experiment",
    "ARPredictor",
    "ActionEmbedder",
    "AttentiveClassifier",
    "AttentivePooler",
    "BaseTrainer","IJEPAConfig","LeWMConfig","VJEPAConfig","FinetuneConfig",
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
    "from_pretrained","from_preset",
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
