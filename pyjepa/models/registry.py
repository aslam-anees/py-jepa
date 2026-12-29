"""Registry pattern for encoders / predictors / world models.

Lets researchers register a new architecture once and then refer to it everywhere
by string — config files, CLI, examples — without changing library code.

    from pyjepa.models import register_encoder, create_encoder

    @register_encoder("my_funky_vit")
    def my_vit(**kwargs):
        return VisionTransformer(embed_dim=512, depth=10, num_heads=8, **kwargs)

    enc = create_encoder("my_funky_vit", img_size=128)
"""

from __future__ import annotations

from functools import wraps
from inspect import Parameter, signature
from typing import Any, Callable

import torch.nn as nn

from .action_encoder import ActionEmbedder, MLPProjector
from .ijepa import IJEPA
from .lewm import ARPredictor, LeWM
from .predictor import vit_predictor
from .regularized import LeJEPA, TemporalJEPA
from .vit import vit_base, vit_giant, vit_huge, vit_large, vit_micro, vit_small, vit_tiny
from .vjepa import VJEPA
from .wrappers import MultiMaskWrapper, PredictorMultiMaskWrapper

_ENCODERS: dict[str, Callable[..., nn.Module]] = {
    "vit_micro": vit_micro,
    "vit_tiny": vit_tiny,
    "vit_small": vit_small,
    "vit_base": vit_base,
    "vit_large": vit_large,
    "vit_huge": vit_huge,
    "vit_giant": vit_giant,
}

_PREDICTORS: dict[str, Callable[..., nn.Module]] = {
    "vit_predictor": vit_predictor,
    "ar_predictor": ARPredictor,
}

_JEPAS: dict[str, Callable[..., nn.Module]] = {}


def register_encoder(name: str, fn: Callable[..., nn.Module] | None = None):
    """Register an encoder factory. Usable as a decorator or direct call."""

    def _wrap(fn: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        _ENCODERS[name] = fn
        return fn

    return _wrap if fn is None else _wrap(fn)


def register_predictor(name: str, fn: Callable[..., nn.Module] | None = None):
    def _wrap(fn: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        _PREDICTORS[name] = fn
        return fn

    return _wrap if fn is None else _wrap(fn)


def register_jepa(name: str, fn: Callable[..., nn.Module] | None = None):
    def _wrap(fn: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        _JEPAS[name] = fn
        return fn

    return _wrap if fn is None else _wrap(fn)


def available_encoders() -> list[str]:
    return sorted(_ENCODERS.keys())


def available_predictors() -> list[str]:
    return sorted(_PREDICTORS.keys())


def available_jepas() -> list[str]:
    return sorted(set(_JEPAS) | {"ijepa", "vjepa", "lewm", "lejepa", "temporal"})


def create_encoder(name: str, **kwargs: Any) -> nn.Module:
    """Build an encoder by registry name. Unknown names raise a helpful error."""
    if name not in _ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; available: {available_encoders()}")
    model = _ENCODERS[name](**kwargs)
    model._pyjepa_encoder = (name, kwargs)
    return model


def create_predictor(name: str, **kwargs: Any) -> nn.Module:
    if name not in _PREDICTORS:
        raise KeyError(f"unknown predictor {name!r}; available: {available_predictors()}")
    return _PREDICTORS[name](**kwargs)


def _configured(factory):
    @wraps(factory)
    def construct(name="ijepa", **options):
        if name in ("lewm", "lejepa"):
            options.setdefault("projector_norm", "batch")
            if options["projector_norm"] is nn.LayerNorm:
                options["projector_norm"] = "layer"
            elif options["projector_norm"] is nn.BatchNorm1d:
                options["projector_norm"] = "batch_both"
        model = factory(name, **options)
        defaults = {}
        constructors = {"lewm": build_lewm, "temporal": TemporalJEPA, "lejepa": LeJEPA}
        for fn in (factory, constructors.get(name, _JEPAS.get(name))):
            if fn is None:
                continue
            for key, param in signature(fn).parameters.items():
                if key != "name" and param.default is not Parameter.empty:
                    defaults[key] = param.default
        defaults.update(getattr(model, "_pyjepa_config", {}))
        model._pyjepa_config = {**defaults, "name": name, **options}
        model._pyjepa_family = name
        return model

    return construct


@_configured
def create_jepa(
    name: str = "ijepa",
    *,
    encoder: str = "vit_base",
    predictor: str = "vit_predictor",
    img_size: int = 224,
    patch_size: int = 16,
    num_frames: int = 1,
    tubelet_size: int = 2,
    pred_depth: int = 6,
    pred_embed_dim: int = 384,
    num_mask_tokens: int = 2,
    use_mask_tokens: bool = True,
    zero_init_mask_tokens: bool = True,
    use_sdpa: bool = True,
    uniform_power: bool = False,
    wrap_multimask: bool = True,
    encoder_kwargs: dict | None = None,
    predictor_kwargs: dict | None = None,
    **extra: Any,
) -> nn.Module:
    """One-call factory for a fully wired JEPA.

    Args:
        name: ``ijepa`` (image), ``vjepa`` (video), ``lewm`` (world model), or any
            name registered via :func:`register_jepa`.
        encoder: registered encoder name.
        predictor: registered predictor name.
        wrap_multimask: wrap encoder/predictor in MultiMask wrappers (I/V-JEPA only).

    Extra kwargs are forwarded to the constructor of the JEPA wrapper.
    """
    from .options import reject_unknown

    if name in _JEPAS:
        factory = _JEPAS[name]
        options = dict(
            encoder=encoder,
            predictor=predictor,
            img_size=img_size,
            patch_size=patch_size,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            pred_depth=pred_depth,
            pred_embed_dim=pred_embed_dim,
            num_mask_tokens=num_mask_tokens,
            use_mask_tokens=use_mask_tokens,
            zero_init_mask_tokens=zero_init_mask_tokens,
            use_sdpa=use_sdpa,
            uniform_power=uniform_power,
            wrap_multimask=wrap_multimask,
            encoder_kwargs=encoder_kwargs,
            predictor_kwargs=predictor_kwargs,
        )
        params = signature(factory).parameters
        if not any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
            options = {k: v for k, v in options.items() if k in params}
        return factory(**options, **extra)

    constructors = {"temporal": TemporalJEPA, "lejepa": LeJEPA, "lewm": build_lewm}
    ctor = constructors.get(name)
    unknown = {k: v for k, v in extra.items() if not ctor or k not in signature(ctor).parameters}
    reject_unknown(unknown, create_jepa, *([ctor] if ctor else []))
    if name == "temporal":
        return TemporalJEPA(**extra)
    if name not in available_jepas():
        raise KeyError(f"unknown jepa kind {name!r}; available: {available_jepas()}")
    if name == "lewm" and "action_dim" not in extra:
        raise ValueError("Pass action_dim or use build_lewm() to construct a LeWM model")

    enc_kwargs = dict(
        img_size=img_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        use_sdpa=use_sdpa,
        uniform_power=uniform_power,
    )
    enc_kwargs.update(encoder_kwargs or {})
    enc = create_encoder(encoder, **enc_kwargs)

    if name == "lejepa":
        return LeJEPA(enc, **extra)
    if name == "lewm":
        extra.setdefault("emb_dim", enc.embed_dim)
        return build_lewm(enc, pred_depth=pred_depth, **extra)

    pred_kwargs = dict(
        img_size=img_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=enc.embed_dim,
        predictor_embed_dim=pred_embed_dim,
        depth=pred_depth,
        num_heads=enc.num_heads,
        uniform_power=uniform_power,
        use_mask_tokens=use_mask_tokens,
        num_mask_tokens=num_mask_tokens,
        zero_init_mask_tokens=zero_init_mask_tokens,
        use_sdpa=use_sdpa,
    )
    pred_kwargs.update(predictor_kwargs or {})
    if predictor == "vit_predictor" and pred_kwargs["predictor_embed_dim"] % pred_kwargs["num_heads"]:
        raise ValueError(
            "pred_embed_dim must be divisible by predictor num_heads. Override predictor_kwargs['num_heads']."
        )
    pred = create_predictor(predictor, **pred_kwargs)

    if wrap_multimask:
        enc = MultiMaskWrapper(enc)
        pred = PredictorMultiMaskWrapper(pred)

    if name == "ijepa":
        return IJEPA(encoder=enc, predictor=pred)
    return VJEPA(encoder=enc, predictor=pred)


def build_lewm(
    encoder: nn.Module,
    *,
    action_dim: int,
    history_size: int = 3,
    pred_depth: int = 6,
    pred_heads: int = 6,
    pred_dim_head: int = 64,
    pred_mlp_dim: int = 1024,
    pred_hidden_dim: int | None = None,
    emb_dim: int = 384,
    action_emb_dim: int = 64,
    num_cameras: int = 1,
    joint_dim: int = 0,
    action_mean=None,
    action_scale=None,
    projector_hidden: int = 1024,
    use_projector: bool = True,
    use_pred_proj: bool = True,
    projector_norm: str | type[nn.Module] | None = "batch",
) -> LeWM:
    """Convenience builder for a LeWM model around any encoder.

    Provide an encoder that returns ``[B, D]`` (or HF-compatible). We auto-derive
    the latent dim from the encoder's output and wire up the predictor.

    Args:
        projector_norm: "batch" normalizes the encoder projector across samples and
            uses LayerNorm on predictions. "layer" restores the old architecture.
            Passing a module type explicitly applies it to both heads.
    """
    options = locals().copy()
    options.pop("encoder")
    if projector_norm is nn.LayerNorm:
        options["projector_norm"] = "layer"
    elif projector_norm is nn.BatchNorm1d:
        options["projector_norm"] = "batch_both"
    pred_norm = nn.LayerNorm if projector_norm == "batch" else projector_norm
    if isinstance(projector_norm, str):
        norms = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm, "batch_both": nn.BatchNorm1d}
        if projector_norm not in norms:
            raise ValueError("Unknown projector_norm")
        projector_norm = norms[projector_norm]
        pred_norm = norms.get(pred_norm, pred_norm)
    pred_hidden_dim = pred_hidden_dim or emb_dim
    predictor = ARPredictor(
        num_frames=history_size,
        depth=pred_depth,
        heads=pred_heads,
        dim_head=pred_dim_head,
        mlp_dim=pred_mlp_dim,
        input_dim=emb_dim,
        hidden_dim=pred_hidden_dim,
        cond_dim=action_emb_dim,
    )
    if num_cameras < 1 or joint_dim < 0 or (not use_projector and (joint_dim or num_cameras > 1)):
        raise ValueError("Use at least one camera and enable the projector for sensor fusion")
    action_encoder = ActionEmbedder(
        input_dim=action_dim, emb_dim=action_emb_dim, mean=action_mean, scale=action_scale
    )
    for key in ("action_mean", "action_scale"):
        if options[key] is not None:
            options[key] = list(map(float, options[key]))
    projector = (
        MLPProjector(
            input_dim=getattr(encoder, "embed_dim", emb_dim) * num_cameras + joint_dim,
            hidden_dim=projector_hidden,
            output_dim=emb_dim,
            norm_fn=projector_norm,
        )
        if use_projector
        else None
    )
    pred_proj = (
        MLPProjector(input_dim=emb_dim, hidden_dim=projector_hidden, output_dim=emb_dim, norm_fn=pred_norm)
        if use_pred_proj
        else None
    )
    model = LeWM(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        num_cameras=num_cameras,
        joint_dim=joint_dim,
        projector=projector,
        pred_proj=pred_proj,
        history_size=history_size,
    )
    if hasattr(encoder, "_pyjepa_encoder"):
        name, kwargs = encoder._pyjepa_encoder
        model._pyjepa_config = dict(name="lewm", encoder=name, encoder_kwargs=kwargs, **options)
        model._pyjepa_family = "lewm"
    return model
