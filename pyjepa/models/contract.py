"""Small PyTorch-facing contract for built-in models."""

from __future__ import annotations

from copy import deepcopy

from torch import nn


class StepOutput(dict):
    """Mapping of named scalars with a differentiable loss."""

    @property
    def loss(self):
        return self["loss"]


class JointModel(nn.Module):
    def get_config(self):
        """Factory options for models created with create_jepa."""
        return deepcopy(getattr(self, "_pyjepa_config", {}))

    def encode(self, x):
        z = self.encoder(x)
        return z.mean(1) if z.ndim == 3 else z

    def training_step(self, batch):
        return StepOutput(self(batch))


def masked_batch(batch, grid, ratio=0.6):
    from ..masks import MultiBlock3DMaskCollator
    from ..training.ijepa import _extract_pixels

    if isinstance(batch, (list, tuple)) and len(batch) == 3 and isinstance(batch[1], (list, tuple)):
        return batch
    x = _extract_pixels(batch)
    if not 0 < ratio < 1:
        raise ValueError("Use 0 < mask_ratio < 1")
    # Nominal area across four targets. Overlaps reduce the union.
    scale = ratio / 4
    collate = MultiBlock3DMaskCollator([dict(num_blocks=4, spatial_scale=(scale, scale))], **grid)
    _, contexts, targets = collate(range(len(x)))
    return x, [m.to(x.device) for m in contexts], [m.to(x.device) for m in targets]
