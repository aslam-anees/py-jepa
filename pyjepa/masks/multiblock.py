"""Block masks with uniform spatial coverage and no shared multiprocessing state."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch


class MultiBlock3DMaskCollator:
    """V-JEPA style mask collator. Returns ``(batch, masks_enc, masks_pred)``.

    Args:
        cfgs_mask: list of dicts with per-mask config:
            ``spatial_scale``: (min, max) of the predict block area fraction
            ``temporal_scale``: (min, max) of temporal block length fraction
            ``aspect_ratio``: (min, max) of spatial block aspect ratio
            ``num_blocks``: number of target blocks per sample
            ``max_temporal_keep`` (optional): cap context to first X*duration frames
            ``max_keep`` (optional): cap kept context tokens
        crop_size: spatial size of input crops in pixels.
        num_frames: temporal length in frames.
        patch_size: spatial patch size.
        tubelet_size: temporal patch size.
    """

    def __init__(
        self,
        cfgs_mask: Sequence[dict],
        crop_size: int | tuple[int, int] = 224,
        num_frames: int = 16,
        patch_size: int | tuple[int, int] = 16,
        tubelet_size: int = 2,
        separate_blocks: bool | None = None,
    ) -> None:
        # Older multi-configuration recipes expect one union per configuration.
        self.separate = len(cfgs_mask) == 1 if separate_blocks is None else separate_blocks
        self.mask_generators = [
            _Block3DGenerator(
                crop_size=crop_size,
                num_frames=num_frames,
                spatial_patch_size=patch_size if isinstance(patch_size, int) else patch_size[0],
                temporal_patch_size=tubelet_size,
                spatial_pred_mask_scale=m.get("spatial_scale", (0.15, 0.15)),
                temporal_pred_mask_scale=m.get("temporal_scale", (1.0, 1.0)),
                aspect_ratio=m.get("aspect_ratio", (0.75, 1.5)),
                npred=m.get("num_blocks", 1),
                max_context_frames_ratio=m.get("max_temporal_keep", 1.0),
                max_keep=m.get("max_keep"),
            )
            for m in cfgs_mask
        ]

    def step(self) -> None:
        for g in self.mask_generators:
            g.step()

    def __call__(self, batch: Iterable):
        batch_list = list(batch)
        batch_size = len(batch_list)
        collated = torch.utils.data.default_collate(batch_list)

        masks_enc, masks_pred = [], []
        for g in self.mask_generators:
            e, blocks = g(batch_size, self.separate)
            masks_enc.extend([e] * len(blocks))
            masks_pred.extend(blocks)
        return collated, masks_enc, masks_pred


class MultiBlockMaskCollator(MultiBlock3DMaskCollator):
    """2D image variant — just calls the 3D collator with ``num_frames=1``."""

    def __init__(
        self,
        cfgs_mask: Sequence[dict],
        crop_size: int = 224,
        patch_size: int = 16,
        separate_blocks: bool | None = None,
    ) -> None:
        super().__init__(
            cfgs_mask=cfgs_mask,
            crop_size=crop_size,
            num_frames=1,
            patch_size=patch_size,
            tubelet_size=1,
            separate_blocks=separate_blocks,
        )


class _Block3DGenerator:
    """Single-mask generator. Sampling is *block-size shared* across a batch step
    (via :meth:`step`) so that all samples in one iteration use the same
    rectangle size and the gather/scatter kernels stay shape-stable."""

    def __init__(
        self,
        *,
        crop_size: int | tuple[int, int],
        num_frames: int,
        spatial_patch_size: int,
        temporal_patch_size: int,
        spatial_pred_mask_scale: tuple[float, float],
        temporal_pred_mask_scale: tuple[float, float],
        aspect_ratio: tuple[float, float],
        npred: int,
        max_context_frames_ratio: float,
        max_keep: int | None,
    ) -> None:
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        self.crop_size = crop_size
        self.height = crop_size[0] // spatial_patch_size
        self.width = crop_size[1] // spatial_patch_size
        self.duration = max(1, num_frames // temporal_patch_size)
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.aspect_ratio = aspect_ratio
        self.spatial_pred_mask_scale = spatial_pred_mask_scale
        self.temporal_pred_mask_scale = temporal_pred_mask_scale
        self.npred = npred
        self.max_context_duration = max(1, int(self.duration * max_context_frames_ratio))
        self.max_keep = max_keep
        if self.height * self.width < 2 or npred < 1 or (max_keep is not None and max_keep < 1):
            raise ValueError("Need two spatial patches, positive num_blocks and max_keep")

    def step(self):
        """Compatibility hook. PyTorch seeds each worker's RNG."""

    def _sample_block_size(self):
        def draw(bounds):
            return torch.empty(()).uniform_(*bounds).item()

        t = max(1, min(self.duration, int(self.duration * draw(self.temporal_pred_mask_scale))))
        area = self.height * self.width * draw(self.spatial_pred_mask_scale)
        ratio = draw(self.aspect_ratio)
        h = max(1, min(self.height, round(math.sqrt(area * ratio))))
        w = max(1, min(self.width, round(math.sqrt(area / ratio))))
        if h == self.height and w == self.width:
            if w > 1:
                w -= 1
            else:
                h -= 1
        return t, h, w

    def __call__(self, batch_size, separate):
        t, h, w = self._sample_block_size()
        H, W = self.height, self.width
        total = self.duration * H * W
        offsets = torch.cartesian_prod(torch.arange(t), torch.arange(h), torch.arange(w))
        dt, dy, dx = offsets.unbind(-1)
        shape = (batch_size, self.npred, 1)
        times = torch.randint(self.duration - t + 1, shape) + dt
        # Circular spatial offsets give edge and central patches equal probability.
        rows = (torch.randint(H, shape) + dy) % H
        cols = (torch.randint(W, shape) + dx) % W
        blocks = ((times * H + rows) * W + cols).sort(-1).values

        def context(indices):
            keep = torch.ones(batch_size, total, dtype=torch.bool)
            keep[:, self.max_context_duration * H * W :] = False
            return keep.scatter_(1, indices.flatten(1), False)

        keep = context(blocks)
        empty = ~keep.any(1)
        if empty.any():
            # Preserve a nonempty context even on a tiny, densely masked grid.
            blocks[empty] = blocks[empty, :1].expand(-1, self.npred, -1)
            keep = context(blocks)

        def sample(mask, limit=None):
            count = int(mask.sum(1).min())
            if limit is not None:
                count = min(count, limit)
            scores = torch.rand(mask.shape).masked_fill_(~mask, -1)
            return scores.topk(count).indices.sort(1).values

        return sample(keep, self.max_keep), list(blocks.unbind(1)) if separate else [sample(~keep)]
