"""Vision-language-action policies. No dependency on JEPA training or robot drivers."""

import numpy as np
import torch
from torch import nn


class CommandPolicy(nn.Module):
    """Imitate continuous actions for a fixed vocabulary of task instructions.

    Ordered word embeddings modulate shared visual features before action prediction.
    Inputs are BCHW uint8 or floating point RGB in [0, 1].
    """

    def __init__(self, instructions, action_dim):
        super().__init__()
        self.instructions = tuple(instructions)
        if (
            isinstance(instructions, str)
            or not self.instructions
            or not all(isinstance(s, str) and s.strip() for s in self.instructions)
            or len(set(self.instructions)) != len(self.instructions)
        ):
            raise ValueError("Supply distinct nonempty instruction strings")
        if not isinstance(action_dim, int) or action_dim < 1:
            raise ValueError("Use a positive action dimension")
        self.action_dim = action_dim
        self.pool = nn.AdaptiveAvgPool2d(12)
        self.register_buffer("center", torch.full((1, 3, 12, 12), 0.5))
        self.vision = nn.Sequential(nn.Flatten(), nn.Linear(432, 64), nn.ReLU())
        phrases = [s.casefold().split() for s in self.instructions]
        words = sorted({token for phrase in phrases for token in phrase})
        if len({tuple(phrase) for phrase in phrases}) != len(phrases):
            raise ValueError("Instructions must differ after lowercasing and splitting")
        ids = {word: i + 1 for i, word in enumerate(words)}
        width = max(map(len, phrases))
        self.register_buffer(
            "tokens",
            torch.tensor([[ids[w] for w in phrase] + [0] * (width - len(phrase)) for phrase in phrases]),
        )
        self.language = nn.Sequential(
            nn.Embedding(len(words) + 1, 8, padding_idx=0), nn.Flatten(), nn.Linear(width * 8, 128)
        )
        self.head = nn.Linear(64, action_dim)

    def forward(self, images, commands, *, toward=None, strength=0.0):
        if (
            images.ndim != 4
            or images.shape[1] != 3
            or len(images) != len(commands)
            or isinstance(commands, str)
        ):
            raise ValueError("Supply one instruction per BCHW RGB image")
        if images.dtype == torch.uint8:
            images = images.float() / 255
        elif not images.is_floating_point() or not ((images >= 0) & (images <= 1)).all():
            raise ValueError("Expected uint8 or float RGB in [0,1]")
        indices = [self.instructions.index(c) for c in commands]
        features = self.vision(self.pool(images.to(dtype=self.head.weight.dtype)) - self.center)
        if not 0 <= strength <= 1 or (strength and toward is None):
            raise ValueError("Supply a target instruction and strength in [0, 1]")
        conditioning = self.language(self.tokens[indices])
        if toward is not None:
            target = self.instructions.index(toward)
            conditioning = torch.lerp(conditioning, self.language(self.tokens[[target]]), strength)
        scale, bias = conditioning.chunk(2, dim=-1)
        return self.head(features * (1 + scale) + bias)

    @torch.inference_mode()
    def predict(self, image, instruction, *, toward=None, strength=0.0):
        """Single HWC RGB image to a vector. No hardware commands are sent."""
        x = torch.as_tensor(np.asarray(image).copy(), device=self.head.weight.device)
        if x.ndim != 3:
            raise ValueError("Expected one HWC image")
        return (
            self(x.permute(2, 0, 1)[None], [instruction], toward=toward, strength=strength)[0]
            .float()
            .cpu()
            .numpy()
        )


async def remote_action(url, images, instruction, *, state=None, timeout=30.0):
    """One independent vla-eval episode for a trusted external policy server."""
    import asyncio

    try:
        from vla_eval.connection import Connection
    except ImportError as exc:
        raise ImportError('Use Python 3.11+ and install "pyjepa[vla]"') from exc
    if not images or not instruction.strip() or not 0 < timeout < np.inf:
        raise ValueError("Supply cameras, an instruction and a positive finite timeout")
    obs = {"images": {}, "task_description": instruction}
    for name, image in images.items():
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Use HWC uint8 RGB images")
        obs["images"][name] = np.ascontiguousarray(frame)
    if state is not None:
        obs["state"] = np.asarray(state, dtype=np.float32)
        if obs["state"].ndim != 1 or not np.isfinite(obs["state"]).all():
            raise ValueError("Expected a finite state vector")

    async def exchange():
        client = Connection(url, timeout=timeout, max_retries=1)
        try:
            await client.connect()
            await client.start_episode({"task_description": instruction})
            result = await client.act(obs)
            await client.end_episode({})
            return result
        finally:
            await client.close()

    reply = await asyncio.wait_for(exchange(), timeout)
    action = np.asarray(reply["actions"], dtype=np.float32)
    if action.ndim not in (1, 2) or not action.size or not np.isfinite(action).all():
        raise ValueError("Expected finite actions from the remote policy")
    return action
