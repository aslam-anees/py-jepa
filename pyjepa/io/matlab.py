"""MAT-file exchange and separate ONNX networks for LeWM."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch


def _scipy():
    try:
        from scipy import io
    except ImportError as e:
        raise ImportError('Install with pip install "pyjepa[matlab]"') from e
    return io


def save_mat(path, data, *, indices=("ep_idx", "episode_idx", "step_idx")):
    """Write numeric arrays in MATLAB column order. Convert named indices to one-based."""
    values = {}
    schema = {}
    for key, a in data.items():
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,62}", key) or key == "pyjepaSchema":
            raise ValueError(f"Invalid MATLAB variable name {key!r}")
        x = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        if x.dtype.kind not in "biufc" or x.dtype.itemsize > 16:
            raise TypeError("Expected numeric arrays")
        schema[key] = [list(x.shape), x.dtype.str, key in indices]
        if key in indices:
            if x.dtype.kind not in "iu" or (x == np.iinfo(x.dtype).max).any():
                raise ValueError("Indices must allow adding one")
            x = x + 1
        values[key] = np.asfortranarray(x)
    values["pyjepaSchema"] = json.dumps(schema)
    _scipy().savemat(path, values, oned_as="column", do_compression=True)


def load_mat(path, *, indices=("ep_idx", "episode_idx", "step_idx")):
    """Load numeric arrays. External MATLAB files retain their explicit dimensions."""
    try:
        values = _scipy().loadmat(path)
    except NotImplementedError as e:
        raise ValueError("MATLAB v7.3 uses HDF5. Use h5py or resave with -v7.") from e
    meta = values.pop("pyjepaSchema", None)
    schema = json.loads(meta.item()) if meta is not None else {}
    result = {}
    for key, x in values.items():
        if key.startswith("__") or x.dtype.kind not in "biufc":
            continue
        if key in schema:
            shape, dtype, index = schema[key]
            if not re.fullmatch(r"[<>=|][biufc](1|2|4|8|16)", dtype):
                raise ValueError("Invalid MAT type")
            x = x.reshape(shape).astype(dtype)
        else:
            index = key in indices
        result[key] = x - 1 if index else x
    return result


class _Encoder(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixels):
        return self.net.encode(pixels)[:, 0]


class _Transition(_Encoder):
    def forward(self, states, actions):
        return self.net.predict(states, self.net.action_encoder(actions))[:, -1]


def to_matlab(model, path):
    """Export LeWM's single-image embedding and history-to-next-state networks."""
    from ..models import LeWM

    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError as e:
        raise ImportError('Install with pip install "pyjepa[export]"') from e
    net = getattr(model, "model", model)
    if not isinstance(net, LeWM):
        raise TypeError("to_matlab requires a LeWM model")
    if net.num_cameras != 1 or net.joint_dim:
        raise ValueError("MATLAB export currently requires a single RGB camera without joint inputs")
    net = deepcopy(net).cpu().float().eval()
    config = net.get_config()
    size = config["encoder_kwargs"].get("img_size") if config.get("encoder_kwargs") else None
    size = size or config["img_size"]
    h = net.history_size
    pixels = torch.zeros(1, 3, size, size)
    encoder = _Encoder(net)
    states = encoder(pixels).detach()[:, None].repeat(1, h, 1)
    actions = torch.zeros(1, h, config["action_dim"])
    path = Path(path).with_suffix(".onnx")
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = path.with_name(path.stem + "_predictor.onnx")
    for module, inputs, names, dest in [
        (encoder, (pixels,), ["pixels"], path),
        (_Transition(net), (states, actions), ["states", "actions"], pred),
    ]:
        torch.onnx.export(
            module.eval(),
            inputs,
            str(dest),
            opset_version=18,
            input_names=names,
            output_names=["embedding"],
            dynamo=True,
            external_data=False,
        )
    example = path.with_suffix(".m")
    lines = ['folder = fileparts(mfilename("fullpath"));']
    for key, file in [("encoder", path), ("predictor", pred)]:
        name = file.name.replace("'", "''")
        lines.append(f"{key} = importNetworkFromONNX(fullfile(folder, '{name}'));")
    example.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path, pred, example
