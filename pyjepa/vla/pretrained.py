"""Optional local policy runtimes. Load only explicitly trusted model directories."""

import json
from pathlib import Path

import numpy as np
import torch


def _rgb(image):
    frame = np.asarray(image)
    if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8:
        raise ValueError("Provide a nonempty HWC uint8 RGB frame")
    return frame.copy()


def _instruction(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide a task instruction")
    return text.strip()


def _check(path, kind, trust_code):
    if not trust_code:
        raise ValueError(
            "Only load a reviewed local checkpoint. Pass trust_code=True to allow its Python code."
        )
    root = Path(path).resolve(strict=True)
    config = json.loads((root / "config.json").read_text(encoding="utf8"))
    if config.get("model_type", config.get("type")) != kind:
        raise ValueError(f"Expected a {kind} checkpoint")
    return root, config


class OpenVLA:
    """OpenVLA action inference on a local snapshot in the OpenVLA environment."""

    def __init__(self, path, *, device="cpu", unnorm_key="bridge_orig", trust_code=False):
        root, config = _check(path, "openvla", trust_code)
        if unnorm_key not in config["norm_stats"]:
            raise ValueError("Unknown action normalization. Choose a dataset in config.json norm_stats.")
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device = torch.device(device)
        self.unnorm_key = unnorm_key
        self.dtype = torch.float16 if self.device.type == "mps" else torch.bfloat16
        settings = {"local_files_only": True, "trust_remote_code": True}
        self.processor = AutoProcessor.from_pretrained(str(root), **settings)
        self.model = (
            AutoModelForVision2Seq.from_pretrained(
                str(root),
                **settings,
                use_safetensors=True,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def predict(self, image, instruction):
        from PIL import Image

        prompt = f"In: What action should the robot take to {_instruction(instruction)}?\nOut:"
        inputs = self.processor(prompt, Image.fromarray(_rgb(image)))
        inputs = {
            k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        result = self.model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        action = np.asarray(result, dtype=np.float32)
        if action.shape != (self.model.get_action_dim(self.unnorm_key),) or not np.isfinite(action).all():
            raise RuntimeError("Invalid action returned by OpenVLA")
        return action


class FineARTVLA:
    """One independent low-level action chunk from a local LeRobot FineART snapshot."""

    def __init__(self, path, *, device="cpu", trust_code=False):
        root, settings = _check(path, "fineart_vla", trust_code)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.fineart_vla.modeling_fineart_vla import FineARTVLAPolicy

        self.cameras = {
            k: tuple(v["shape"]) for k, v in settings["input_features"].items() if v["type"] == "VISUAL"
        }
        self.state_shape = tuple(settings["input_features"]["observation.state"]["shape"])
        self.action_dim = settings["output_features"]["action"]["shape"][0]
        cfg = PreTrainedConfig.from_pretrained(str(root))
        cfg.device = device
        cfg.compile_model = False
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=str(root),
            preprocessor_overrides={"device_processor": {"device": device}},
            trust_remote_code=True,
        )
        self.model = FineARTVLAPolicy.from_pretrained(
            str(root), config=cfg, strict=True, local_files_only=True
        ).eval()

    @torch.inference_mode()
    def predict(self, images, instruction, *, state):
        if set(images) != set(self.cameras):
            raise ValueError(f"Expected camera keys {sorted(self.cameras)}")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != self.state_shape or not np.isfinite(state).all():
            raise ValueError(f"Expected finite state of shape {self.state_shape}")
        obs = {"observation.state": torch.from_numpy(state.copy()), "task": _instruction(instruction)}
        for name, shape in self.cameras.items():
            frame = torch.from_numpy(_rgb(images[name])).permute(2, 0, 1)
            if tuple(frame.shape) != shape:
                raise ValueError(f"Expected {name} with CHW dimensions {shape}")
            obs[name] = frame.float() / 255.0
        self.model.reset()
        self.pre.reset()
        self.post.reset()
        chunk = self.model.predict_action_chunk(self.pre(obs))
        action = self.post(chunk[0]).detach().float().cpu().numpy()
        if (
            action.ndim != 2
            or not len(action)
            or action.shape[1] != self.action_dim
            or not np.isfinite(action).all()
        ):
            raise RuntimeError("Invalid action chunk returned by FineART-VLA")
        return action
