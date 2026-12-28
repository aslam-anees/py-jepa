"""FastAPI inference server.

A minimal REST server suitable for production behind a reverse proxy.

Run::

    pyjepa serve --model ijepa-vit-tiny --port 8000

Endpoints:
    GET  /health      -> {"status": "ok", "model": ..., "device": ...}
    GET  /info        -> device + model metadata
    POST /embed       -> {"input": [...]}  body, returns {"embedding": [...]}
    POST /embed/batch -> {"inputs": [[...], ...]}, returns batch of embeddings
"""

from __future__ import annotations

import base64
import io
import time
from typing import Any, List, Optional

import torch

from .device.backend import device_info, get_device
from .utils.logging import get_logger

logger = get_logger()


def _require_fastapi():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
        import uvicorn
        return FastAPI, HTTPException, BaseModel, uvicorn
    except ImportError as e:
        raise ImportError(
            "FastAPI / uvicorn / pydantic not installed. Run:\n"
            "    pip install fastapi uvicorn pydantic"
        ) from e


def build_app(model_id: str, device: Optional[str] = None, pool: str = "mean"):
    """Build a FastAPI app serving the given hub model id."""
    FastAPI, HTTPException, BaseModel, _ = _require_fastapi()

    from .hub import from_pretrained, hub_info
    from .pipelines import pipeline

    dev = get_device(device)
    info = hub_info(model_id)
    model = from_pretrained(model_id)
    family = getattr(model, "_pyjepa_family", info.get("family"))

    task = "feature-extraction"
    if family == "vjepa":
        task = "video-embedding"
    pipe = pipeline(task, model=model, device=dev)
    di = device_info(dev)

    app = FastAPI(
        title=f"pyjepa serve — {model_id}",
        description="Self-hosted JEPA inference server",
        version="0.1.0",
    )

    class EmbedRequest(BaseModel):
        input: List[List[List[float]]] | List[List[List[List[float]]]]   # CHW or BCHW

    class BatchEmbedRequest(BaseModel):
        inputs: List[List[List[List[float]]]]   # list of CHW images

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_id, "device": str(dev)}

    @app.get("/info")
    def info_endpoint():
        return {
            "model_id": model_id,
            "family": family,
            "task": task,
            "device": {
                "backend": di.backend,
                "name": di.name,
                "total_memory_mb": di.total_memory_mb,
                "supports_bf16": di.supports_bf16,
            },
            "torch_version": di.torch_version,
        }

    @app.post("/embed")
    def embed(req: EmbedRequest):
        t0 = time.time()
        try:
            x = torch.tensor(req.input)
            out = pipe(x, pool=pool) if task == "feature-extraction" else pipe(x)
            elapsed = (time.time() - t0) * 1000
            return {
                "embedding": out.flatten().tolist(),
                "shape": list(out.shape),
                "latency_ms": round(elapsed, 2),
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/embed/batch")
    def embed_batch(req: BatchEmbedRequest):
        t0 = time.time()
        try:
            x = torch.tensor(req.inputs)
            out = pipe(x, pool=pool) if task == "feature-extraction" else pipe(x)
            elapsed = (time.time() - t0) * 1000
            return {
                "embeddings": out.tolist(),
                "shape": list(out.shape),
                "latency_ms": round(elapsed, 2),
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    return app


def serve(
    model_id: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    device: Optional[str] = None,
    workers: int = 1,
    log_level: str = "info",
) -> None:
    """Launch the inference server."""
    _, _, _, uvicorn = _require_fastapi()
    app = build_app(model_id, device=device)
    logger.info(f"serving {model_id} on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, workers=workers, log_level=log_level)
