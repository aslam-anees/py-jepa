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

import time
from typing import List, Optional, Union

import torch

from ._version import __version__
from .device.backend import device_info, get_device
from .utils.logging import get_logger

logger = get_logger()


def _require_fastapi():
    try:
        import uvicorn
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel

        return FastAPI, HTTPException, BaseModel, uvicorn
    except ImportError as e:
        raise ImportError(
            "FastAPI / uvicorn / pydantic not installed. Run:\n    pip install fastapi uvicorn pydantic"
        ) from e


def build_app(
    model_id: str, device: Optional[str] = None, pool: str = "mean", max_bytes: int = 8 * 1024 * 1024
):
    """Build a FastAPI app serving the given hub model id."""
    FastAPI, HTTPException, BaseModel, _ = _require_fastapi()

    from .hub import from_pretrained
    from .pipelines import pipeline

    dev = get_device(device)
    model = from_pretrained(model_id)
    family = getattr(model, "_pyjepa_family", None)

    task = "feature-extraction"
    if family == "vjepa":
        task = "video-embedding"
    pipe = pipeline(task, model=model, device=dev)
    di = device_info(dev)

    app = FastAPI(
        title=f"pyjepa serve — {model_id}",
        description="Self-hosted JEPA inference server",
        version=__version__,
    )

    from starlette.responses import JSONResponse

    @app.middleware("http")
    async def limit_size(request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length")
            if not length or not length.isdigit():
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            if int(length) > max_bytes:
                return JSONResponse({"detail": "Input exceeds request size limit"}, status_code=413)
        return await call_next(request)

    Image = List[List[List[float]]]
    Clip = List[Image]

    class EmbedRequest(BaseModel):
        input: Union[Image, Clip]

    class BatchEmbedRequest(BaseModel):
        inputs: Union[List[Image], List[Clip]]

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
    host: str = "127.0.0.1",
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
