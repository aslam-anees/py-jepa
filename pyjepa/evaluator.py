"""Evaluator — standardized downstream benchmarking for self-supervised models.

The original I-JEPA / V-JEPA papers benchmark with linear probe + kNN on
ImageNet. We provide the same protocols, factored out so they work on any
encoder you can give us.

Usage::

    eval = pyjepa.Evaluator(encoder)
    results = eval.linear_probe(train_loader, val_loader, num_classes=10)
    print(results)   # {"top1": 0.84, "top5": 0.97, ...}
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device.backend import get_device, to_device
from .utils.logging import get_logger

logger = get_logger()


@dataclass
class EvalResult:
    metric: str
    value: float
    details: dict
    elapsed_s: float = 0.0

    def __str__(self) -> str:
        return f"{self.metric}={self.value:.4f}"


class Evaluator:
    """Run linear-probe, kNN, and retrieval evals on a frozen encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        device: Optional[str] = None,
        pool: str = "mean",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = get_device(device)
        self.encoder = encoder.to(self.device).eval()
        self.pool = pool
        self.dtype = dtype

    # ── Feature extraction ──────────────────────────────────────────────

    @torch.no_grad()
    def _embed(self, loader: Iterable) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract features + labels for an entire loader."""
        feats, labels = [], []
        for batch in loader:
            x, y = batch[0], batch[1] if len(batch) > 1 else None
            x = to_device(x, self.device).to(self.dtype)
            out = self.encoder(x)
            if out.ndim == 3:
                if self.pool == "mean":
                    out = out.mean(dim=1)
                elif self.pool == "cls":
                    out = out[:, 0]
            feats.append(out.cpu().float())
            if y is not None:
                labels.append(torch.as_tensor(y).cpu())
        feats_t = torch.cat(feats, dim=0)
        labels_t = torch.cat(labels, dim=0) if labels else torch.empty(0)
        return feats_t, labels_t

    # ── Linear probe ────────────────────────────────────────────────────

    def linear_probe(
        self,
        train_loader: Iterable,
        val_loader: Iterable,
        num_classes: int,
        epochs: int = 20,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 256,
    ) -> EvalResult:
        """Train a linear classifier on frozen features. Returns top-1 accuracy."""
        t0 = time.time()
        train_x, train_y = self._embed(train_loader)
        val_x, val_y = self._embed(val_loader)

        in_dim = train_x.shape[1]
        head = nn.Linear(in_dim, num_classes).to(self.device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        train_x = train_x.to(self.device)
        train_y = train_y.long().to(self.device)
        val_x = val_x.to(self.device)
        val_y = val_y.long().to(self.device)

        for epoch in range(epochs):
            head.train()
            perm = torch.randperm(train_x.size(0))
            for i in range(0, train_x.size(0), batch_size):
                idx = perm[i : i + batch_size]
                logits = head(train_x[idx])
                loss = loss_fn(logits, train_y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        head.eval()
        with torch.no_grad():
            logits = head(val_x)
            top1 = (logits.argmax(dim=-1) == val_y).float().mean().item()
            top5 = self._topk_accuracy(logits, val_y, k=5)

        elapsed = time.time() - t0
        return EvalResult(
            metric="linear_probe_top1",
            value=top1,
            details={"top5": top5, "num_classes": num_classes, "feature_dim": in_dim},
            elapsed_s=elapsed,
        )

    # ── kNN ─────────────────────────────────────────────────────────────

    def knn(
        self,
        train_loader: Iterable,
        val_loader: Iterable,
        k: int = 20,
        temperature: float = 0.07,
        chunk_size: int = 512,
    ) -> EvalResult:
        """Weighted kNN classifier on frozen features (DINO protocol)."""
        t0 = time.time()
        train_x, train_y = self._embed(train_loader)
        val_x, val_y = self._embed(val_loader)

        # L2-normalize
        train_x = F.normalize(train_x, dim=1)
        val_x = F.normalize(val_x, dim=1)

        if min(k, chunk_size, temperature) <= 0 or len(train_y) != len(train_x) or len(val_y) != len(val_x):
            raise ValueError("kNN requires labeled samples and positive k, chunk_size and temperature")
        k = min(k, len(train_x))
        num_classes = int(train_y.max()) + 1
        predictions = []
        for query in val_x.split(chunk_size):
            scores, indices = (query @ train_x.T).topk(k, dim=1)
            votes = scores.new_zeros(len(query), num_classes)
            votes.scatter_add_(1, train_y[indices].long(), (scores / temperature).softmax(1))
            predictions.append(votes.argmax(1))
        pred = torch.cat(predictions)
        top1 = (pred == val_y).float().mean().item()

        elapsed = time.time() - t0
        return EvalResult(
            metric=f"knn_{k}_top1",
            value=top1,
            details={"k": k, "temperature": temperature},
            elapsed_s=elapsed,
        )

    # ── Retrieval (R@1, R@5, R@10) ──────────────────────────────────────

    def retrieval(self, loader: Iterable) -> EvalResult:
        """Symmetric retrieval — features should cluster by label."""
        t0 = time.time()
        feats, labels = self._embed(loader)
        feats = F.normalize(feats, dim=1)
        sim = feats @ feats.T
        sim.fill_diagonal_(-1.0)
        topk = sim.topk(min(10, len(sim) - 1), dim=1).indices
        topk_labels = labels[topk]
        true = labels.unsqueeze(1)
        r1 = (topk_labels[:, :1] == true).any(dim=1).float().mean().item()
        r5 = (topk_labels[:, :5] == true).any(dim=1).float().mean().item()
        r10 = (topk_labels[:, :10] == true).any(dim=1).float().mean().item()
        return EvalResult(
            metric="retrieval_R@1",
            value=r1,
            details={"R@5": r5, "R@10": r10},
            elapsed_s=time.time() - t0,
        )

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _topk_accuracy(logits: torch.Tensor, target: torch.Tensor, k: int = 5) -> float:
        if logits.size(1) < k:
            k = logits.size(1)
        _, pred = logits.topk(k, dim=-1)
        return (pred == target.unsqueeze(-1)).any(dim=-1).float().mean().item()
