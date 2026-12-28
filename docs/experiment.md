# From RGB tensors to embeddings

Use `Experiment` for image or video datasets that fit in memory. From a checkout,
run `python -m pip install -e .` and then `python examples/experiment.py`.
The example runs two CPU training steps, exports the model and checks inference
without downloads. Random pixels exercise the code path. Train on real data
before evaluating representation quality.

## Choose a starting point

| Goal | API |
| --- | --- |
| Start small on images | `Experiment(img_size=32, patch_size=8)` |
| Learn temporal features | `Experiment("vjepa", img_size=64, patch_size=8, num_frames=8)` |
| Explore larger backbones | `pyjepa.available_encoders()` and the constructor's encoder argument |
| Stream data or design masks | `run.model` with the original [training API](../README.md) |
| Learn action-conditioned dynamics | `pyjepa.build_lewm` and `pyjepa.train_lewm` |

## Video example

```python
import torch
from pyjepa import Experiment

clips = torch.randn(4, 3, 8, 64, 64)
run = Experiment("vjepa", img_size=64, patch_size=8, num_frames=8)
print(run.summary())
state = run.fit(clips, batch_size=2, mask_ratio=0.6, output_dir="runs/video", device="cpu")
vectors = run.predict(clips, normalize=True)
tokens = run.predict(clips, pooling="none")
run.save("video.pt")
restored = Experiment.load("video.pt")
torch.testing.assert_close(restored.predict(clips, normalize=True), vectors)
```

- Supply normalized float32 RGB tensors shaped N × 3 × H × W or N × 3 × T × H × W.
  For channels-last video, use `clips.permute(0, 4, 1, 2, 3)`. Use the same
  normalization at training and inference. Resize to square images first.
- Choose at least two patches per side. Frame count must divide evenly into
  tubelets (default length 2). Masking samples random patches across the grid.
- `fit` shuffles samples, builds masks and returns TrainState. By default each call builds a
  fresh optimizer. Use `resume=True` to restore the last checkpoint. Use separate output directories for
  independent runs. Reduce batch size first if accelerator memory is tight.
- `predict` uses the encoder's device, restores its mode and returns CPU tensors
  in input order. Mean or max pooling yields N × D. No pooling yields N × tokens × D.
  For cosine search use normalized pooled embeddings.
- `save` exports architecture and weights. `load` restores them on CPU.
  Optimizer state and preprocessing are outside this export. Register any custom
  encoder before loading. Use only trusted files.
- For custom losses, optimizer groups or fine-tuning, access `run.model` directly.
  It is a regular PyTorch module with an encoder and predictor.
