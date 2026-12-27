"""Offline CPU smoke test. The random images only verify the workflow."""
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from pyjepa import Experiment


def main():
    images = torch.randn(4, 3, 32, 32)
    run = Experiment(img_size=32, patch_size=8)
    print(run.summary())
    with TemporaryDirectory() as folder:
        state = run.fit(images, epochs=1, batch_size=2, output_dir=folder, device="cpu")
        path = Path(folder) / "image.pt"
        run.save(path)
        restored = Experiment.load(path)
        features = restored.predict(images, normalize=True)
        print("Steps:", state.step, "Embeddings:", features.shape)


if __name__ == "__main__":
    main()
