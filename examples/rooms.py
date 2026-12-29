"""Run a seeded CPU experiment. Keep the readout and planning probes separate from training."""

import torch

import pyjepa as pj


def main():
    torch.manual_seed(17)
    torch.set_num_threads(4)
    env = pj.sim.make("rooms", size=32)
    data = pj.sim.collect(env, episodes=500, seed=17)
    model = pj.JEPA("lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2)
    model.fit(data, device="cpu", epochs=18, batch_size=32, output_dir="runs/rooms", progress=False)
    model.save("rooms.pt")
    print(pj.sim.evaluate(env, model, seed=17, episodes=10, horizon=12, samples=80, iters=3))


if __name__ == "__main__":
    main()
