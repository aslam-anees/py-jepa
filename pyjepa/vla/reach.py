"""Closed-loop imitation learning experiment on the PyJEPA rooms simulator."""

import numpy as np
import torch

from ..sim.worlds import Rooms
from . import CommandPolicy

COMMANDS = ("Move to the upper shelf", "Move to the lower shelf")
GOALS = np.array([[-0.5, 0.6], [-0.5, -0.6]])


def train(*, seed=7, epochs=16):
    """Fit a visual position controller from paired demonstrations at rest."""
    if not 1 <= epochs <= 100:
        raise ValueError("Use 1 to 100 epochs")
    rng = np.random.default_rng(seed)
    state = np.zeros((512, 4))
    state[:, :2] = rng.uniform([-0.85, -0.85], [-0.2, 0.85], (len(state), 2))
    images = torch.from_numpy(Rooms().render(state, 32))
    target = torch.tensor(np.clip((GOALS[None] - state[:, None, :2]) * 2, -1, 1), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = CommandPolicy(COMMANDS, 2)
    policy.center.copy_(policy.pool(images.float() / 255).mean(0, keepdim=True))
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    history = []
    for _ in range(epochs):
        losses = []
        for idx in rng.permutation(len(images)).reshape(-1, 64):
            predictions = policy(images[idx].repeat_interleave(2, 0), COMMANDS * len(idx))
            loss = (predictions - target[idx].flatten(0, 1)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
    return policy.eval(), history


def rollout(policy, instruction, *, start=(-0.65, 0.1), steps=45, toward=None, strength=0.0):
    """Run a new closed-loop trial. Actions are clipped to the simulated limits."""
    world = Rooms()
    goal = GOALS[COMMANDS.index(instruction)]
    s = np.array([[*start, 0.0, 0.0]])
    states, actions, images = [s[0]], [], []
    options = {"toward": toward, "strength": strength} if toward is not None or strength else {}
    for _ in range(steps):
        frame = world.render(s, 32)[0].transpose(1, 2, 0)
        images.append(frame)
        action = np.clip(policy.predict(frame, instruction, **options), -1, 1)
        s = world.step(s, action[None])
        actions.append(action)
        states.append(s[0])
    images.append(world.render(s, 32)[0].transpose(1, 2, 0))
    return {
        "state": np.array(states),
        "action": np.array(actions),
        "pixels": np.stack(images),
        "goal": goal.copy(),
        "distance": np.linalg.norm(np.asarray(states)[:, :2] - goal, axis=1),
    }
