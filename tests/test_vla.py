import numpy as np
import pytest
import torch

from pyjepa.vla import CommandPolicy, remote_action
from pyjepa.vla.reach import COMMANDS, rollout, train


def test_imitation():
    rng = torch.random.get_rng_state()
    policy, history = train()
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert history[-1] < history[0]
    first, second = [rollout(policy, c) for c in COMMANDS]
    assert np.array_equal(first["pixels"][0], second["pixels"][0])
    assert first["action"][0, 1] > 0 > second["action"][0, 1]
    assert max(first["distance"][-1], second["distance"][-1]) < 0.1
    with pytest.raises(ValueError):
        policy.predict(first["pixels"][0], "unknown")
    restored = CommandPolicy(COMMANDS, 2)
    restored.load_state_dict(policy.state_dict())
    np.testing.assert_allclose(
        restored.predict(first["pixels"][0], COMMANDS[0]), policy.predict(first["pixels"][0], COMMANDS[0])
    )


def test_vla_eval():
    pytest.importorskip("vla_eval")
    import anyio
    from vla_eval.model_servers.serve import serve_async

    from pyjepa.vla.serve import policy_server

    policy, _ = train()

    async def run():
        async with anyio.create_task_group() as group:
            port = await group.start(serve_async, policy_server(policy), "127.0.0.1", 0)
            frame = rollout(policy, COMMANDS[0])["pixels"][0]
            action = await remote_action(f"ws://127.0.0.1:{port}", {"front": frame}, COMMANDS[0], timeout=5)
            np.testing.assert_allclose(action, policy.predict(frame, COMMANDS[0]))
            group.cancel_scope.cancel()

    anyio.run(run)


def test_paired_instruction_steering():
    policy, _ = train(epochs=2)
    weights = {k: v.clone() for k, v in policy.state_dict().items()}
    source, target = COMMANDS
    baseline = rollout(policy, source)
    for w, instruction in [(0.0, source), (1.0, target)]:
        run = rollout(policy, source, toward=target, strength=w)
        np.testing.assert_allclose(run["action"], rollout(policy, instruction)["action"], atol=1e-6)
        np.testing.assert_array_equal(run["goal"], baseline["goal"])
    mid = rollout(policy, source, toward=target, strength=0.5)
    assert not np.array_equal(mid["action"], baseline["action"])
    assert all(torch.equal(weights[k], v) for k, v in policy.state_dict().items())
    with pytest.raises(ValueError):
        rollout(policy, source, toward=target, strength=1.1)
