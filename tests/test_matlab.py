import numpy as np
import pytest
import torch

import pyjepa as pj


def test_mat(tmp_path):
    scipy = pytest.importorskip("scipy.io")
    data = dict(
        x=np.arange(30, dtype=np.float32).reshape(2, 3, 5),
        ep_idx=np.arange(10, dtype=np.int32),
        valid=np.array([False, True]),
        n=np.array(5.0),
    )
    path = tmp_path / "test.mat"
    pj.io.save_mat(path, data)
    assert scipy.loadmat(path)["ep_idx"][0, 0] == 1
    out = pj.io.load_mat(path)
    for k, v in data.items():
        np.testing.assert_array_equal(v, out[k], strict=True)


def test_matlab_onnx(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    m = pj.JEPA(
        "lewm", encoder="vit_micro", patch_size=8, img_size=32, action_dim=2, pred_depth=1
    ).model.eval()
    enc, pred, script = pj.io.to_matlab(m, tmp_path / "model.onnx")
    assert "importNetworkFromONNX" in script.read_text()

    def evaluate(path, **args):
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
            None, {k: v.numpy() for k, v in args.items()}
        )[0]

    x = torch.rand(1, 3, 32, 32)
    z = torch.rand(1, 3, 96)
    a = torch.rand(1, 3, 2)
    with torch.no_grad():
        np.testing.assert_allclose(evaluate(enc, pixels=x), m.encode(x)[:, 0].numpy(), atol=1e-4)
        np.testing.assert_allclose(
            evaluate(pred, states=z, actions=a), m.predict(z, m.action_encoder(a))[:, -1].numpy(), atol=1e-4
        )


def test_control_exchange(tmp_path):
    io = pytest.importorskip("scipy.io")
    from pyjepa.robo import LinearPlant

    path = tmp_path / "plant.mat"
    io.savemat(path, {"A": [[0, 1], [0, 0]], "B": [[0], [1]], "C": [[1, 0]], "D": [[0.25]], "Ts": 0})
    plant = LinearPlant.from_mat(path, dt=0.1)
    controls = np.ones((10, 1))
    trace = plant.simulate(controls)
    np.testing.assert_allclose(trace["output"][:, 0], 0.5 * trace["time"] ** 2 + 0.25)
    np.testing.assert_allclose(trace["final_state"], [0.5, 1.0])
    k = plant.lqr(np.eye(2), np.eye(1))
    assert np.abs(np.linalg.eigvals(plant.A - plant.B @ k)).max() < 1
    x = plant.simulate(np.zeros((100, 1)), initial=[1.0, 0.0], gain=k)
    assert np.linalg.norm(x["final_state"]) < 0.01
    pj.io.save_mat(path, {"A": plant.A, "B": plant.B, "C": plant.C, "D": plant.D, "Ts": plant.dt})
    np.testing.assert_allclose(LinearPlant.from_mat(path).simulate(controls)["state"], trace["state"])
    with pytest.raises(ValueError):
        LinearPlant.from_mat(path, dt=0.2)
    with pytest.raises(ValueError):
        plant.lqr(np.eye(2), [[-1.0]])
