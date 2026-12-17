"""Parity with the original sensor across motion and a partial reset."""

import os
import pytest
import torch as t
from experiments.creator_eye import CreatorCamera, retina


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stream(device):
    repo = os.getenv("CREATOR_REPO")
    if not repo or (device == "cuda" and not t.cuda.is_available()):
        pytest.skip("requires CREATOR_REPO and selected device")
    camera = CreatorCamera(repo, 2, 192, 192, device)
    original = retina(repo)(2, 192, 192, device=device)
    original.attend = False
    rng = t.Generator().manual_seed(712)
    for i in range(8):
        if i == 4:
            camera.reset([0])
            original.reset(t.tensor([0], device=device))
        frame = t.randint(256, camera.shape, dtype=t.uint8, generator=rng)
        actual = camera(frame)
        assert actual.shape == (2, 27, 16, 16)
        assert t.equal(actual, original.look(frame.to(device).float()))
        assert t.equal(camera.sensor.cx, original.cx)
        assert t.equal(camera.sensor.cy, original.cy)
    with pytest.raises(ValueError):
        camera(frame.float())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_newborn(device):
    repo = os.getenv("CREATOR_REPO")
    if not repo or (device == "cuda" and not t.cuda.is_available()):
        pytest.skip("requires CREATOR_REPO and selected device")
    camera = CreatorCamera(repo, 2, 192, 192, device, newborn=True)
    eye = camera.sensor
    frames = t.zeros(camera.shape, dtype=t.uint8)
    with pytest.raises(ValueError):
        camera(frames)
    camera(frames, seconds=0.0)
    frames[0, 40:152, 112:192] = 255
    camera(frames, seconds=0.1)
    assert eye.cx[0] > 0.5 and eye.cx[1] == 0.5
    pos = eye.cx.clone()
    frames[0, 40:152, 0:80] = 255
    camera(frames, seconds=0.2)
    assert t.equal(eye.cx, pos)
    before = t.rand(1, 96, 96, generator=t.Generator().manual_seed(31)).to(device)
    after = before.roll(-8, 2)
    idx = t.tensor([0], device=device)
    eye.head_turn_start(idx, "right")
    eye.head_turn_end(idx, "right", before, after)
    assert eye.vor[0].abs().sum() > 0 and eye.vor[1].abs().sum() == 0
    gain = eye.vor.clone()
    camera.reset([0])
    assert eye.cx[0] == 0.5 and t.equal(eye.vor, gain)

    eye.head_turn_start(idx, "right")
    assert abs(eye.cx[0] - (0.5 - 8 / 96)) < 8 / 96
    eye.head_turn_end(idx, "right", turned=False)
    assert t.isclose(eye.cx[0], t.tensor(0.5, device=device))
    assert t.equal(eye.vor, gain)
