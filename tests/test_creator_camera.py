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
