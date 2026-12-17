import torch as t
from experiments.eye import Eye, render


def test_image_has_no_response_input():
    f = t.nn.functional.normalize(t.randn(12, 16))
    g = t.linspace(-1, 1, 12)
    t.manual_seed(43)
    x = render(f, g, True)
    t.manual_seed(43)
    assert t.equal(x, render(f, g, True))
    assert x.shape == (12, 1, 12, 12)
    assert x.min() >= 0 and x.max() <= 1
    assert Eye()(x).shape == (12, 16)


def test_boundary_gate():
    from experiments.visual_report import measure

    row = {
        "counts": {
            k: [770, 1024, 400, 500, 960, 1024]
            for k in ("15", "31", "32", "erase", "shift")
        }
    }
    assert measure(row).tolist() == [0.8] * 5 + [960 / 1024]
