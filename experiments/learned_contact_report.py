"""Paired evaluation of contact-driven vs motion-only learned synapses."""

import sys
import numpy as np
from .contact_feedback_report import panel

if __name__ == "__main__":
    scores = {}
    arms = (
        ("split", "uncentered") if "--split-credit" in sys.argv else ("touch", "blind")
    )
    for kind in arms:
        print(kind)
        stats, ceilings = zip(
            *(panel(body, kind) for body in ("rigid", "spring", "slide"))
        )
        data = np.array(stats)
        scores[kind] = data[:, :, 1]
        delta = data[:, :, 1] - data[:, :, 0]
        print(
            "gain",
            delta.round(4),
            "gate",
            (delta >= -0.03).all() and (delta[1:, 1] >= 0.05).all(),
        )
        print(
            "transfer",
            all(
                row[1] >= max(0.75, data[0, 1, 1] - 0.05)
                and row[2] >= 0.9
                and ceiling >= 0.95
                for row, ceiling in zip(scores[kind][1:], ceilings[1:])
            ),
        )
    diff = scores[arms[0]] - scores[arms[1]]
    print(arms[0] + " effect", diff.round(4), "gate", (diff[1:, 1] >= 0.02).all())
