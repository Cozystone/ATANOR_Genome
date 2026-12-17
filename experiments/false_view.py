"""Native live MuJoCo display of factual trajectory only; silent paired forks."""

import sys, time
import mujoco as mj
import mujoco.viewer
import torch as t
from .false_taste import episode, model
from .contact_world.world import MODEL

if __name__ == "__main__":
    t.set_num_threads(1)
    m = model(int(sys.argv[2]), sys.argv[1])
    display = mj.MjData(MODEL)
    with mj.viewer.launch_passive(
        MODEL, display, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.distance = 3.8
        viewer.cam.elevation = -65

        def frame(w):
            if not viewer.is_running():
                raise SystemExit
            with viewer.lock():
                mj.mj_copyData(display, MODEL, w.data)
            viewer.sync()
            time.sleep(0.04)

        for i in range(int(sys.argv[3]), int(sys.argv[3]) + 3):
            print(episode(m, i, frame=frame), flush=True)
