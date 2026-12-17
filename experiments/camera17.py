"""Opt-in local smoke test. Only timing and aggregate errors leave memory."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch as t
from atcu.stream import Stream


def camera(index):
    import cv2
    t.set_num_threads(1)
    t.manual_seed(17001)
    model = Stream(144,7)
    command = t.zeros(7)
    cap = cv2.VideoCapture(index)
    times,loss,copy = [],[],[]
    try:
        if not cap.isOpened():
            raise RuntimeError("camera not available")
        last = None
        start = perf_counter()
        for _ in range(120):
            ok,image = cap.read()
            if not ok:
                raise RuntimeError("camera read failed")
            tick = perf_counter()
            small = cv2.resize(image,(8,6),interpolation=cv2.INTER_AREA)
            frame = t.from_numpy(small).flip(-1).permute(2,0,1).flatten().float()/255
            if last is not None:
                pred = model.forecast(command)
                loss.append((frame-pred).square().mean().item())
                copy.append((frame-last).square().mean().item())
            model.observe(frame)
            last = frame
            times.append(1000*(perf_counter()-tick))
        elapsed = perf_counter()-start
    finally:
        cap.release()
    p95 = float(np.percentile(times,95))
    return dict(reads=len(times),forecasts=len(loss),loop_hz=len(times)/elapsed,
                compute_p95_ms=p95,mse=float(np.mean(loss)),copy=float(np.mean(copy)),
                passed=bool(p95<33.33 and np.isfinite(loss).all()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,required=True)
    print(json.dumps(camera(parser.parse_args().camera),allow_nan=False))
