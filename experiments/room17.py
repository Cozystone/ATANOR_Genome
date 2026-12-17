"""Run from a trusted Creator checkout via PYTHONPATH. Never write to it."""
import json
import torch as t
from atcu.stream import Stream


def check(room):
    t.set_num_threads(1)
    t.manual_seed(17001)
    net = room.RoomCore().to(room.DEV).eval()
    observer = Stream(room.NPIC,room.ACTS)
    errors = []

    def trial(watch):
        room.set_cond(room.HOME)
        rng = t.Generator(device=room.DEV).manual_seed(27933)
        world = room.make('turns',1,rng)
        room.place_free(world,rng)
        records = []

        def receive(b):
            if not b.al.item():
                return
            records.append((b.a.item(),b.r.item(),b.died.item()))
            if watch:
                with t.enable_grad():
                    image = b.x[0,:room.NPIC].detach().cpu()
                    if observer.pending is not None:
                        errors.append((observer.pending[1].detach()-image).square().mean().item())
                    observer.observe(image)
                    if not b.died.item():
                        observer.forecast(b.last[0].detach().cpu())

        room.roll(net,world,beat=receive)
        return records

    plain = trial(False)
    watched = trial(True)
    assert watched==plain and len(errors)==len(plain)-1 and len(errors)>0
    return dict(trained=False,identical=True,live=len(plain),forecasts=len(errors),
                mse=sum(errors)/len(errors))


if __name__=='__main__':
    from tools import s5_room_core
    print(json.dumps(check(s5_room_core),allow_nan=False))
