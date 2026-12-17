import json, sys
from .trust import Trust, Bound, Shared, evidence, motion
import numpy as np
import torch as t
from .rotor import Rotor, P, F, hit
from .latency import Delayed
from .asymmetric import Ceiling, drive
from .terminal import Terminal, Conditioned, proprio
from .picture_run import (
    choose,
    read,
    stream,
    Reader,
    Feedback,
    Moments,
    features,
    view,
    frames,
    LIVE,
)
from .scale_eye import Fusion


def recenter(goal, old, was_spring, new, is_spring):
    def tip(state, flex):
        return (state[:, 1:3].sum(1) if flex else state[:, 1]).reshape(goal.shape)

    return goal - tip(old, was_spring) + tip(new, is_spring)


def replace_travel(hist, prediction, n):
    if prediction.shape != (4 * n, 1) or hist.shape[0] != 6 * n:
        raise ValueError("unexpected lanes")
    out = hist.clone()
    out[: 4 * n, -1:] = prediction
    return out


@t.no_grad()
def run(seed, b, bank, n=128, *, capture=None, donor=None):
    within = "--within" in sys.argv
    ticks = "--ticks" in sys.argv
    base = Terminal(seed, "extend", "causal_")
    conditioned = "--conditioned" in sys.argv
    adapted = (Conditioned if conditioned else Terminal)(seed, "extend", "causal_")
    if conditioned:
        adapted.enable(
            "--all-steps" in sys.argv or "--coverage" in sys.argv, ticks, within
        )
    eye = Fusion()
    reader = Reader()
    for m, name in [
        (base, "causal_extend"),
        (
            adapted,
            (
                (
                    "allsteps"
                    if "--all-steps" in sys.argv
                    else "reflect"
                    if "--reflect" in sys.argv
                    else "conditioned"
                )
                if conditioned
                else (
                    "slow"
                    if "--delayed-only" in sys.argv
                    else "mixed"
                    if "--mixed" in sys.argv
                    else "curved"
                )
            ),
        ),
        (eye, "free_eye"),
        (reader, "free_reader"),
    ]:
        if m is adapted and "--continue-motor" in sys.argv:
            name = "seq_" + ("protected" if "--protect" in sys.argv else name)
            if "--varied" in sys.argv:
                name = "seq_coverage" if "--coverage" in sys.argv else "seq_varied"
            if within:
                name = "seq_withinpool" if "--pool" in sys.argv else "seq_within"
            if "--carry" in sys.argv:
                name = "seq_carrypool" if "--pool" in sys.argv else "seq_carry"
            if ticks:
                name = "seq_pool" if "--pool" in sys.argv else "seq_ticks"
            if "--retain" in sys.argv:
                name = "seq_uniform" if "--uniform" in sys.argv else "seq_retain"
        m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    if "--transplant" in sys.argv:
        assert "--continue-motor" not in sys.argv and not conditioned
        j = int(sys.argv[sys.argv.index("--transplant") + 1])
        assert j in (1, 2)
        donor_weights = t.load(f"runs/seq_slow_{seed}.pt", weights_only=True)
        prefix = f"heads.{j}."
        adapted.heads[j].load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in donor_weights.items()
                if k.startswith(prefix)
            }
        )
    for k, v in base.state_dict().items():
        if k.startswith(("eye.", "heads.0.")):
            assert t.equal(v, adapted.state_dict()[k])
    adapted.eye.cuda()
    eye.cuda()
    executed = "--executed" in sys.argv
    blend = executed or "--history" in sys.argv
    if blend:
        from .motor_history import Blend

        assert "--mixed" not in sys.argv
        control = Blend(seed, adapted, 6 * n, "--unpaired" in sys.argv, executed)
    else:
        control = adapted
    estimated = "--estimated-history" in sys.argv
    if estimated:
        required = {
            "--retained",
            "--order-test",
            "--shift-panel",
            "--visual-mixture",
            "--conditioned",
        }
        if (
            not required.issubset(sys.argv)
            or ticks
            or within
            or "--handover" in sys.argv
        ):
            raise ValueError(
                "estimated history requires the retained panel without trace inputs"
            )
    code = bank + 2 * seed + b
    t.manual_seed(590000 + code)
    unit = "--unit" in sys.argv
    aligned = "--frame" in sys.argv
    shared = aligned or unit or "--shared" in sys.argv
    bound = shared or "--bound" in sys.argv
    name = (
        "frame"
        if aligned
        else "unit"
        if unit
        else "shared"
        if shared
        else "bound"
        if bound
        else "trust"
    )
    gate = Shared() if shared else Bound() if bound else Trust()
    prev = t.zeros(6 * n, 16)
    gate.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    hidden = None
    last = t.zeros(6 * n, 3)
    cycle = (
        sys.argv[sys.argv.index("--body-cycle") + 1]
        if "--body-cycle" in sys.argv
        else None
    )
    if cycle:
        from .spring import Spring, Reachable, contact

        assert estimated and cycle in ("rigid", "spring", "slide")
        assert "--ceiling" in sys.argv and not set(sys.argv).intersection(
            {"--joint-mixture", "--spring", "--linear"}
        )
    handover = "--handover" in sys.argv
    if handover:
        from .spring import Spring, Reachable, contact

        assert conditioned and aligned and "--ceiling" in sys.argv
        assert not set(sys.argv).intersection(
            {
                "--spring",
                "--linear",
                "--lag",
                "--asymmetric",
                "--zero",
                "--swap",
                "--history",
                "--executed",
            }
        )
        plant = sys.argv[sys.argv.index("--handover") + 1]
        assert plant in ("rigid", "spring", "slide")
    spring = "--spring" in sys.argv
    linear = "--linear" in sys.argv
    if spring:
        from .spring import Spring, Reachable, contact

        assert "--lag" not in sys.argv and "--asymmetric" not in sys.argv
        arm = Spring(b, 6 * n, linear)
    else:
        arm = Rotor(b, 6 * n)
    oracle_motion = "--passive-audit" in sys.argv
    if oracle_motion:
        assert not handover and "--lag" not in sys.argv and "--varied" in sys.argv
        passive = Spring(b, 6 * n, linear) if spring else Rotor(b, 6 * n)
    mem, mom = Feedback(6 * n), Moments(6 * n)
    feedback = None
    calibration = []
    learned = "--learned-contact" in sys.argv
    split = "--split-credit" in sys.argv
    centered = "--uncentered" not in sys.argv
    if split:
        assert learned and "--blind-contact" not in sys.argv
    if learned or "--contact-feedback" in sys.argv:
        from .contact_feedback import ContactFeedback

        assert {"--conditioned", "--varied", "--continue-motor", "--frame"} <= set(
            sys.argv
        )
        assert not (control.all_steps or blend or within or handover or oracle_motion)
        assert not {"--fork-actions", "--coverage", "--lag"} & set(sys.argv)
        if learned:
            from .learned_contact import Synapses

            blind = "--blind-contact" in sys.argv
            if split:
                from .learned_contact import SplitSynapses

                feedback = SplitSynapses(centered)
                label = f"split_{int(centered)}"
            else:
                feedback = Synapses(blind)
                label = f"synapses_{int(blind)}"
            feedback.load_state_dict(
                t.load(f"runs/{label}_{seed}.pt", weights_only=True)
            )
        else:
            feedback = ContactFeedback(6 * n, control.heads[0][-1].in_features)
    streaming = "--stream-hidden" in sys.argv
    if streaming:
        assert "--hidden-reach" in sys.argv
    hidden_audit = None
    if "--hidden-reach" in sys.argv:
        from .hidden_reach import HiddenAudit

        assert {"--frame", "--conditioned", "--continue-motor", "--varied"} <= set(
            sys.argv
        )
        assert not (
            feedback or handover or blend or within or ticks or control.all_steps
        )
        assert not {"--lag", "--asymmetric", "--fork-actions", "--relook"} & set(
            sys.argv
        )
        hidden_audit = HiddenAudit(seed, b, spring, linear)
    relooks = []
    if "--relook" in sys.argv:
        from .relook import Relook

        assert {"--conditioned", "--varied", "--frame", "--continue-motor"} <= set(
            sys.argv
        )
        assert not (
            feedback or handover or blend or within or ticks or control.all_steps
        )
        assert not {"--lag", "--asymmetric", "--fork-actions"} & set(sys.argv)
        relook = Relook(b, spring, linear)
        if "--moving-eye" in sys.argv:
            from .visual_remap import Remap

            with t.random.fork_rng(devices=[]):
                relook.remap = Remap()
            relook.remap.load_state_dict(
                t.load(f"runs/remap_{seed}.pt", weights_only=True)
            )
    forks = []
    branching = "--fork-actions" in sys.argv
    if branching:
        from .action_forks import fork

        assert not (handover or blend or within or ticks) and "--varied" in sys.argv
        assert "--lag" not in sys.argv and "--asymmetric" not in sys.argv
        branch = Spring(b, 1, linear) if spring else Rotor(b, 1)
    choices = []
    audit = []
    rows = []
    asymmetric = "--asymmetric" in sys.argv
    ceiling = Ceiling(b, asymmetric) if asymmetric or "--ceiling" in sys.argv else None
    if spring:
        ceiling = Reachable(b, linear)
    feasible = []
    lag = "--lag" in sys.argv
    if capture is not None:
        lag = not lag
    if lag:
        assert not asymmetric and ceiling is None
        oracle = Delayed(b)
        last_raw = np.zeros(6 * n)
        suffix = []
    optional = "--optional" in sys.argv
    if optional:
        assert {"--budget", "--selected", "--visual-timing"} <= set(sys.argv)
    timed = "--visual-timing" in sys.argv
    if timed:
        assert "--mixed-reach" in sys.argv
    online = "--online-motion" in sys.argv
    coupled = "--joint-mixture" in sys.argv
    if coupled:
        assert spring and "--visual-mixture" in sys.argv
    mixed = None
    if "--mixed-reach" in sys.argv:
        from .mixed_reach import Mixed, reachable

        assert {"--frame", "--conditioned", "--continue-motor", "--varied"} <= set(
            sys.argv
        )
        assert not (
            feedback
            or hidden_audit
            or handover
            or blend
            or within
            or ticks
            or control.all_steps
            or lag
            or asymmetric
            or branching
            or oracle_motion
        )
        assert ceiling and "--relook" not in sys.argv
        if "--budget" in sys.argv:
            assert timed and "--four" not in sys.argv
            from .sensory_budget import Budget

            mixed = Budget(seed, code, n, spring, "--selected" in sys.argv, optional)
            if "--reserve" in sys.argv:
                assert optional
                from .reservation import Reserve

                mixed.reserve = Reserve(
                    t.load(f"runs/reservation_{seed}.pt", weights_only=True)
                )
        elif "--contact-timing" in sys.argv:
            assert timed and "--four" in sys.argv
            from .contact_timing import ContactTiming, JointTiming

            composed = "--composed" in sys.argv
            if "--joint" in sys.argv:
                mixed = JointTiming(seed, code, n, spring, composed=composed)
            else:
                assert not composed
                if "--visual-mixture" in sys.argv:
                    assert not online and "--visual-polarity" not in sys.argv
                    from .visual_mixture import Mixture

                    mixed = Mixture(
                        seed,
                        code,
                        n,
                        spring,
                        varied="--varmix" in sys.argv,
                        continued="--continue-mix" in sys.argv,
                    )
                    if "--shift-panel" in sys.argv:
                        assert "--varmix" in sys.argv and "--continue-mix" in sys.argv
                        mixed.compare_shifts(
                            seed,
                            order_test="--order-test" in sys.argv,
                            consolidate="--consolidate" in sys.argv,
                            horizon="--three" in sys.argv,
                            motor="--motor-consistency" in sys.argv,
                            prefix="retained"
                            if "--retained" in sys.argv
                            else "--prefix" in sys.argv,
                        )
                elif "--visual-polarity" in sys.argv:
                    assert not online
                    from .visual_polarity import VisualPolarity

                    mixed = VisualPolarity(
                        seed,
                        code,
                        n,
                        spring,
                        gain="--gain" in sys.argv,
                        evidence="--evidence" in sys.argv,
                        products="--products" in sys.argv,
                    )
                elif online and "--meta-motion" in sys.argv:
                    from .meta_motion import MetaMotion

                    mixed = MetaMotion(seed, code, n, spring)
                elif online:
                    from .online_motion import Online

                    mixed = Online(seed, code, n, spring)
                    mixed.relative = "--relative-motion" in sys.argv
                else:
                    mixed = ContactTiming(seed, code, n, spring)
            if "--cross-motion" in sys.argv:
                assert "--joint" in sys.argv
                mixed.cross = True
        elif timed:
            from .visual_timing import Timed

            mixed = Timed(seed, code, n, spring, "--four" in sys.argv)
        else:
            mixed = Mixed(seed, code, n, spring)
    if cycle:
        mixed.fixed_wiring = True
    for i, (_, f, s, g, item) in enumerate(
        stream(code, n, 48, stable=handover or bool(cycle), with_index=True)
    ):
        if cycle and i in (64, 128):
            old = arm.state
            spring = i == 64 and cycle != "rigid"
            linear = spring and cycle == "slide"
            arm = Spring(b, 6 * n, linear) if spring else Rotor(b, 6 * n)
            reset = arm.state.copy()
            reset[:, 0] = old[:, 0]
            arm.state = reset
            mixed.goal = recenter(mixed.goal, old, mixed.spring, reset, spring)
            mixed.spring = spring
            ceiling = Reachable(b, linear) if spring else Ceiling(b, False)
        if handover and i in (64, 128):
            spring = i == 64 and plant != "rigid"
            linear = spring and plant == "slide"
            clock = arm.state[:, 0].copy()
            arm = Spring(b, 6 * n, linear) if spring else Rotor(b, 6 * n)
            arm.state[:, 0] = clock
            ceiling = Reachable(b, linear) if spring else Ceiling(b, False)
            if i == 64:
                saved = control.context.clone()
        signs = np.tile(s, 6)
        if not mixed and not handover and 64 <= i < 128:
            signs[2 * n : 4 * n] *= -1
            signs[4 * n :] *= np.tile(np.where(item < 2, 1, -1), 2)
        start = arm.state.copy()
        img = t.nn.functional.avg_pool2d(
            frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
        )
        h = adapted.eye(img).cpu().repeat(6, 1)
        first = eye(img).cpu().repeat(6, 1)
        ask = reader.choose(
            features(first[:, None], mem, mom.modal(t.ones(6 * n, 1)))[:, 0]
        )
        second = view(eye, f, g, True).repeat(6, 1)
        key = read(reader, t.stack([first, second], 1), mem, mom, ask)
        p = mem.read(key)
        lev = (
            (t.bmm(mem.inverse, key.double()[:, :, None])[:, :, 0] * key)
            .sum(1, True)
            .float()
        )
        x = t.cat([p, lev, last], 1)
        if bound:
            x = t.cat([x, key, prev], 1)
        y, hidden = gate(x[:, None], hidden if "--ablate" not in sys.argv else None)
        forecast = p.clone()
        for j in range(6) if mixed else [1, 3, 5]:
            sl = slice(j * n, (j + 1) * n)
            forecast[sl] = y[sl, 0]
        c = (
            np.tile([-0.65, 2.5], 3 * n)
            if not cycle and not handover and 64 <= i < 128
            else np.zeros(6 * n)
        )
        offsets = (
            mixed.sense(i, start, adapted.eye, h, g, *([f] if timed else []))
            if mixed
            else np.tile(g, 6)
        )
        hist = h[:, :0]
        if 64 <= i < 128:
            if capture is not None:
                capture.append(control.context.clone())
            if donor is not None:
                if i == 64:
                    t.testing.assert_close(control.context, donor[0])
                control.context = donor[i - 64]
        trace = [] if ticks or within else None
        if hidden_audit and (96 <= i < 128 or 160 <= i < 192):
            sl = slice(n, 2 * n)
            hidden_audit.probe(
                control,
                start[sl],
                f,
                g,
                h[sl],
                mom.modal(forecast)[sl],
                c[sl],
                signs[sl],
                code * 1000 + i,
            )
        if streaming:
            hidden_audit.preview(control.eye, start[n : 2 * n], code * 1000 + 500 + i)
        trial = None
        probes = []
        controls = []
        delayed = lag and 64 <= i < 128
        if delayed:
            prior = last_raw
        for j, (menu, duration) in enumerate(zip([P, P, F], [3, 3, 8])):
            if j and within:
                control.sense(
                    t.tensor(np.concatenate(trace, axis=1)).float(),
                    "--pool" in sys.argv or "--flatten" in sys.argv,
                )
            prefix = hist if j else mom.modal(forecast)
            if branching and 96 <= i < 128:
                index = n + np.flatnonzero(abs(g) > 0.55)
                branch.state = arm.state
                goal = start[:, 1] + np.tile(g, 6)
                if spring:
                    goal += start[:, 2]
                probes.append(
                    fork(
                        branch,
                        control,
                        j,
                        index,
                        h,
                        prefix,
                        goal,
                        c,
                        signs,
                        spring,
                        linear,
                    )
                )
            if feedback is not None and j == 0:
                u = feedback.choose(control.heads[0], h, prefix, menu)
            else:
                u = choose(control, h, j, prefix, menu)
            raw = drive(u[:, 0].numpy().astype(float), c, asymmetric) * signs
            if coupled:
                joint_start = arm.state[:, 1:3].copy()
            if delayed:
                controls.extend([last_raw] + [raw] * (duration - 1))
                z = arm.advance(last_raw, 1, trace) + arm.advance(
                    raw, duration - 1, trace
                )
            else:
                controls.append(raw)
                z = arm.advance(raw, duration, trace)
            last_raw = raw
            hist = t.cat([hist, u, t.tensor(z).float()[:, None]], 1)
            if online and j == 2:
                mixed.predict(control, h, hist)
            if coupled:
                joints = t.tensor(arm.state[:, 1:3] - joint_start, dtype=t.float32)
                prediction = mixed.move(hist[:, -1:], joints)
            elif mixed:
                prediction = mixed.move(hist[:, -1:])
            if estimated:
                hist = replace_travel(hist, prediction, n)
            if streaming:
                hidden_audit.move(hist[n : 2 * n, -1:])
            if "--relook" in sys.argv and j == 0 and (96 <= i < 128 or 160 <= i < 192):
                sl = slice(n, 2 * n)
                trial = relook.run(
                    control,
                    f,
                    g,
                    code * 1000 + i,
                    start[sl],
                    arm.state[sl],
                    hist,
                    c[sl],
                    signs[sl],
                )
        if hidden_audit and not streaming:
            hidden_audit.record(start[n : 2 * n], hist[n : 2 * n])
        if trial is not None:
            original = arm.state[sl, 1:3].sum(1) if spring else arm.state[sl, 1]
            relooks.append(relook.score(trial, original))
        if executed:
            choices.append(control.weight.argmax(1).view(6, n).sum(1).tolist())
        if blend or conditioned:
            control.observe(
                proprio(
                    hist[:, ::2],
                    t.tensor(np.concatenate(trace, axis=1)).float(),
                    "--pool" in sys.argv,
                )
                if ticks
                else hist
            )
            if handover and 64 <= i < 128:
                control.context[2 * n : 4 * n] = saved[2 * n : 4 * n]
                control.context[4 * n :] = 0
            if conditioned and "--zero" in sys.argv:
                control.context.zero_()
        observed = hist[:, :2]
        if oracle_motion:
            passive.state = start.copy()
            drift = passive.advance(np.zeros(6 * n), 3)
            observed = observed.clone()
            observed[:, 1] -= t.tensor(drift).float()
        last = motion(p[:, 0], observed[:, 0], observed[:, 1], aligned)
        if bound:
            pastkey = key
            if "--shuffle" in sys.argv:
                pastkey = key.view(6, n, 16).roll(1, 1).flatten(0, 1)
            prev = pastkey * evidence(observed[:, :1], observed[:, 1:2], p, unit)
        mem.update(key, p, observed, True)
        mom.update(observed)
        target = start[:, 1] + offsets
        if spring:
            target += start[:, 2]
            ok = contact(linear, target, arm.state[:, 1:3].sum(1)).reshape(6, n)
        else:
            ok = hit(target, arm.state[:, 1]).reshape(6, n)
        if online:
            mixed.learn(ok)
        if (
            capture is None
            and "--quiet" not in sys.argv
            and (not handover or plant == "rigid" or spring)
        ):
            j = (
                2
                if ("--prefix" in sys.argv or "--retained" in sys.argv)
                and "--order-test" in sys.argv
                else 1
            ) * n + i % 2
            live = (
                LIVE.with_name("slide.json" if linear else "spring.json")
                if spring
                else LIVE
            )
            live.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        target[j],
                        [u[j] for u in controls],
                        0,
                        start[j].tolist(),
                    ]
                )
            )
        far = abs(g) > 0.55
        if feedback is not None:
            observed_stats = (
                feedback.learn(ok, hist) if learned else feedback.learn(ok)
            )[n : 2 * n][far]
            calibration.append([len(observed_stats), *observed_stats.sum(0).tolist()])
        if probes:
            for _, top in probes:
                np.testing.assert_array_equal(top, ok[1, far])
            forks.append([stats for stats, _ in probes])
        if "--audit-motion" in sys.argv:
            from .spring_report import measure

            sl = slice(n, 2 * n)
            terminal = arm.state[sl, 1:3].sum(1) if spring else arm.state[sl, 1]
            audit.append(
                measure(
                    far,
                    forecast[sl, 0].numpy(),
                    signs[sl],
                    hist[sl].numpy(),
                    ok[1],
                    terminal - target[sl],
                    linear,
                )
            )

        if delayed:
            scores = oracle.scores(
                np.tile(g, 6), start[:, 2], prior, c, signs, hist[:, ::2].numpy()
            ).reshape(6, n, 4)
            assert np.array_equal(scores[:, :, 3], ok)
            suffix.append(scores[:, far].sum(1).tolist())
        if mixed:
            can = reachable(ceiling, offsets, start, c, signs, spring).reshape(6, n)
            mixed.score(ok, can)
            feasible.append(can[:, far].sum(1).tolist())
        elif ceiling:
            can = ceiling.possible(
                np.tile(g, 6), start if spring else start[:, 2], c, signs
            ).reshape(6, n)
            assert (can | ~ok).all()
            feasible.append(can[:, far].sum(1).tolist())
        counts = []
        for mask in [far, far & (item < 2), far & (item >= 2)]:
            counts.append([int(mask.sum()), *ok[:, mask].sum(1).tolist()])
        rows.append(counts)
    assert np.allclose(arm.state[:, 0], 134.4)
    if capture is not None:
        return
    print(
        json.dumps(
            dict(
                seed=seed,
                body=b,
                bank=bank,
                **(dict(cycle=cycle) if cycle else {}),
                **(dict(estimated_history=True) if estimated else {}),
                time=arm.state[0, 0],
                rows=rows,
                **(
                    dict(travel_stats=mixed.travel_stats)
                    if hasattr(mixed, "travel_stats")
                    else {}
                ),
                **(dict(joint_stats=mixed.joint_stats) if coupled else {}),
                **(dict(mixture=mixed.audit) if "--visual-mixture" in sys.argv else {}),
                **(dict(privileged=True) if oracle_motion else {}),
                **(dict(reserve=True) if "--reserve" in sys.argv else {}),
                **(dict(optional=True) if optional else {}),
                **(dict(selected=True) if "--selected" in sys.argv else {}),
                **(
                    dict(polarity=mixed.audit)
                    if "--visual-polarity" in sys.argv
                    else {}
                ),
                **(
                    dict(gain_error=mixed.errors)
                    if "--visual-polarity" in sys.argv and "--gain" in sys.argv
                    else {}
                ),
                **(dict(plastic=mixed.audit) if online else {}),
                **(dict(timing=mixed.diagnostics) if timed else {}),
                **(dict(mixed_reaches=mixed.rows) if mixed else {}),
                **(dict(streaming=True) if streaming else {}),
                **(dict(hidden_motion=hidden_audit.rows) if hidden_audit else {}),
                **(dict(relooks=relooks) if relooks else {}),
                **(dict(centered=centered) if split else {}),
                **(dict(blind_contact=blind) if learned else {}),
                **(dict(calibration=calibration) if calibration else {}),
                **(dict(forks=forks) if forks else {}),
                **(dict(audit=audit) if audit else {}),
                **(dict(handover=plant) if handover else {}),
                **(dict(plant="slide" if linear else "spring") if spring else {}),
                **(
                    dict(choices=choices, n=n, unpaired="--unpaired" in sys.argv)
                    if executed
                    else {}
                ),
                **(dict(suffix=suffix, model=name) if lag else {}),
                **(
                    dict(asymmetric=asymmetric, feasible=feasible, model=name)
                    if ceiling
                    else {}
                ),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for seed in (1, 2):
        for b in (0, 1):
            donor = None
            if "--swap" in sys.argv:
                assert "--conditioned" in sys.argv and "--zero" not in sys.argv
                donor = []
                run(seed, b, int(sys.argv[1]), capture=donor)
            run(seed, b, int(sys.argv[1]), donor=donor)
