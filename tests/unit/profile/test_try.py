"""`{"code": "try"}`: each frame read under several hypotheses, the first whose check passes taken (rpps.profile.search)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.profile.profile import Profile

MASKS = (0x0000, 0xFFFF, 0x5555)
STEPS = [{"link": "header", "name": "lte_mib", "args": {"mask": {"hyp": "mask"}}}]


def profile(**more):
    return Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "each": {"mask": list(MASKS)},
                                           "steps": STEPS, **more}]})


def frames(rng, masks, bad=()):
    """Frames of 24 bits and their CRC-16 under each mask in turn, the payloads, and the frames' bits"""
    out, payloads = [], []
    for k, mask in enumerate(masks):
        payload = rng.integers(0, 2, 24).astype(bool)
        d = rp.Data(payload, flush=True)
        d = d.derive(d.data, d.CAT, d.DT, rep=Rep.DATA)
        f = np.asarray((d * rp.link.load("header/lte_mib", mask=mask)).data).astype(bool)
        if k in bad:
            f[5] ^= True
        out.append(f)
        payloads.append(payload)
    return np.concatenate(out), payloads


def receive(p, bits, cut=None):
    rx = p.rx()
    out, stream, at = [], None, 0
    for n in ([len(bits)] if cut is None else [cut, len(bits) - cut]):
        d = rp.Data(bits[at:at + n], flush=at + n >= len(bits), stream=stream)
        d, stream, at = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL), d.stream, at + n
        out.append(np.asarray(rx(d).data, bool))
    return np.concatenate(out), rx.take_messages()


def test_each_frame_is_read_by_the_hypothesis_that_checks(rng):
    sent = [0xFFFF, 0x0000, 0x5555, 0x5555, 0xFFFF]
    bits, payloads = frames(rng, sent)
    out, msgs = receive(profile(), bits)
    assert np.array_equal(out, np.concatenate(payloads))
    assert [m.fields["mask"] for m in msgs] == sent and all(m.crc_ok for m in msgs)
    assert [m.sample for m in msgs] == [40*k for k in range(5)]


def test_a_frame_no_hypothesis_passes_is_a_failed_message_and_gives_nothing(rng):
    bits, payloads = frames(rng, [0xFFFF, 0x0000, 0x5555], bad=(1,))
    out, msgs = receive(profile(), bits)
    assert np.array_equal(out, np.concatenate([payloads[0], payloads[2]]))
    assert [bool(m.crc_ok) for m in msgs] == [True, False, True]


@pytest.mark.parametrize("cut", [7, 40, 63, 119])
def test_the_block_cut_does_not_matter(rng, cut):
    bits, _ = frames(rng, [0x5555, 0x0000, 0xFFFF])
    whole, wm = receive(profile(), bits)
    part, pm = receive(profile(), bits, cut)
    assert np.array_equal(whole, part) and [m.fields for m in wm] == [m.fields for m in pm]


def test_what_a_hypothesis_publishes_drives_the_steps_after_it(rng):
    """The hypothesis's values and the header's fields go on as published fields: a control reads them"""
    bits, _ = frames(rng, [0xFFFF, 0x5555])
    p = Profile("test/try", {"steps": [
        {"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "each": {"mask": list(MASKS)}, "steps": STEPS},
        {"code": "scramble", "id": "scr", "name": "additive/ble_whiten", "args": {"channel": 0}}],
        "controls": {"mib": {"drive": {"scr": {"args.channel": {"calc": "mask % 37"}}}}}})
    out, _ = receive(p, bits)
    assert len(out) == 48


def slices(*spans, **more):
    """A hypothesis for each mask over each (start, end) of the frame the chain reads"""
    return [{"mask": m, "slice": [a, b]} for a, b in spans for m in MASKS]


def two(rng, masks=(0xFFFF, 0x5555)):
    bits, payloads = frames(rng, masks)
    return bits, payloads


def spans_profile(**more):
    return Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 80,
                                           "hypotheses": slices((0, 40), (40, 80), (40, 200)), "steps": STEPS, **more}]})


def test_a_hypothesis_reads_the_slice_of_the_frame_it_names_and_one_past_the_frame_is_skipped(rng):
    bits, payloads = two(rng)
    out, msgs = receive(spans_profile(), bits)
    assert [m.fields["mask"] for m in msgs] == [0xFFFF] and np.array_equal(out, payloads[0]) # (the first that passes)


def test_all_the_hypotheses_that_pass_give_their_frames_in_order(rng):
    bits, payloads = two(rng)
    out, msgs = receive(spans_profile(all=True), bits)
    assert [(m.fields["mask"], m.fields["slice"]) for m in msgs] == [(0xFFFF, [0, 40]), (0x5555, [40, 80])]
    assert np.array_equal(out, np.concatenate(payloads))


def test_a_frame_found_twice_is_given_once(rng):
    bits, payloads = two(rng, (0x5555, 0x5555))
    twice = Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 80, "all": True,
                                            "hypotheses": [{"mask": 0x5555, "slice": [0, 40], "again": a} for a in (0, 1)],
                                            "steps": STEPS}]})
    _, msgs = receive(twice, bits)
    assert len(msgs) == 1


def test_a_control_sets_the_frame_length(rng):
    p = Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 1, "each": {"mask": list(MASKS)},
                                                                          "steps": STEPS}]})
    bits, payloads = frames(rng, [0x5555, 0xFFFF])
    rx = p.rx()
    op = next(s.op for s in rx.slots if s.step.id == "mib")
    op.control(frame=40)
    d = rp.Data(bits, flush=True)
    d = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)
    out = np.asarray(rx(d).data, bool)
    assert np.array_equal(out, np.concatenate(payloads))


def live_profile(**more):
    """The mask the chain checks with is a live parameter a control gives, not a hypothesis's: chains are made when a frame needs one"""
    return Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "params": ["mask"],
                                           "hypotheses": [{"slice": [0, 40]}], "steps": STEPS, **more}]})


def test_a_live_parameter_from_a_control_picks_the_chain_a_frame_is_read_by(rng):
    bits, payloads = frames(rng, [0x5555, 0xFFFF, 0x5555])
    rx = live_profile().rx()
    op = next(s.op for s in rx.slots if s.step.id == "mib")
    outs = []
    for k, mask in enumerate((0x5555, 0xFFFF, 0x0000)):
        op.control(mask=mask)
        d = rp.Data(bits[40*k:40*(k + 1)], flush=k == 2)
        outs.append(np.asarray(rx(d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)).data, bool))
    assert np.array_equal(outs[0], payloads[0]) and np.array_equal(outs[1], payloads[1]) and not len(outs[2]) # (no check passes)
    msgs = rx.take_messages()
    assert [bool(m.crc_ok) for m in msgs] == [True, True, False] and msgs[0].fields["mask"] == 0x5555


def test_a_hypothesis_is_tried_only_where_its_when_holds(rng):
    bits, _ = frames(rng, [0xFFFF])
    p = Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "params": ["pick"],
        "hypotheses": [{"mask": 0xFFFF, "only": "pick == 1"}, {"mask": 0x5555, "only": "pick == 2"}], "steps": STEPS}]})
    for pick, ok in ((1, True), (2, False)):
        rx = p.rx()
        next(s.op for s in rx.slots if s.step.id == "mib").control(pick=pick)
        d = rp.Data(bits, flush=True)
        rx(d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL))
        assert [bool(m.crc_ok) for m in rx.take_messages()] == [ok]


def test_the_hypothesis_that_checked_last_is_tried_first_next_time(rng):
    bits, payloads = frames(rng, [0x5555]*5 + [0xFFFF, 0x5555])
    p = profile()
    rx = p.rx()
    out, stream = [], None
    for k in range(7):
        d = rp.Data(bits[40*k:40*(k + 1)], flush=k == 6, stream=stream)
        d, stream = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL), d.stream
        out.append(np.asarray(rx(d).data, bool))
    assert np.array_equal(np.concatenate(out), np.concatenate(payloads))
    assert [m.fields["mask"] for m in rx.take_messages()] == [0x5555]*5 + [0xFFFF, 0x5555]
    # the masks are (0, 0xFFFF, 0x5555): 3 chains for the first frame, then 1 each; the one that changed: the last that checked,
    # then the others in order (0x5555, 0, 0xFFFF: 3); the one that came back, the last first and the one before it (2)
    assert stream.est["mib"]["tried"] == 3 + 4 + 3 + 2


def test_a_frame_no_hypothesis_applies_to_is_no_message_and_a_when_needing_an_unset_parameter_does_not_apply(rng):
    bits, _ = frames(rng, [0xFFFF, 0xFFFF])
    p = Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "params": ["pick"],
        "hypotheses": [{"mask": 0xFFFF, "only": "pick == 1"}], "steps": STEPS}]})
    rx = p.rx()
    op = next(s.op for s in rx.slots if s.step.id == "mib")
    d = rp.Data(bits[:40])
    rx(d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)) # (pick not given yet)
    assert rx.take_messages() == []
    op.control(pick=1)
    d = rp.Data(bits[40:], flush=True)
    rx(d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL))
    assert [bool(m.crc_ok) for m in rx.take_messages()] == [True]


def test_a_live_value_no_step_reads_does_not_make_the_chain_again(rng):
    p = Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "mib", "frame": 40, "params": ["noise", "mask"],
        "hypotheses": [{"slice": [0, 40]}], "steps": STEPS}]})
    op = next(s.op for s in p.rx().slots if s.step.id == "mib")
    op.control(mask=0xFFFF, noise=1)
    first = op._chain({"slice": [0, 40]})
    op.control(noise=2)
    assert op._chain({"slice": [0, 40]}) is first
    op.control(mask=0x5555)
    assert op._chain({"slice": [0, 40]}) is not first


def test_accept_unfailed_takes_a_frame_whose_chain_checked_nothing_and_failed_nowhere():
    """A chain whose only check is inside a code (a polar code's CRC): its header says nothing of ok. `accept` "unfailed":
    a message, and none of them False"""
    def p(**more):
        return Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {"code": "try", "id": "t", "frame": 2, "each": {"k": [0]},
                                               "steps": [{"link": "header", "name": "lte_cfi"}], **more}]})
    bits = np.array([0, 1, 1, 0, 1, 1], bool)
    out, strict = receive(p(), bits)
    assert [bool(m.crc_ok) for m in strict] == [False]*3
    out, lax = receive(p(accept="unfailed"), bits)
    assert [(bool(m.crc_ok), m.fields["cfi"]) for m in lax] == [(True, 1), (True, 2), (True, 3)]
    with pytest.raises(ConfigError, match="accept"):
        p(accept="never")


def test_the_hypotheses_and_steps_are_needed():
    for bad in ({"each": None}, {"steps": []}, {"frame": None}):
        spec = {"code": "try", "id": "mib", "frame": 40, "each": {"mask": [0]}, "steps": STEPS, **bad}
        with pytest.raises(ConfigError):
            Profile("test/try", {"steps": [{"code": "uncoded", "id": "u"}, {k: v for k, v in spec.items() if v is not None}]})

def test_a_copy_shares_the_chains_and_reads_alike():
    """A burst profile's receiver is copied each burst (rpps.profile.burst): the copy shares the chains made for the
    hypotheses (they hold no stream's state; copied, they were made again) and has live values of its own"""
    import copy

    from rpps.profile.search import Try
    rng = np.random.default_rng(3)
    bits, payloads = frames(rng, [MASKS[1], MASKS[2], MASKS[0]])
    p = profile()
    rx = p.rx()
    op = next(o for _, o in rx.ops if isinstance(o, Try))
    twin = copy.deepcopy(op)
    assert twin._made is op._made and twin._chains is op._chains and twin.hypotheses is op.hypotheses
    assert twin.live is not op.live
    assert [h for h, _ in twin.chains] == [h for h, _ in op.chains]
    got, _ = receive(p, bits)
    assert np.array_equal(got, np.concatenate(payloads))
