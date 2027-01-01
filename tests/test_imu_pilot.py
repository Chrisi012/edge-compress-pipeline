"""Synthetic fixtures only. No port discovery or serial access."""

import io

import numpy as np
import pytest

from deployment import imu_pilot as pilot


def trial(slot="D1"):
    plan = pilot.schedule(slot)
    values = np.tile([0.0, 0.0, 1.0, 1.0, -2.0, 3.0], (12800, 1))
    for block in plan["blocks"]:
        values[block["first"] - 1 : block["last"], 3 + "XYZ".index(block["axis"])] += 75 * np.sin(
            np.arange(2048) * np.pi / 100
        )
    return [(10000 * i, i, v) for i, v in enumerate(values, 1)], plan


def test_all_orders_and_label_boundaries():
    seen = set()
    for slot in list(pilot.ORDERS)[1:]:
        rows, plan = trial(slot)
        before = np.stack([r[2] for r in rows])
        result = pilot.assess(rows, plan)
        assert result["bias_deg_s"] == [1, -2, 3]
        assert result["residual_deg_s"] == [0, 0, 0]
        np.testing.assert_array_equal(np.stack([r[2] for r in rows]), before)
        seen.add(tuple(t["axis"] for t in result["trials"]))
        for t in result["trials"]:
            assert len(t["window_starts"]) == 27
            assert all(
                t["first"] + 128 <= s <= s + 127 <= t["last"] - 128 and (s - 1) % 64 == 0
                for s in t["window_starts"]
            )
    assert len(seen) == 6
    assert {s for s, (split, _) in pilot.ORDERS.items() if split == "confirmation"} == {"C1", "C2"}


@pytest.mark.parametrize("bad", ["moving", "drift", "wrong_axis", "gap", "clipped", "upside_down"])
def test_failed_sessions(bad):
    rows, plan = trial()
    if bad == "moving":
        for r in rows[512:2100:2]:
            r[2][4] += 2
    if bad == "drift":
        for r in rows[2560:3200]:
            r[2][3] += 0.6
    if bad == "wrong_axis":
        for r in rows[3712:5760]:
            r[2][3:5] = r[2][4:2:-1]
    if bad == "gap":
        rows[500] = rows[501]
    if bad == "clipped":
        rows[200][2][0] = 2
    if bad == "upside_down":
        for r in rows[:3200]:
            r[2][2] = -1
    with pytest.raises(ValueError):
        pilot.assess(rows, plan)


class Wire(io.BytesIO):
    sent = b""
    in_waiting = 64

    def write(self, data):
        self.sent += data
        return len(data)


@pytest.mark.parametrize("slot", ["SMOKE", "D1"])
def test_noise_only_in_smoke(slot):
    data = b"EDGE_ARM 12345678\r\nEDGE_VALIDATE ready\r\nEDGE_BENCH {}\r\n"
    plan = pilot.schedule(slot)
    data += b"".join(
        f"EDGE_IMU,{10000 * i},{i},0,0,1,0,0,0\r\n".encode() for i in range(1, plan["samples"] + 1)
    )
    data += b"EDGE_MEMORY phase=stream test\r\n"
    port = Wire(data)
    raw = io.BytesIO()
    boot, _ = pilot.receive(port, raw, io.BytesIO(), plan)
    assert raw.getvalue() == data and boot == "12345678"
    assert port.sent == (b"?\r\n" if slot == "SMOKE" else b"")


@pytest.mark.parametrize(
    "fault", [b"EDGE_ARM ffffffff", b"EDGE_FAIL stage=imu_init", b"EDGE_IMU,20000,2,"]
)
def test_failure_retains_bytes(fault):
    raw = io.BytesIO()
    data = b"EDGE_ARM 12345678\n" + fault + b"\n"
    with pytest.raises(ValueError):
        pilot.receive(Wire(data), raw, io.BytesIO(), pilot.schedule("SMOKE"))
    assert raw.getvalue() == data


def test_freeze_and_confirmation_separation(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "KIT", tmp_path)
    (tmp_path / "SHA256SUMS").write_text("kit")
    (tmp_path / "freeze.txt").write_text("locked")
    cfg = dict(application_sha256="build")

    def record(slot, num, freeze=None):
        d = tmp_path / slot
        d.mkdir()
        boot = f"{num:08x}"
        plan = dict(
            plan=pilot.schedule(slot),
            usb_serial="test",
            subject="P01",
            **cfg,
            kit_sha256=pilot.inference.sha(tmp_path / "SHA256SUMS"),
            freeze_sha256=freeze,
        )
        pilot.save(d / "plan.json", plan)
        (d / "raw.log").write_text(slot)
        (d / "discovery.bin").write_text(f"EDGE_ARM {boot}\n")
        pilot.save(d / "seal.json", dict(files=pilot.verified_files(d), boot=boot))
        pin = pilot.inference.sha(d / "seal.json")
        if not freeze:
            pilot.save(d / "review.json", dict(quality="pass", plan=plan["plan"], seal_sha256=pin))
        return pin

    for i, slot in enumerate(["SMOKE", "D1", "D2", "D3", "V1"]):
        record(slot, i)
    pin = pilot.freeze_digest(tmp_path)
    c1 = record("C1", 5, pin)
    with pytest.raises(ValueError, match="Seal both"):
        pilot.unseal(tmp_path, "C1", cfg, c1)
    c2 = record("C2", 6, pin)
    pilot.unseal(tmp_path, "C1", cfg, c1)
    with pytest.raises(ValueError, match="external"):
        pilot.unseal(tmp_path, "C2", cfg, c1)
    (tmp_path / "freeze.txt").write_text("changed")
    with pytest.raises(ValueError, match="Seal both"):
        pilot.unseal(tmp_path, "C2", cfg, c2)
    (tmp_path / "freeze.txt").write_text("locked")
    (tmp_path / "D1/raw.log").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        pilot.freeze_digest(tmp_path)


def test_new_timestamps_cannot_hide_a_reused_trace(tmp_path):
    rows, _ = trial()
    key = pilot.waveform_digest(tmp_path, "D1", rows)
    (tmp_path / "D1").mkdir()
    pilot.save(tmp_path / "D1/review.json", dict(signal_sha256=key))
    shifted = [(t + 5000, i, x) for t, i, x in rows]
    with pytest.raises(ValueError, match="Duplicate sensor trace"):
        pilot.waveform_digest(tmp_path, "C1", shifted)


class ReplayEngine:
    def __init__(self):
        self.sent = []
        self.source = self.detail([1, 1, 128, 6], 0.25, -5)
        self.dest = self.detail([1, 5], 0.125, 3)

    @staticmethod
    def detail(shape, scale, zero):
        return dict(
            index=0,
            shape=shape,
            shape_signature=shape,
            dtype=np.int8,
            quantization=(scale, zero),
            quantization_parameters=dict(scales=[scale], zero_points=[zero]),
        )

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [self.source]

    def get_output_details(self):
        return [self.dest]

    def set_tensor(self, index, value):
        self.sent.append(value.copy())

    def invoke(self):
        pass

    def get_tensor(self, index):
        # The unstandardized path would pick class zero. Exercise first-max ties.
        score = 9 if self.sent[-1][0, 0, 0, 0] == -7 else -9
        return np.array([[0, -4, -2, score, score]], dtype=np.int8)


@pytest.fixture
def replay_meta():
    return dict(
        models={"tflite": "model.tflite"},
        input_shape=[1, 6, 128],
        sensor=dict(
            tflm_input_shape=[1, 1, 128, 6],
            num_classes=5,
            sensor_axes=[1, 2, 3],
            sample_rate_hz=100,
            acceleration="total_g",
            mean=[1, 0, 0, 4, 0, 0],
            std=[2, 1, 1, 0.5, 1, 1],
        ),
        quantization=dict(
            input_scale=0.25, input_zero_point=-5, output_scale=0.125, output_zero_point=3
        ),
    )


def test_review_uses_verified_nonidentity_codes(tmp_path, monkeypatch, replay_meta):
    from argparse import Namespace

    runtime = pytest.importorskip("ai_edge_litert.interpreter")
    engine = ReplayEngine()
    monkeypatch.setattr(runtime, "Interpreter", lambda **kw: engine)
    monkeypatch.setattr(pilot, "BUNDLE", tmp_path)
    (tmp_path / "labels.json").write_text('["idle","a","b","tap_shake","c"]')
    folder = tmp_path / "SMOKE"
    folder.mkdir()
    raw = "".join(f"EDGE_IMU,{i * 10000},{i},0,0,1,1,2,-3\n" for i in range(1, 705))
    (folder / "raw.log").write_text(raw + "class=tap_shake seq=0\n" * 10)
    monkeypatch.setattr(pilot, "unseal", lambda *a: {"boot": "test"})
    monkeypatch.setattr(pilot, "check_stream", lambda *a: {})
    verified = []

    def compare(root, rows, resets, codes, hop):
        verified.append(codes.copy())
        return codes.size

    monkeypatch.setattr(pilot.recording, "compare_cpp", compare)
    args = Namespace(root=tmp_path, slot="SMOKE", pin="mock")
    pilot.review(args, replay_meta, {})
    actual = np.concatenate(engine.sent)
    assert actual.dtype == np.int8 and actual.shape == (10, 1, 128, 6)
    np.testing.assert_array_equal(actual[:, 0], verified[0])
    assert np.all(actual == [-7, -5, -1, -29, 3, -17])


@pytest.mark.parametrize("role", ["source", "dest"])
@pytest.mark.parametrize("fault", ["shape", "signature", "dtype", "scale", "zero", "per_axis"])
def test_replay_rejects_bad_tensor_contract(replay_meta, role, fault):
    engine = ReplayEngine()
    detail = getattr(engine, role)
    detail.update(
        {
            "shape": dict(shape=[1, 128, 6]),
            "signature": dict(shape_signature=[-1]),
            "dtype": dict(dtype=np.uint8),
            "scale": dict(quantization=(0.5, detail["quantization"][1])),
            "zero": dict(quantization=(detail["quantization"][0], 0)),
            "per_axis": dict(
                quantization_parameters=dict(scales=[0.25, 0.25], zero_points=[-5, -5])
            ),
        }[fault]
    )
    with pytest.raises(ValueError, match="tensor or quantization"):
        pilot.replay_winners(engine, replay_meta, np.zeros((1, 128, 6), np.int8))
    assert not engine.sent


@pytest.mark.parametrize(
    "codes", [np.zeros((1, 128, 6)), np.zeros((1, 6, 128), np.int8), np.empty((0, 128, 6), np.int8)]
)
def test_wrong_replay_codes_rejected(replay_meta, codes):
    with pytest.raises(ValueError, match="INT8 replay"):
        pilot.replay_winners(ReplayEngine(), replay_meta, codes)
