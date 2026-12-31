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
