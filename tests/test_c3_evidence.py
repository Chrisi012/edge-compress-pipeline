"""Offline checks only. These fixtures never represent a physical qualification."""

import json

import numpy as np
import pytest

from deployment.evidence import strict_json
from deployment.inference import sha
from scripts.review_c3_usb import inventory, validation_disposition, verify_attempt

TOKEN = "a" * 32
CONTEXT = {"campaign_id": "c3usb-" + TOKEN, "hardware": "esp32c3", "protocol": "edge-p95-v2"}


def manifest(root):
    path = root / "RESULTS.sha256"
    path.write_bytes("".join(f"{sha(p)}  {p.name}\n" for p in root.iterdir() if p != path).encode())
    return sha(path)


@pytest.fixture
def attempt(tmp_path):
    raw = f"@1234abcf.{TOKEN} EDGE_BEGIN\r\n"
    report = {"capture": raw}
    (tmp_path / "context.json").write_bytes(json.dumps(CONTEXT).encode())
    (tmp_path / "discovery.log").write_bytes(b"boot\nEDGE_ARM 1234abcf\r\n")
    (tmp_path / "raw.log").write_bytes(raw.encode())
    (tmp_path / "report.json").write_bytes(json.dumps(report).encode())
    (tmp_path / "campaign.json").write_bytes(json.dumps({"records": [{"report": report}]}).encode())
    return dict(
        evidence_kind="physical",
        device_id="fixture",
        campaign_id=CONTEXT["campaign_id"],
        context_sha256=sha(tmp_path / "context.json"),
        raw_sha256=sha(tmp_path / "raw.log"),
        discovery_sha256=sha(tmp_path / "discovery.log"),
        results_sha256=manifest(tmp_path),
    )


@pytest.mark.parametrize(
    "attack",
    [
        "missing",
        "extra",
        "modified",
        "resealed",
        "duplicate",
        "traversal",
        "absolute",
        "malformed",
        "omitted",
    ],
)
def test_inventory_must_be_complete_and_pinned(tmp_path, attempt, attack):
    pin = attempt["results_sha256"]
    path = tmp_path / "RESULTS.sha256"
    raw = tmp_path / "raw.log"
    if attack == "missing":
        raw.unlink()
    elif attack == "extra":
        (tmp_path / "other.log").touch()
    elif attack in ("modified", "resealed"):
        raw.write_bytes(b"other")
        if attack == "resealed":
            manifest(tmp_path)
    else:
        entries = path.read_bytes().splitlines(keepends=True)
        if attack == "duplicate":
            entries.append(entries[0])
        elif attack == "omitted":
            entries.pop()
        else:
            name = {"absolute": "/raw.log", "traversal": "../raw.log", "malformed": "raw.log  "}[
                attack
            ]
            entries.append(f"{sha(raw)}  {name}\n".encode())
        path.write_bytes(b"".join(entries))
        pin = sha(path)
    with pytest.raises(ValueError):
        inventory(tmp_path, "RESULTS.sha256", pin)


def test_inventory_rejects_linked_payload(tmp_path, attempt):
    raw = tmp_path / "raw.log"
    raw.unlink()
    try:
        raw.symlink_to(tmp_path / "discovery.log")
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError, match="Linked"):
        inventory(tmp_path, "RESULTS.sha256", manifest(tmp_path))


@pytest.mark.parametrize(
    "attack",
    [
        "simulation",
        "other campaign",
        "stale context",
        "changed raw",
        "newline",
        "wrong boot",
        "two boots",
        "wrong report",
        "extra",
    ],
)
def test_new_results_inventory_cannot_override_acquisition(tmp_path, attempt, attack):
    context_sha = attempt["context_sha256"]
    verify_attempt(tmp_path, attempt, CONTEXT, context_sha)
    if attack == "simulation":
        attempt["evidence_kind"] = "simulated"
    elif attack == "other campaign":
        attempt["campaign_id"] = "c3usb-" + "0" * 32
    elif attack == "stale context":
        (tmp_path / "context.json").write_bytes(
            json.dumps(dict(CONTEXT, clocks="different")).encode()
        )
    elif attack in ("changed raw", "newline"):
        raw = tmp_path / "raw.log"
        raw.write_bytes(raw.read_bytes().replace(b"\r\n", b"\n"))
        if attack == "newline":
            attempt["raw_sha256"] = sha(raw)
    elif attack in ("wrong boot", "two boots"):
        discovery = tmp_path / "discovery.log"
        discovery.write_bytes(
            b"EDGE_ARM deadbeef\n" + (discovery.read_bytes() if attack == "two boots" else b"")
        )
        attempt["discovery_sha256"] = sha(discovery)
    elif attack == "wrong report":
        (tmp_path / "campaign.json").write_bytes(b'{"records":[{"report":{}}]}')
    else:
        (tmp_path / "decision.txt").write_text("measured_feasible")
    attempt["results_sha256"] = manifest(tmp_path)
    with pytest.raises(ValueError):
        verify_attempt(tmp_path, attempt, CONTEXT, context_sha)


def test_disagreement_outside_golden_indices_is_a_rejection():
    host = np.arange(40) % 5
    assert validation_disposition(host, host.tolist()) == "matched"
    changed = host.copy()
    changed[7] = 4
    with pytest.raises(ValueError, match=r"Rejected .* indices \[7\]"):
        validation_disposition(host, changed.tolist())
    with pytest.raises(ValueError, match="Incomplete"):
        validation_disposition(host, host[:-1].tolist())


@pytest.mark.parametrize("text", ['{"x":0,"x":1}', '{"x":NaN}', "[1e400]"])
def test_ambiguous_evidence_is_rejected(text):
    with pytest.raises(ValueError):
        strict_json(text)
