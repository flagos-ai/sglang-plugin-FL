# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Offline checks of transport, deterministic scoring and pinned release staging."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sglang_fl.duplex.tools import registry


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "examples" / "duplex")
    )
    import fl_provider

    return fl_provider


@pytest.fixture
def pinned(adapter, monkeypatch):
    if not os.environ.get("FL_FDB_V3_ROOT"):
        pytest.skip("set FL_FDB_V3_ROOT to a prepared pilot release")
    path = Path(os.environ["FL_FDB_V3_ROOT"]).resolve()
    from fdb_v3 import checked, MANIFEST

    manifest = json.loads(checked(path / "release.json", MANIFEST).read_text())
    for name, digest in manifest["run_eval"].items():
        checked(path / "v3" / name, digest)
    monkeypatch.syspath_prepend(str(path / "v3"))
    return path


def test_released_public_apis_and_mock_feedback(pinned, adapter, tmp_path):
    from mock_apis import MockAPIRegistry

    schemas, defaults = adapter.schemas(
        pinned / "v3" / "lk_agent_tool.py", MockAPIRegistry.FUNCTIONS
    )
    spec = registry(schemas)
    assert len(spec) == 12
    assert spec["book_flight"].required == {"passenger_name"}
    assert spec["add_to_cart"].defaults == {"quantity": 1}
    spec["search_products"].check({"query": "tablet", "max_price": None})
    with pytest.raises(ValueError):
        spec["add_to_cart"].check({"product_id": "x", "quantity": None})

    class Wire:
        messages = []

        async def send(self, payload):
            self.messages.append(json.loads(payload))

    client = adapter.Client(
        tmp_path, MockAPIRegistry(latency_profile="instant"), schemas, defaults
    )
    record = {
        "function": "search_products",
        "args": {"query": "tablet", "max_price": None},
    }
    client.calls.append(record)
    sock = Wire()
    asyncio.run(client.call(sock, {"id": "local-test"}, record))
    assert len(sock.messages) == 1
    result = sock.messages[0]
    assert all(f["type"] == "function" and "function" not in f for f in schemas)
    assert result["type"] == "conversation.item.create"
    item = result["item"]
    assert item["type"] == "function_call_output" and item["call_id"] == "local-test"
    assert json.loads(item["output"])["status"] == "success"
    client.save()
    assert (
        record["mock_started_s"] <= record["mock_finished_s"] <= record["result_sent_s"]
    )
    assert "injected_ms" in record
    assert (tmp_path / "mock_delays.jsonl").exists()


def test_stage_keeps_locked_evaluators_and_harness_order(pinned, adapter, tmp_path):
    import fdb_v3
    import overlap

    manifest = json.loads((pinned / "release.json").read_text())
    work = tmp_path / "staging"
    code, data = fdb_v3.stage(pinned, work, "pilot")
    assert (
        sum(
            line.startswith("@@")
            for line in (work / "adapter.diff").read_text().splitlines()
        )
        == 2
    )
    for script, digest in manifest["run_eval"].items():
        if script != fdb_v3.DRIVER:
            fdb_v3.checked(code / script, digest)
    assert json.loads((work / "order.json").read_text()) == manifest["pilot"]
    assert fdb_v3.resume(pinned, work, "pilot", None) == (code, data)
    with pytest.raises(ValueError, match="order"):
        fdb_v3.resume(pinned, work, "pilot", 2)
    (code / "fl_provider.py").write_text("example of a changed adapter")
    with pytest.raises(ValueError, match="adapter"):
        fdb_v3.resume(pinned, work, "pilot", None)
    pcm, info = overlap.build_probe(pinned)
    assert len(pcm) == 1047680 and not info["scored_as_fdb_v3"]
    assert (
        info["pcm_sha256"]
        == "b39e41553057fb6af5fc894560dbbb2facdb45e7eefb0ea58add20ca97bd9538"
    )
    ref = adapter.input_pcm(data / manifest["pilot"][0] / "input.wav")
    assert (
        hashlib.sha256(ref.tobytes()).hexdigest()
        == "31af27cf6c5a07f9fef45ca652a3dd5df842f14b93c8a56812e37f5888327ec2"
    )


def test_reference_audit_checks_actual_result_and_order(adapter):
    from report import references

    expect = [
        {"function": "find"},
        {"function": "use", "args": {"id": "$RESULT_0.results[0].id"}},
    ]
    real = [
        {"function": "find", "result": {"results": [{"id": "A"}]}, "applied_s": 1.0},
        {"function": "use", "args": {"id": "A"}, "call_s": 2.0},
    ]

    def status(calls):
        return list(references(expect, calls))[0]["status"]

    assert status(real) == "matched"
    assert status(real[::-1]) == "out_of_order" and status(real[:1]) == "missing_call"
    real[1]["args"]["id"] = "B"
    assert status(real) == "mismatch"
    real[0]["result"] = {}
    assert status(real) == "missing_mock_field"


def test_pcm16_mono_and_stereo_equal_scale(adapter, tmp_path):
    path = tmp_path / "input.wav"
    values = np.arange(1604, dtype=np.int16) - 700
    adapter.sf.write(path, values, 16000, subtype="PCM_16")
    np.testing.assert_array_equal(values, adapter.input_pcm(path))
    adapter.sf.write(path, np.stack((values, -values), axis=1), 48000, subtype="PCM_16")
    output = adapter.input_pcm(path)
    assert len(output) == 535 and not output.any()


def test_late_result_is_reported_without_fabricating_a_voice(adapter):
    from report import call_timings

    call = dict(id="1", function="find", raw_args={}, result=dict(status="success"))
    events = [
        dict(type="tool_call", name="find", id="1", arguments={}),
        dict(type="tool.received", id="1", media_us=33),
        dict(
            type="tool.applied",
            id="1",
            name="find",
            kv_after=55,
            kv_before=22,
            at_end=True,
        ),
    ]
    [row] = call_timings("x", [call], events, [], [], None)
    assert row["name_and_args_verified"] and row["returned"] and row["applied"]
    assert row["applied_to_kv"] == 33 and row["applied_at_end"]
    assert not row["sound_after_result"] and row["last_result_to_audio_ms"] is None


def test_transcription_is_bound_to_the_output_waveform(adapter, tmp_path):
    from speech_report import collect

    case = "sample_1"
    work = tmp_path / "trial.bench"
    folder = work / "results" / case
    folder.mkdir(parents=True)
    (work / "order.json").write_text(json.dumps([case]))
    (folder / "result_fl_duplex.json").write_text(
        json.dumps({"output_wav_sha256": "123"})
    )
    reads = tmp_path / "read.jsonl"
    row = dict(
        path=str(folder / "output_fl_duplex.wav"),
        device="device",
        sha256="123",
        source="MiniCPM-o-4.5 self-transcription, diagnostic only",
        windows=[{"text": "check"}],
    )
    reads.write_text(json.dumps(row) + "\n")
    assert collect(work, reads)[1][case]["text"] == "check"
    for key, value in [
        ("path", str(folder / "input.wav")),
        ("sha256", "wrong_wave"),
        ("source", "external"),
    ]:
        reads.write_text(json.dumps({**row, key: value}) + "\n")
        with pytest.raises(ValueError):
            collect(work, reads)


def test_capacity_gate_is_strict_and_sequential(adapter):
    import capacity

    data = dict(
        recordings=100,
        status={"completed": 100},
        admission_rejections=0,
        issues={},
        calls=dict(
            actual=7, returned=7, applied=7, tools_without_later_audio=0, api_errors=0
        ),
        late_frames=0,
        late_sends=0,
        playback_underrun_ms={"n": 0},
        native_units=100,
        misses=1,
    )
    assert not capacity.reasons(data, 100)
    for key, v in [
        ("misses", 2),
        ("native_units", 0),
        ("late_frames", 1),
        ("late_sends", 1),
        ("status", {"completed": 99, "no_output": 1}),
        ("issues", {"clock": 1}),
        ("admission_rejections", 1),
        ("playback_underrun_ms", {"n": 1}),
    ]:
        assert capacity.reasons({**data, key: v}, 100)
    ready = dict(
        runtime=dict(
            plugin_active=True,
            external_omni_loaded=False,
            properties="test",
            sglang="1",
            torch="x",
        ),
        policy=dict(max_sessions=2, seed=41),
        native_full_duplex=True,
        thinker={"graph_captured": True},
        talker={"graph_captured": True},
    )
    prior = dict(
        eligible=True,
        failures=[],
        manifest=capacity.MANIFEST,
        concurrency=1,
        profile=capacity.fingerprint(ready),
    )
    assert capacity.require_previous(prior, ready) == 2
    for key, v in [
        ("eligible", False),
        ("failures", ["x"]),
        ("manifest", "bad"),
        ("profile", {}),
    ]:
        with pytest.raises(ValueError):
            capacity.require_previous({**prior, key: v}, ready)
    ready["policy"]["max_sessions"] = 4
    with pytest.raises(ValueError):
        capacity.require_previous(prior, ready)
