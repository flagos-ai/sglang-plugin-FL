# FL duplex audio on MiniCPM-o 4.5

An explicit `sglang serve` backend for a single accelerator and TP1. Start
with C1. Two SRT ModelRunner instances share a rank and run on one owner
thread. They have separate runtime contexts, request rows, KV reservations
and decode graphs. The Thinker is Qwen3. Every aligned hidden state and text
embedding reaches a learned semantic projector and Llama Talker before the
streaming Flow and HiFT vocoder. FL owns the WebSocket and media clocks.

The entry point has no detector. Select it explicitly. A normal LLM request
retains the built-in route. The audio pipeline has no standalone Omni
runtime, hosted media service, external language model or ASR dependency.
See `sglang_fl/duplex/audio/token2wav/THIRD_PARTY_NOTICES.md` and the included
licenses for the origins of the inference layers.

## Environment

Use an isolated environment with one visible device, working vendor libraries
and the local weights on a read-only mount. The reference setup pins

| Component | Revision |
| --- | --- |
| SGLang 1.0.0 | `168f85b3a1d85935da845cef2dd7fdd777329db1` |
| sglang-plugin-FL base | `f9cae5fac74daa8f9179d114e06f9fc8c10c437d` |
| FlagGems | `8ea592557659491930ebf24c24392f958b29ac21` |
| PyPI Transformers and tokenizers | `5.19.0` and `0.23.2` |
| [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/503e754207c94da6bb26850b4469f367c9ea3582) | `503e754207c94da6bb26850b4469f367c9ea3582` |
| ModelScope mirror | `87cd4b2f2af6be1635479df4830f91803b48f9e9` |
| [Full-Duplex-Bench v3](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3) | `35c6a95dfb0070341b148498d590b589e0f0ce55` |

The H100 image is `lmsysorg/sglang:v1.0.0` with Torch 2.14.1+cu130 and
Triton 3.8.0. The S5000 image is
`registry.mthreads.com/mcconline/sglang:v0.5.22-dsv4-6.3-amd64-ph1-musa4.3.8`.
Retain its Torch and torch_musa 2.9.0, vendor kernel extension and Triton 3.2.
Use the pinned SGLang 1.0.0 `srt_empty` wheel in a separate import layer on
S5000. Check the selected distribution and module origin before starting.
Keep this project's existing CUDA extra out of the install command because it
selects an earlier SGLang. With the pinned dependencies already present,
install FL using `python -m pip install --no-deps .` from this repository.
The `duplex` extra lists the audio and wire dependencies. The `duplex-test`
extra adds the SDK, speaker oracle and pytest. Keep model downloads offline.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=41 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
umask 077
mkdir -p "$RUN"
export SGLANG_FL_DISPATCH_LOG="$RUN/dispatch.log"
export SGLANG_FLAGGEMS_RECORD=1 SGLANG_FLAGGEMS_LOG_PATH="$RUN/gems.log"
python - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
print(version("sglang"), find_spec("sglang").origin)
assert version("sglang") == "1.0.0"
assert find_spec("sglang_omni") is None
PY
sglang serve --model-type fl-duplex --model-path "$MODEL" --probe runtime
sglang serve --model-type fl-duplex --model-path "$MODEL" --probe runners --report "$RUN/eager.json"
sglang serve --model-type fl-duplex --model-path "$MODEL" --probe runners --graph --report "$RUN/graph.json"
sglang serve --model-type fl-duplex --model-path "$MODEL" --probe audio --report "$RUN/audio.json"
python examples/duplex/check_decoder.py --reference "$RUN/eager.json" --subject "$RUN/graph.json" --mode eager-graph --output "$RUN/decoder.json"
```

Use a new private `RUN` directory on each attempt. Point `MODEL` at the
complete verified runtime snapshot including the four safetensors shards,
tokenizer files, `assets/HT_ref_audio.wav` and `assets/token2wav/`. The FL
runtime reads weights and token tables directly. Only the audio test uses
ONNX Runtime's CPU provider as a separate CAMPPlus oracle. Serving loads the
published ONNX parameters into accelerator tensors. Sound file I/O, PCM
packing, media timestamps, VAD and JSON validation run on the host.

The explicit FL profile is set before SRT plugin setup. Triton 3.8 uses the
RMSNorm whitelist and excludes the incompatible FlagGems pointwise
SiluAndMul and TopK bridges. Earlier Triton uses the SiLU whitelist. Count
resolved and executed operations from the two log files separately from
registrations. Set caller overrides before launching. The graph workaround
for MUSA is confined to the selected graph backend during startup. It uses
relaxed capture on a quiescent device and keeps MUSA identity. Each graph
handles batch-one decoding. Prompt extensions remain eager. The per-session
limits are 8192 Thinker and 4096 Talker tokens. The backend reports overflow
and releases the reservations when an affected session ends.

## Run the server

```bash
sglang serve --model-type fl-duplex --model-path "$MODEL" \
  --served-model-name MiniCPM-o-4_5 --host 127.0.0.1 --port 8112 --max-sessions 1 --attention-backend triton \
  --graph --greedy --seed 41 --tool-idle-units 3 --followup-min-odds 19 \
  --report "$RUN/server.ready.json"
```

Wait for the atomically published readiness report. It includes the active
plugin, device, graph status, initial pool sizes and selected policy. The
server is designed for a private loopback test. There is no public gateway,
authentication, TLS or remote tool executor. Logs contain model output and
tool arguments. Keep test output private.

### OpenAI Realtime

Use [the Realtime guide](REALTIME.md) for the supported subset of
`/v1/realtime`, including flat function tools, continuous PCM audio
and the optional SGLang-Omni media clock. Try the
[OpenAI Python SDK client](realtime_client.py) with a local recording.

### Legacy wire contract

Use `ws://127.0.0.1:8112/v1/duplex` with compression disabled.

* Send a JSON `session.start` containing `protocol="fl-duplex/1"` and an
  optional array of scalar function schemas under `tools`. Wait for
  `session.ready` with `native_full_duplex=true` and an immutable session ID.
* Send 320 samples of mono s16le at 16 kHz every 20 ms. Each binary packet
  begins with the cumulative input sample index as a network-order uint64.
  Only the final frame can be short. Keep sending while reading events,
  playing audio and resolving calls. The server consumes a one-second unit
  and zero pads only the final incomplete unit.
* Receive up to 480 samples at 24 kHz per binary message. The network-order
  `!QQII` header carries media microseconds, output sample offset, turn and
  epoch. An `audio.interrupted` event advances the epoch and revokes old
  output. A fresh speech onset can trigger the same cut as
  `response.cancel`. The VAD preserves every incoming sample.
* Answer each `tool_call` once with `tool_result` carrying the same `id`
  and `name` plus a JSON `result`. The server reports receipt and the actual
  KV append independently. Reply work runs between units. The bounded
  queues fail explicitly on overload.
* Send `input.end` with the exact input `samples` count. Continue reading and
  answering pending calls through `session.done`. An explicit
  `session.cancel` releases state before acknowledgement. Check both pools,
  missing result IDs, and per-runner graph replay counts.

The model has no bundled v3 WebSocket tool protocol. FL uses the live
Thinker's audio KV to choose an action versus no tool at the start of speech
or after sustained speech and a quiet period. Set `--tool-idle-units 0` to
disable the latter. The proposal is a reversible control span. Only validated
model-generated function names and arguments are committed. A subsequent
CALL versus STOP branch uses the Thinker's own logits. The odds threshold
is a policy setting with no calibration claim. Identical previously
successful invocations in the same turn are rejected and logged. Tool
results enter the same Thinker before speech. The action span is withheld
from the Talker. The first three microphone units use forced listening.
Greedy decoding covers text decisions. The speech codec is sampled at 25 Hz.

## Replay the official v3 release

In a separate client shell in the same private network namespace, set
`V3` to the pinned checkout's `v3` directory, `ZIP` to the original public
`fdb_v3_data_released.zip`, and `FDB` and `RUN` to private directories. The
archive SHA-256 is
`37545bd896f81718136598cf5be25d42ea9aa22efcd91f58370938d05d7d672f`.

```bash
export FL_DUPLEX_PORT=8112 OPENBLAS_NUM_THREADS=1
ex=examples/duplex
python "$ex/prepare_v3.py" --archive "$ZIP" --source "$V3" --dest "$FDB" --collection pilot
python "$ex/verify_pcm.py" --archive "$ZIP" --manifest "$FDB/release.json" --output "$RUN/pcm.json"
python "$ex/lifecycle.py" --src "$FDB" --ready "$RUN/server.ready.json" --output "$RUN/lifecycle.json"
python "$ex/fdb_v3.py" --src "$FDB" --output "$RUN/pilot.bench" --collection pilot
python "$ex/overlap.py" --src "$FDB" --output "$RUN/pilot.barge"
python "$ex/report.py" --work "$RUN/pilot.bench" --source "$V3" --manifest "$FDB/release.json" --output "$RUN/pilot-report"
```

The pilot order is fixed in `prepare_v3.py`. The interruption check separately
joins two original microphone segments on a fixed clock. It never enters
the task scores. After verifying multistep calls, same-session speech,
interruptions and recovery on both chips, prepare the same archive with
`--collection full`, run `fdb_v3.py --collection full` into a fresh
directory, and apply `report.py` to every result including failures.
The order covers 100 recordings from 79 scenarios. For an interrupted
process use `--resume` only with an identical build, policy and collection.
It verifies the committed prefix and leaves every completed attempt in
place. Inspect partial recordings separately.

### Scoring and diagnostics

* The staged released batch driver changes its transport import and skips
  the separate NeMo ASR load. A two-hunk `adapter.diff` records the edits.
  The 12 annotated LiveKit signatures, default arguments, mock registry,
  latency injector and both deterministic scoring scripts come from the
  locked release. Only the local registry runs actions. Scenario labels
  remain outside the microphone and model path.
* Capture 48 kHz inputs as floating point, downmix then use a polyphase resampler
  with up=1, down=3 and a Kaiser 5.0 window. Keep 16 kHz inputs at
  their original rate. Quantize once to s16le and hash each input.
  Preserve every hesitation, overlap and pause.
* Report `tool_selection_acc_all`, `argument_acc_all` and the deterministic
  pass rate over recordings. The official parameter matcher skips dynamic
  values beginning with a dollar sign. The separate reference audit checks
  actual prior results, ordering and field existence. A pass is a tool
  check and says nothing about factual accuracy of spoken answers.
* Primary results have no hosted judge or output transcript. The released
  evaluator can fail while printing an empty TurnTaken subgroup after
  writing JSON. Keep the exit status and stderr. The wrapper accepts only
  that known print failure after verifying coverage. The report checks
  each recording against both released scoring functions. A run with any
  failed conversation exits nonzero even after scoring the full set.
* Track acoustic onset at frame RMS 0.005, reported response time from a
  VAD endpoint, and stop time at the end of the last audible overlap
  frame. These are client observations. The native unit lag is completion
  time minus the input sample clock. Misses exceed one second. A frame
  deviation over 20 ms and a playback gap over one frame are reported
  separately. Check both send starts and send completions. Do not increase
  concurrency on failures, rejections, pacing violations or unit miss
  above 1%. Count tool correctness separately from transport capacity.
* `native_reference.py` uses the built-in CUDA SRT platform with the same
  adapter weights, isolated from production. For tensor comparisons, use
  the native runner JSON as `--teacher` with `--probe runners --graph`.
  Compare discrete IDs exactly, and report cosine and relative L2 for
  aligned activations. `roundtrip.py` can transcribe saved speech after an
  experiment with the same model. `speech_report.py` verifies the output
  hash and runs the two evaluators in a separate directory. These local
  transcriptions are diagnostic only and never enter the live model.
* `check_runs.py` checks the archival layout used for the paired tests.
  Point `--left` and `--right` at the respective `logs/<name>.bench`
  directories alongside `logs/<name>.ready.json`. The root contains
  `manifests/model-verified.json` and `run/fdb/release.json` on both
  systems. Pass the independently generated `--pcm` file and `--output`
  directory. Verify PCM hashes, order, sessions, policy, graph counts and
  the initial and final pools before comparing the two runs.

Run protocol and staging tests with
`FL_FDB_V3_ROOT="$FDB" python -m pytest tests/unit_tests/duplex`.
The tests use only the frozen public cases and local mock registry.

### Capacity gate

Use the server's own ready file from the completed C1 run. The assessment
command only reads existing results and writes a gate report.

```bash
python examples/duplex/capacity.py --assess-c1 "$RUN/full.bench" \
  --src "$FDB" --ready "$RUN/server.ready.json" --output "$RUN/c1"
```

A failed gate exits with code 2. Keep the failed recordings and address
the reason on C1. Only after a clean release run, start a fresh server
with the same policy and twice the session limit. Use
`--previous "$RUN/c1/gate.json"` in place of `--assess-c1`, its new
`--ready` file and a new `--output` directory. Each lane receives the
same three pilot requests. The initial starts must align within one
frame. Later requests follow the same order. C2, C4 and C8 are capacity
probes. Keep their results separate from the primary release scores.
