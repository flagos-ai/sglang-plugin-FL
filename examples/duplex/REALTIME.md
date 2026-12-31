# OpenAI Realtime for native duplex

Use the [Realtime WebSocket API](https://developers.openai.com/api/docs/guides/realtime-conversations)
at `ws://127.0.0.1:8112/v1/realtime?model=MiniCPM-o-4_5`. The query must
match `--served-model-name` (default is the model directory name). The
[server command](README.md#start-the-server) exposes this single route.
Use the listener on loopback. It rejects browser Origin headers.
Use local audio and local mock tools.

## Run an SDK client

In a client environment with Python 3.10+ and libsndfile, run

```bash
python -m pip install 'openai>=2.8,<3' 'websockets>=15,<18' numpy scipy 'soundfile>=0.12'
python examples/duplex/realtime_client.py question.wav reply.wav --tail 10
python examples/duplex/realtime_client.py weather-question.wav weather-reply.wav --mock-weather
```

The [example](realtime_client.py) uses `AsyncOpenAI.realtime.connect`.
It streams a local recording in 20 ms packets while a second task writes
assistant audio. By default no tools are advertised. Use `--mock-weather`
with a recording that asks about the weather in a city. The example
reports rejected proposals without dispatching them. For valid calls it
logs the returned mock result and waits for its application to the model.
The output file must be new.
It contains assistant audio only, with gaps between responses removed.
The example keeps sending silence for ten seconds, then disconnects.
Increase `--tail` for a longer response. A socket close can cut off playout.

## Continuous audio

1. Wait for `session.created`. Send one `session.update` before sending media,
   and check the returned `session.updated` settings. The first audio append
   can also start a session with the default 24 kHz format and no functions.
   Slot admission happens at this point. A new socket is required to change
   the settings after admission.
2. Send JSON text messages. Each `input_audio_buffer.append.audio` is
   standard Base64 of mono signed PCM16 little-endian. Send the samples without a WAV header. Send at most one second per message.
   Pace the input independently of model output. The server converts
   24 kHz to 16 kHz with a stateful low-pass filter (2 ms group delay),
   runs onset detection every 20 ms and passes one second to the model
   at a time. Continue sending audio, including silence, while listening.
   `input_audio_buffer.clear` discards only the current unsubmitted unit.
3. Correlate `response.created`, output items and content parts by their IDs.
   Decode `response.output_audio.delta.delta` as Base64 PCM16LE at 24 kHz.
   Read text from `response.output_audio_transcript.delta`. Each response
   ends with `response.done`. A response can contain only a function call.
4. Use `response.cancel` with the active `response_id` to interrupt speech.
   Stop local playback and discard buffered audio for that response.
   A new speech onset can also interrupt the model. The server invalidates
   pending work for the cut epoch and emits a cancelled response. Already
   delivered audio cannot be recalled. Continue input on the same socket.
   Close the WebSocket to end the session.

Example client events after `session.created` (the audio is one silent sample)

```json
{"type":"session.update","event_id":"cfg","session":{"type":"realtime","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[{"type":"function","name":"get_weather","description":"Look up the mock weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}],"tool_choice":"auto"}}
```

```json
{"type":"input_audio_buffer.append","audio":"AAA="}
```

## Functions

Declare flat entries in `session.tools` as above. Use up to 24 functions
with at most 16 named scalar properties per function (string, number,
integer or boolean). Use `tool_choice: "auto"`. The client is responsible
for validating arguments, applying authorization and executing the function.
The example restricts execution to an in-process mock. A call arrives as
`response.function_call_arguments.done` with `name`, `call_id` and a JSON
string in `arguments`. Reply exactly once on the same socket. Substitute
the received ID in this example

```json
{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_from_event","output":"{\"status\":\"success\",\"temperature_c\":18}"}}
```

The output is a string. Structured results are decoded once. The local
mock includes `"status":"success"` inside the result so the 4.5 scheduler
can recognize a completed invocation and block identical follow-up calls
in the same turn. This is tool data. Realtime also accepts plain strings.
The server emits `conversation.item.added` when the reply enters the queue and
`conversation.item.done` after the model consumes it. Keep the microphone
clock running so the next unit can use the result. Duplicate, stale and
unknown call IDs are errors.

## SGLang-Omni interoperability

The optional native mode follows the
[Omni duplex client](https://github.com/sgl-project/sglang-omni/blob/3fb19979872df69b4e1f6bda8cdd3245bc2e469d/benchmarks/duplex/client.py).
Add `"sglang":{"interaction":"native"}` to the session and use 16 kHz
input for that client. Untyped Omni updates default to 16 kHz. Read the
effective settings under `session.updated.session.sglang.granted`.
This profile disables automatic server interruption as required by the
native grant. Explicit cancellation remains available.
Native clients can include `sglang.seq` (starting at zero) and
`sglang.t_start_ms` on audio appends. Times refer to accepted input samples.
A rejected packet does not advance the sequence. Native mode sends
`sglang.input_audio.accepted` and `sglang.unit.done` receipts. For finite
recordings send `sglang.input_audio.end`, keep handling calls through
`sglang.input_audio.drained`, then send `session.close` and wait for
`session.closed`. A partial final unit is padded.

## Image input

MiniCPM-o 4.5 in this backend is audio-only. It rejects image input.
For engines that advertise `image` in `input_modalities`, send a user
`conversation.item.create` message with one `input_image` part and an
inline `image_url` data URI. Alternatively use `sglang.input_image.append`
with Base64 `image` and `sglang.t_ms`. MiniCPM-o 5.5 accepts one image by default. Negotiate a larger input
stack, for example:

```json
{"type":"session.update","session":{"type":"realtime","sglang":{"interaction":"native","stack_frames":60},"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}}}}}
```

Use `session.updated.session.sglang.granted.input_image_format` to check
the accepted limit. Send frames in chronological order for the current
uncommitted one-second audio unit before the audio fills that unit:

```json
{"type":"sglang.input_image.append","image":"<base64 PNG or JPEG>","sglang":{"t_ms":0}}
{"type":"sglang.input_image.append","image":"<base64 PNG or JPEG>","sglang":{"t_ms":16.67}}
```

The extension accepts an integer `stack_frames` from 1 to 60. For each
nonempty unit the model receives the first image and, when there are
subsequent images, a chronological collage containing all of them. Larger
collages use resized cells to bound the encoder input. Image dimensions
must stay fixed. Use JPEG or PNG up to 512 KiB, 1280 pixels on the long side,
921600 pixels total and aspect ratio at most 8. Remote URLs are rejected.

## Scope and errors

This is the audio-output, continuously generating subset of Realtime.
The model controls listening and speaking. Manual commits,
`response.create`, text injection, arbitrary instructions, hot tool
changes, configurable VAD, sampling changes, history truncation and
session resume are unavailable. Unsupported fields or operations produce
an `error` event. Supply an `event_id` to correlate an error with its
request. Treat `admission_rejected` as a failed admission. On
`buffer_overflow` retry only the rejected packet, in order. Persisting
overload indicates that the server cannot keep up with the input clock.

## Replaying the transport checks

The WebSocket tests use a deterministic worker and run without weights.
To include the unmodified SGLang-Omni recorder and oracle, point
`FL_OMNI_DUPLEX_ROOT` at a local checkout of
`3fb19979872df69b4e1f6bda8cdd3245bc2e469d`. The test imports the
benchmark client only. The server has no Omni runtime dependency.
Use the `duplex` and `duplex-test` dependencies from this project.

```bash
FL_OMNI_DUPLEX_ROOT=/path/to/sglang-omni \
  python -m pytest -q tests/unit_tests/duplex/test_realtime.py -rs
```
