# Introduction

MiniCPM-o 4.5 serves full-duplex speech through the OpenAI Realtime WebSocket
on one accelerator with the FlagOS SGLang plugin.

# User Guide

## Operation Steps

Use SGLang 1.0.0 with FlagGems and the [duplex dependencies](BENCHMARK.md#environment).
Set `MODEL` to a local [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5)
checkpoint.

### Start the Server

```bash
python -m pip install --no-deps .
sglang serve --model-type fl-duplex --model-path "$MODEL" \
  --served-model-name MiniCPM-o-4_5 --host 127.0.0.1 --port 8112 \
  --attention-backend triton --graph --greedy
```

## Service Invocation

### Invocation Script

```bash
python -m pip install 'openai>=2.8,<3' 'websockets>=15,<18' numpy scipy 'soundfile>=0.12'
python examples/duplex/realtime_client.py question.wav reply.wav --tail 10
```

Connect to `ws://127.0.0.1:8112/v1/realtime?model=MiniCPM-o-4_5`.
See [Realtime audio and functions](REALTIME.md) and [FDB-v3 evaluation](BENCHMARK.md#replay-the-official-v3-release).
