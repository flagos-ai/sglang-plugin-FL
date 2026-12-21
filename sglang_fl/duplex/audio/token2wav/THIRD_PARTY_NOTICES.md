# MiniCPM-o Token2wav

This directory maintains the inference components used by MiniCPM-o.
It does not include model weights.

## Sources

- Behavioral reference: `minicpmo-utils==1.0.6`, source distribution SHA-256
  `3b35de45a46db449079d96fc96723df4151ab8db319888016edfd9475f9406c3`.
- Flow, Conformer, DiT, HiFT, and prompt processing:
  [Step-Audio2](https://github.com/stepfun-ai/Step-Audio2), inspected at commit
  `76e272b56c3917a8d7188f18bbb5a65dfc8a0845` (Apache-2.0).
- Speech tokenizer: the modified S3Tokenizer V2 implementation distributed in
  the reference package, derived from
  [S3Tokenizer](https://github.com/xingchensong/S3Tokenizer) (Apache-2.0).
  In particular, its FSQ quantization, LayerNorm epsilon, and rotary precision
  are preserved; the separately published tokenizer is not an equivalent
  replacement.

Original copyright notices remain in the source files. The Apache-2.0 license
is included in `licenses/Apache-2.0.txt`.

## Additional HiFT Attributions

The HiFT layers identify the following sources. Their MIT notices are included:

- [HiFi-GAN](https://github.com/jik876/hifi-gan): `licenses/HiFi-GAN.txt`.
- [ParallelWaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN):
  `licenses/ParallelWaveGAN.txt`.
- [BigVGAN](https://github.com/NVIDIA/BigVGAN): `licenses/BigVGAN.txt`.
- [Snake](https://github.com/EdwardDixon/snake): `licenses/Snake.txt`.

## Additional Model Attributions

- The S3 tokenizer contains layers derived from
  [Whisper](https://github.com/openai/whisper). Its MIT notice is included in
  `licenses/Whisper.txt`.
- The DiT timestep embedding is derived from
  [GLIDE](https://github.com/openai/glide-text2im). Its MIT notice is included in
  `licenses/GLIDE.txt`.

## FL modifications

Derived from the MiniCPM-o components in sgl-project/sglang-omni
at commit 26735dde6d9b989e65d44aad5996bab3faf469ae under Apache-2.0.
FL retains the streaming neural layers and their license notices.
The local implementation uses native device tensors and session-owned
caches. It omits the stage scheduler, packed batch and graph infrastructure,
and training and nonstreaming APIs. The speaker reference and streaming
control flow are owned by this backend.
The FSQ layer now stores exact integer radix weights in a nonpersistent
buffer to avoid device-dependent integer exponentiation errors. Quantization
and digit accumulation still run on the model device.
