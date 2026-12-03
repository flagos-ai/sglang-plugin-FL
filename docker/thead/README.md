# DeepSeek V4.1 Prefill on T-Head PPU

Use an 810E SGLang build with the DeepSeek V4.1 model and the dense prefill
writer exposed by the V4.1 FullTopKIndexer. Install this plugin using the
SGLang plugin entry points. For the fused operator, add the tested operator
revision to the vendor environment.

```sh
python -m pip install --no-deps \
  'flaggems_sglang @ git+https://github.com/flagos-ai/FlagGems-sglang.git@81cf6a8f552a072099757d3b81b0304a14c128ae'
```

The W8A8 loader supplies the native fused projection with Q and KV scales in
weight order. It applies to the main DeepSeek V4.1 W8A8 INT8 model when the
fused scale parameter exists. Use the native `--enable-fp32-lm-head` option
when starting a model for Prefill precision comparisons.

For dense eager Prefill, retain the native
`SGLANG_PPU_PREFILL_SELECTION_FUSION=1` configuration on a runtime that
exposes that switch. The plugin uses the existing fused-op dispatch policy
for `dsv4_prefill_topk`. The wide variant accepts row-major candidate
columns of FP32 or BF16 scores, per-row causal lengths, and explicit
compressed-column-to-KV-slot metadata. It selects up to 512 entries with
stable column ordering and writes `-1` for unused outputs. The native writer
handles smaller widths, pruned blocks, flat layouts, and graph execution.

Run the plugin regression tests in the SGLang vendor environment.

```sh
python -m pytest -q \
  tests/unit_tests/platform/test_thead_dsv4_w8a8_qkv_scales.py \
  tests/unit_tests/platform/test_thead_dsv4_prefill_selection.py
```
