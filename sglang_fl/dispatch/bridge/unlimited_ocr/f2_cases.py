"""F2 signatures from the N10 4k C128 workload."""

from math import prod

from .policy import Case, tensor


def contiguous(dtype, *shape):
    return tensor(dtype, list(shape), [prod(shape[i + 1:]) for i in range(len(shape))])


def bf16(*shape):
    return contiguous("bfloat16", *shape)


def i64(*shape):
    return contiguous("int64", *shape)


CLIP_MLP = bf16(1, 257, 4096)
DECODE_ROWS = i64(128)

F2_CASES = (
    Case("clip_bicubic", "_upsample_bicubic2d_aa", "eager", [
        contiguous("float32", 1, 1024, 16, 16), [10, 10], False, None, None,
    ]),
    Case("decode_increment", "add_.Tensor", "eager", [DECODE_ROWS, 1, 1]),
    Case("decode_increment_tensor", "add_.Tensor", "eager", [DECODE_ROWS, i64(), 1]),
    Case("sam_gelu_global", "gelu", "eager", [bf16(1, 64, 64, 3072), "none"]),
    Case("clip_mul_global", "mul.Tensor", "eager", [CLIP_MLP, CLIP_MLP]),
    Case("clip_sigmoid_global", "sigmoid", "eager", [CLIP_MLP]),
    Case("rswa_sub_lengths", "sub.Tensor", "eager", [i64(128, 1), i64(128, 1), 1]),
    Case("sam_relpos_interpolate", "upsample_linear1d", "eager", [
        tensor("bfloat16", [1, 64, 127], [8128, 1, 64]), [79], False, None,
    ]),
    Case("prefill_argmax", "argmax", "eager", [contiguous("float32", 3, 129280), -1, False]),
    Case("vision_projection", "addmm", "eager", [
        bf16(1280), bf16(256, 2048), tensor("bfloat16", [2048, 1280], [1, 2048]), 1, 1,
    ]),
    Case("sam_relpos_bmm", "bmm", "eager", [
        bf16(14, 4200, 64), tensor("bfloat16", [14, 64, 14], [896, 1, 64]),
    ]),
    Case("prefill_router_mm", "mm", "eager", [
        bf16(18030, 1280), tensor("bfloat16", [1280, 64], [1, 1280]),
    ]),
    Case("decode_request_table", "_index_put_impl_", "eager", [
        contiguous("int32", 129, 32772), [DECODE_ROWS, DECODE_ROWS], contiguous("int32", 128),
        False, False,
    ]),
    Case("sam_relpos_index", "index.Tensor", "eager", [
        bf16(27, 64), [{**i64(14, 14), "device": "cpu"}],
    ]),
    Case("prefill_prompt_lengths", "index_copy_", "eager", [i64(129), 0, i64(3), i64(3)]),
    Case("clip_position_select", "index_select", "eager", [bf16(257, 1024), 0, i64(257)]),
)
