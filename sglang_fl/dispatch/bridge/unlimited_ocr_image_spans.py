"""Use the image intervals already supplied by the Unlimited-OCR processor."""

import logging
from pathlib import Path

import torch
from flaggems_sglang.ops.ocr_image_spans import scatter_image_spans


LOG = logging.getLogger(__name__)
MODEL = "sglang.srt.models.unlimited_ocr.UnlimitedOCRForCausalLM"
METADATA = "_flagos_ocr_image_span"
_verification_marker = Path("/ocr-evidence/verify-op039")


def mark_padded_image_span(original, model, input_ids, mm_inputs):
    from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE

    padded = original(model, input_ids, mm_inputs)
    setattr(mm_inputs, METADATA, None)
    if mm_inputs.im_token_id is None or len(mm_inputs.mm_items) != 1:
        return padded
    item = mm_inputs.mm_items[0]
    if (not item.is_image() or item.precomputed_embeddings is not None
            or not item.offsets or len(item.offsets) != 1
            or item.pad_value < MM_PAD_SHIFT_VALUE):
        return padded
    first, last = item.offsets[0]
    if (0 <= first <= last < len(padded)
            and max(padded[:first], default=-1) < MM_PAD_SHIFT_VALUE
            and max(padded[last + 1:], default=-1) < MM_PAD_SHIFT_VALUE):
        # Pad input tokens writes item.pad_value to every row in [first, last].
        setattr(mm_inputs, METADATA, (first, last, item.pad_value, len(padded)))
    return padded


def get_image_spans(mm_inputs, prefixes, seq_lens, input_count):
    if not (len(mm_inputs) == len(prefixes) == len(seq_lens)) or any(prefixes):
        return None
    items, spans, offsets = [], [], []
    token_start = 0
    for mm, seq_len in zip(mm_inputs, seq_lens):
        marked = getattr(mm, METADATA, None)
        if marked is None or len(mm.mm_items) != 1:
            return None
        first, last, pad, padded_len = marked
        item = mm.mm_items[0]
        if (seq_len != padded_len or not item.is_image() or item.precomputed_embeddings is not None
                or item.pad_value != pad or not item.offsets or len(item.offsets) != 1
                or tuple(item.offsets[0]) != (first, last)):
            return None
        items.append(item)
        offsets.append([(first, last)])
        spans.append((token_start + first, token_start + last + 1))
        token_start += seq_len
    # The generic caller filters out text-only requests, so the entire packed
    # tensor must be accounted for before offsets can be used.
    if not items or token_start != input_count:
        return None
    return items, spans, offsets


def native_indices_for_verification(input_ids, items, spans):
    global _verification_marker
    if _verification_marker is None:
        return None
    if not _verification_marker.is_file():
        _verification_marker = None
        return None
    placeholder_ids = input_ids.new_tensor([item.pad_value for item in items])
    native_indices = torch.where(torch.isin(input_ids, placeholder_ids))[0]
    expected_indices = [i for first, stop in spans for i in range(first, stop)]
    if native_indices.tolist() != expected_indices:
        raise RuntimeError("OP039 image spans differ from native nonzero")
    return native_indices


def embed_image_spans(original, mm_inputs_list, extend_prefix_lens, extend_seq_lens, input_ids,
                      input_embedding, multimodal_model=None, data_embedding_func_mapping=None,
                      placeholder_tokens=None, use_deepstack=None):
    from sglang.srt.managers import mm_utils
    from sglang.srt.models.unlimited_ocr import UnlimitedOCRForCausalLM

    plan = None
    if (type(multimodal_model) is UnlimitedOCRForCausalLM and mm_inputs_list
            and input_ids.device.type == "musa" and input_ids.ndim == 1
            and not data_embedding_func_mapping and not placeholder_tokens and not use_deepstack):
        plan = get_image_spans(mm_inputs_list, extend_prefix_lens, extend_seq_lens, input_ids.numel())
    if plan is not None:
        items, spans, offsets = plan
        count = sum(stop - first for first, stop in spans)
        embedding, ids = mm_utils._get_chunked_prefill_embedding(
            multimodal_model.get_image_feature, items, list(range(len(items) + 1)),
            extend_prefix_lens, extend_seq_lens, offsets, input_ids,
        )
        if (ids is input_ids and embedding is not None
                and embedding.shape == (count, input_embedding.embedding_dim)):
            check = native_indices_for_verification(input_ids, items, spans)
            input_ids.clamp_(min=0, max=input_embedding.num_embeddings - 1)
            input_embeds = input_embedding(input_ids)
            embedding = embedding.to(device=input_embeds.device, dtype=input_embeds.dtype)
            if check is not None:
                reference = input_embeds.clone()
                reference[check] = embedding
            if input_embeds.is_contiguous() and embedding.is_contiguous():
                scatter_image_spans(input_embeds, embedding, spans)
            else:
                position = 0
                for first, stop in spans:
                    count = stop - first
                    input_embeds[first:stop].copy_(embedding[position:position + count])
                    position += count
            if check is not None:
                if not torch.equal(input_embeds, reference):
                    raise RuntimeError("OP039 visual embedding scatter differs from the native result")
                LOG.info("OCR OP039 verified spans=%s, packed_tokens=%d", spans, input_ids.numel())
            return input_embeds, {}

    return original(mm_inputs_list, extend_prefix_lens, extend_seq_lens, input_ids,
                    input_embedding, multimodal_model, data_embedding_func_mapping,
                    placeholder_tokens, use_deepstack or {})


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(f"{MODEL}.pad_input_ids", mark_padded_image_span, HookType.AROUND)
    HookRegistry.register("sglang.srt.managers.mm_utils.embed_mm_inputs", embed_image_spans,
                          HookType.AROUND)
