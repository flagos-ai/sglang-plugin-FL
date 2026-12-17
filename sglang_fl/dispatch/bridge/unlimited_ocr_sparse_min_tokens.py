"""SGLang plugin bridge for compact min_tokens state and FlagGems dispatch."""

import logging

import torch
import torch.nn.functional as F


logger = logging.getLogger(__name__)
TARGET = "sglang.srt.sampling.penaltylib.min_new_tokens.BatchedMinNewTokensPenalizer"
STATE = ("min_new_tokens", "flagos_stop_ids", "len_output_tokens")
FAST_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def prepare(self):
    orch = self.orchestrator
    reqs = orch.reqs()
    vocab = orch.vocab_size
    stop_rows = [
        sorted(
            (req.sampling_params.stop_token_ids or set())
            | (req.tokenizer.additional_stop_token_ids or set())
            | {req.tokenizer.eos_token_id}
        )
        for req in reqs
    ]
    if any(row and (row[0] < 0 or row[-1] > vocab) for row in stop_rows):
        raise IndexError("stop token ID outside the vocabulary")
    width = max(map(len, stop_rows), default=0)
    padded = [row + [vocab] * (width - len(row)) for row in stop_rows]
    self.flagos_stop_ids = torch.tensor(
        padded, dtype=torch.int32, device=orch.device
    ).reshape(len(reqs), width)
    self.min_new_tokens = torch.tensor(
        [req.sampling_params.min_new_tokens for req in reqs],
        dtype=torch.int32, device=orch.device,
    ).reshape(-1, 1)
    self.len_output_tokens = torch.zeros_like(self.min_new_tokens)


def apply(self, logits):
    ids = self.flagos_stop_ids
    if logits.device.type == "musa" and logits.dtype in FAST_DTYPES:
        from flaggems_sglang.ops.ocr_sparse_min_tokens import apply_sparse_min_tokens

        apply_sparse_min_tokens(logits, ids, self.min_new_tokens, self.len_output_tokens)
        return

    # Retain the original arithmetic for other devices and logit dtypes.
    rows, vocab = logits.shape
    dense = torch.zeros((rows, vocab + 1), dtype=torch.float32, device=logits.device)
    dense.scatter_add_(1, ids.long(), torch.full_like(ids, -torch.inf, dtype=torch.float32))
    active = self.len_output_tokens < self.min_new_tokens
    torch.where(active, (logits + dense[:, :vocab]).to(logits.dtype), logits, out=logits)


def filter_batch(self, keep_indices):
    for name in STATE:
        setattr(self, name, getattr(self, name)[keep_indices])


def merge(self, their):
    left, right = self.flagos_stop_ids, their.flagos_stop_ids
    width = max(left.shape[1], right.shape[1])
    vocab = self.orchestrator.vocab_size
    if left.shape[1] < width:
        left = F.pad(left, (0, width - left.shape[1]), value=vocab)
    if right.shape[1] < width:
        right = F.pad(right, (0, width - right.shape[1]), value=vocab)
    self.flagos_stop_ids = torch.cat((left, right), dim=0)
    self.min_new_tokens = torch.cat((self.min_new_tokens, their.min_new_tokens), dim=0)
    self.len_output_tokens = torch.cat((self.len_output_tokens, their.len_output_tokens), dim=0)


def teardown(self):
    for name in STATE:
        if hasattr(self, name):
            delattr(self, name)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for name, hook in (
        ("_prepare", prepare),
        ("_apply", apply),
        ("_filter", filter_batch),
        ("_merge", merge),
        ("_teardown", teardown),
    ):
        HookRegistry.register(f"{TARGET}.{name}", hook, HookType.REPLACE)
    logger.info("FlagGems sparse min_tokens hooks registered")
