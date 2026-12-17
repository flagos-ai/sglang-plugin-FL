"""Opt-in Unlimited-OCR ATen routes for the pinned SGLang/MUSA runtime."""


def register():
    from .runtime import register as register_routes

    register_routes()


def register_f3():
    """Install the qualified OCR custom routes after the F2 ATen routes."""
    from .. import (
        unlimited_ocr_gateup, unlimited_ocr_sam_relpos,
        unlimited_ocr_topk_native, unlimited_ocr_req_to_token,
    )

    for bridge in (unlimited_ocr_gateup, unlimited_ocr_sam_relpos,
                   unlimited_ocr_topk_native, unlimited_ocr_req_to_token):
        bridge.register()

    import os

    if os.getenv("SGLANG_FL_OCR_OP001") == "1":
        from .. import unlimited_ocr_copy_from

        unlimited_ocr_copy_from.register()
    if os.getenv("SGLANG_FL_OCR_OP002") == "1":
        from .. import unlimited_ocr_foreach_copy

        unlimited_ocr_foreach_copy.register()
    if os.getenv("SGLANG_FL_OCR_OP003_006") == "1":
        from .. import unlimited_ocr_aten_003_006

        unlimited_ocr_aten_003_006.register()
    if os.getenv("SGLANG_FL_OCR_SPARSE_MIN_TOKENS") == "1":
        from .. import unlimited_ocr_sparse_min_tokens

        unlimited_ocr_sparse_min_tokens.register()
    if os.getenv("SGLANG_FL_OCR_SAM_NECK_LAYER_NORM") == "1":
        from .. import unlimited_ocr_sam_neck_layer_norm

        unlimited_ocr_sam_neck_layer_norm.register()
    if os.getenv("SGLANG_FL_OCR_RSWA_REPLAY_INDICES") == "1":
        from .. import unlimited_ocr_rswa_replay_indices

        unlimited_ocr_rswa_replay_indices.register()
