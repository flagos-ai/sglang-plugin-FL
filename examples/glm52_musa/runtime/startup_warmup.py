"""Register the GLM-5.2 concurrent warmup in SGLang's HTTP startup lifecycle."""

import asyncio
import logging
import os
import random
import sys


WARMUP_NAME = "glm52_1k_concurrent"
REQUESTS = 64
INPUT_TOKENS = 1024
OUTPUT_TOKENS = 32
STARTUP_SEED = 20261214
logger = logging.getLogger(__name__)


async def warmup_glm52(disaggregation_mode, manager):
    from sglang.srt.managers.io_struct import GenerateReqInput

    if disaggregation_mode != "null":
        raise ValueError("This startup warmup requires the standalone GLM-5.2 profile")
    generator = random.Random(STARTUP_SEED)
    prompts = [[generator.randrange(100, 30000) for _ in range(INPUT_TOKENS)] for _ in range(REQUESTS)]

    async def generate(input_ids):
        request = GenerateReqInput(
            input_ids=input_ids,
            sampling_params={"max_new_tokens": OUTPUT_TOKENS, "temperature": 0, "ignore_eos": True},
            stream=False,
        )
        result = None
        async for result in manager.generate_request(request):
            pass
        if result is None or result["meta_info"]["completion_tokens"] != OUTPUT_TOKENS:
            raise RuntimeError("A GLM-5.2 startup warmup request did not complete")

    await asyncio.wait_for(asyncio.gather(*(generate(prompt) for prompt in prompts)), timeout=300)
    cache = await manager.flush_cache(timeout_s=30)
    if not cache.success:
        raise RuntimeError(f"GLM-5.2 startup warmup could not flush the request cache: {cache.message}")
    logger.info("GLM52_STARTUP_WARMUP_DONE requests=%d input=%d output=%d",
                REQUESTS, INPUT_TOKENS, OUTPUT_TOKENS)


if __name__ == "__main__":
    from sglang.launch_server import prepare_server_args, run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    from sglang.srt.entrypoints.warmup import warmup

    warmup(WARMUP_NAME)(warmup_glm52)
    server_args = prepare_server_args([*sys.argv[1:], "--warmups", WARMUP_NAME])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
