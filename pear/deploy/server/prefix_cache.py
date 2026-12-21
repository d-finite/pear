import os

import vllm

from pear.models.kernels import DeployKernels


class MultimodalBlockHash:
    """Hash a block completed during decode with the same images as during prefill."""

    @staticmethod
    def install() -> None:
        if vllm.__version__ != "0.28.0" or not os.environ.get(DeployKernels.ENV):
            return

        from vllm.multimodal.utils import get_mm_features_in_window
        from vllm.v1.core import kv_cache_utils

        generate = kv_cache_utils.generate_block_hash_extra_keys

        def generate_block_hash_extra_keys(request, start_token_idx, end_token_idx, start_mm_idx):
            # vLLM 0.28 starts at the last image (-1), but both cameras can share the block (vllm-project/vllm#51694).
            if start_mm_idx == -1 and request.mm_features:
                last = request.mm_features[-1].mm_position
                if last.offset + last.length > start_token_idx:
                    start_mm_idx, _ = get_mm_features_in_window(request.mm_features, start_token_idx, end_token_idx)
            return generate(request, start_token_idx, end_token_idx, start_mm_idx)

        kv_cache_utils.generate_block_hash_extra_keys = generate_block_hash_extra_keys
