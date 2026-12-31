"""Stable position-ordered C4 top-512 and page mapping for SAIL."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "sail_stable_c4",
        cuda_files=["attention/sail_stable_c4.cuh"],
        cuda_wrappers=[
            ("fp32", "StableC4Float::run"),
            ("bf16", "StableC4Bfloat::run"),
        ],
    )


def try_stable_c4(scores, start, end, table, out, page_size, raw=None):
    """Use existing indexer metadata. Return False for unsupported layouts."""
    if (
        page_size != 64
        or scores.ndim != 2
        # Graph capture pads a 32K context by at least one C4 page.
        or scores.size(1) > 9216
        or scores.dtype not in (torch.bfloat16, torch.float32)
        or out.shape != (scores.size(0), 512)
        or scores.stride(1) != 1
        or table.stride(1) != 1
        or not out.is_contiguous()
        or not end.is_contiguous()
        or (start is not None and not start.is_contiguous())
        or (raw is not None and not raw.is_contiguous())
    ):
        return False
    if scores.size(0):
        fn = _module().bf16 if scores.dtype == torch.bfloat16 else _module().fp32
        fn(scores, start, end, table, out, raw)
    return True
