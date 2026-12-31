"""Compare SAIL C4 selection and page mapping with stable CPU argsort."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.sail_stable_c4 import try_stable_c4
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "Requires a SAIL PPU")
class TestStableC4(unittest.TestCase):
    def test_selection(self):
        lengths = [0, 511, 512, 513, 1024, 2048, 2049, 2304, 2305, 8192, 8256, 9216]
        rows = len(lengths)
        rng = torch.Generator().manual_seed(123)
        table = torch.randperm(rows * 146, generator=rng).int().view(rows, 146)
        table_gpu = table.cuda()[:, :144]
        for dtype in (torch.float32, torch.bfloat16):
            scores = torch.randint(-5, 6, (rows, 9220), generator=rng).to(dtype)
            scores[4].zero_()
            scores[4, ::2] = -0.0
            scores[5, 12:15] = torch.tensor([torch.nan, torch.inf, -torch.inf])
            x = scores.cuda()[:, :9216]
            for prefill in (False, True):
                starts = (
                    torch.arange(rows, dtype=torch.int32)
                    if prefill
                    else torch.zeros(rows, dtype=torch.int32)
                )
                starts[-1] = 0
                ends = starts + torch.tensor(lengths, dtype=torch.int32)
                expected = torch.full((rows, 512), -1, dtype=torch.int32)
                mapped = expected.clone()
                for r, n in enumerate(lengths):
                    values = scores[r, starts[r] : ends[r]].float()
                    idx = (
                        torch.argsort(values, descending=True, stable=True)[:512]
                        .sort()
                        .values
                    )
                    expected[r, : len(idx)] = idx
                    mapped[r, : len(idx)] = table[r, idx // 64] * 64 + idx % 64
                result = torch.empty_like(mapped, device="cuda")
                for raw in (None, torch.empty_like(result)):
                    result.fill_(-2)
                    self.assertTrue(
                        try_stable_c4(
                            x,
                            starts.cuda() if prefill else None,
                            ends.cuda(),
                            table_gpu,
                            result,
                            64,
                            raw,
                        )
                    )
                    torch.testing.assert_close(result.cpu(), mapped)
                    if raw is not None:
                        torch.testing.assert_close(raw.cpu(), expected)
                self.assertFalse(
                    try_stable_c4(x, None, ends.cuda(), table_gpu, result, 32)
                )


if __name__ == "__main__":
    unittest.main()
