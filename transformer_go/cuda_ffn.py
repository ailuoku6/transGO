"""Inference-only CUDA FFN fusion for explicitly selected transformer blocks."""
from types import MethodType

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _up_gate(x, weight, bias, output, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)
    first = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    second = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        indices = start * BLOCK_K + reduction
        inputs = tl.load(x + rows[:, None] * K + indices[None, :],
                         (rows[:, None] < M) & (indices[None, :] < K), 0)
        first_weight = tl.load(weight + columns[None, :] * K + indices[:, None],
                               (columns[None, :] < N) & (indices[:, None] < K), 0)
        second_weight = tl.load(weight + (columns[None, :] + N) * K + indices[:, None],
                                (columns[None, :] < N) & (indices[:, None] < K), 0)
        first += tl.dot(inputs, first_weight)
        second += tl.dot(inputs, second_weight)
    first_bias = tl.load(bias + columns, columns < N, 0).to(tl.float32)
    second_bias = tl.load(bias + columns + N, columns < N, 0).to(tl.float32)
    # Match autocast Linear rounding before SiLU and the gated product.
    first = (first + first_bias[None, :]).to(tl.float16).to(tl.float32)
    second = (second + second_bias[None, :]).to(tl.float16).to(tl.float32)
    gated = first / (1 + tl.exp(-first)) * second
    tl.store(output + rows[:, None] * N + columns[None, :], gated,
             (rows[:, None] < M) & (columns[None, :] < N))


@torch.library.triton_op("transformer_go_cuda::ffn_up_gate", mutates_args={})
def _fused_up_gate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    input_width = x.shape[-1]
    output_width = weight.shape[0] // 2
    rows = x.numel() // input_width
    output = torch.empty((*x.shape[:-1], output_width), dtype=x.dtype, device=x.device)
    torch.library.wrap_triton(_up_gate)[(triton.cdiv(rows, 32), triton.cdiv(output_width, 64))](
        x, weight, bias, output, rows, input_width, output_width, 32, 64, 32,
        num_warps=4, num_stages=3)
    return output


def _fused_block_forward(self, x, mask=None, neighbors=None):
    if neighbors is not None:
        return self._cuda_ffn_original_forward(x, mask, neighbors)
    if not torch.is_autocast_enabled("cuda") or not self.use_sdpa:
        return self._cuda_ffn_original_forward(x, mask)
    hidden = self.norm1(x)
    batch, tokens, width = hidden.shape
    heads = self.attention.num_heads
    qkv = F.linear(hidden, self.attention.in_proj_weight, self.attention.in_proj_bias)
    query, key, value = qkv.reshape(batch, tokens, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind(0)
    attended = F.scaled_dot_product_attention(
        query, key, value, attn_mask=None if mask is None else ~mask, dropout_p=0.0)
    attended = attended.transpose(1, 2).reshape(batch, tokens, width)
    x = x + self.attention.out_proj(attended)
    hidden = self.norm2(x).to(torch.float16)
    gated = _fused_up_gate(hidden, self._cuda_ffn_weight, self._cuda_ffn_bias)
    return x + self.down(gated)


def install_fused_ffn(model, layer_indices):
    """Install inference-only fusion on selected layers of an FP16 CUDA model."""
    indices = tuple(layer_indices)
    if not indices:
        return
    if any(index >= len(model.blocks) for index in indices):
        raise ValueError("CUDA fused FFN layer index exceeds model depth")
    for index in indices:
        block = model.blocks[index]
        if not hasattr(block, "_cuda_ffn_original_forward"):
            block._cuda_ffn_original_forward = block.forward
            block._cuda_ffn_weight = block.up.weight.detach().to(torch.float16).contiguous()
            block._cuda_ffn_bias = block.up.bias.detach().to(torch.float16).contiguous()
            block.forward = MethodType(_fused_block_forward, block)
