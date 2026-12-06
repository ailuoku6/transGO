"""Regular slices for the experimental exact local-attention stencil."""
import torch
from torch.nn import functional as F


def tiled_attention_with_slices(network, q, k, v):
    b, h, d = network.batch_size, network.heads, network.head_dim
    n, tile = network.board_size, 5
    grid = (n + tile - 1) // tile
    padded = grid * tile
    radius = network.net.config.window // 2
    patch = tile + 2 * radius
    def patches(x, halo):
        width = tile + 2 * halo
        # Keep every materialized tensor at rank <= 5 for Core ML.
        x = x[..., :-1].reshape(b, h * d, n, n)
        x = F.pad(x, (halo, padded - n + halo, halo, padded - n + halo))
        pieces = [x[..., row:row + width, col:col + width]
                  for row in range(0, padded, tile) for col in range(0, padded, tile)]
        return torch.stack(pieces, dim=2).reshape(b, h, d, grid * grid, width * width)

    qt = patches(q, 0).permute(0, 1, 3, 4, 2).reshape(b, h * grid * grid, tile * tile, d)
    kt = patches(k, radius).permute(0, 1, 3, 2, 4).reshape(b, h * grid * grid, d, patch * patch)
    vt = patches(v, radius).permute(0, 1, 3, 4, 2).reshape(b, h * grid * grid, patch * patch, d)
    weights = ((qt * d ** -0.5) @ kt) + network.tile_bias
    result = (weights.softmax(-1) @ vt).reshape(b, h, grid * grid, tile * tile, d)
    result = result.permute(0, 1, 4, 2, 3).reshape(b, h * d, grid * grid, tile, tile)
    rows = [torch.cat([result[:, :, row * grid + col] for col in range(grid)], dim=-1)
            for row in range(grid)]
    result = torch.cat(rows, dim=-2)[..., :n, :n].reshape(b, h, d, n * n)
    return torch.cat((result, v[..., -1:]), dim=-1).reshape(b, h * d, 1, n * n + 1)
