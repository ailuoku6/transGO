"""Channel-first Transformer export for ANE; identical learned parameters."""
import torch
from torch.nn import functional as F
from transformer_go.coreml import ExportNetwork


class ChannelFirstNetwork(ExportNetwork):
    def __init__(self, model, board_size, batch_size=1, *, split_projections=False):
        super().__init__(model, board_size, batch_size)
        self.split_projections = split_projections

    def linear(self, x, layer):
        return F.conv2d(x, layer.weight[:, :, None, None], layer.bias)

    def norm(self, x, layer):
        # Preserve the original LayerNorm operator and its rounding. Keeping
        # convolutions in B,C,1,T still improves ANE execution despite these
        # transposes, without manually changing variance accumulation.
        return layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, features):
        b, d, t = self.batch_size, self.net.config.width, self.tokens
        x = self.net.stem(self.net.masked_features(features)).reshape(b, d, 1, t - 1) + self.position.T[None, :, None, :]
        x = torch.cat((x, self.net.pass_token.transpose(1, 2).unsqueeze(2).expand(b, -1, -1, -1)), dim=-1)
        for index, block in enumerate(self.net.blocks):
            h = self.norm(x, block.norm1)
            if self.split_projections:
                # Independent output channels use the same dot products, but
                # avoid materializing and splitting a concatenated activation.
                q, k, v = [F.conv2d(h, weight[:, :, None, None], bias) for weight, bias in zip(
                    block.attention.in_proj_weight.chunk(3, 0), block.attention.in_proj_bias.chunk(3, 0))]
            else:
                q, k, v = F.conv2d(h, block.attention.in_proj_weight[:, :, None, None], block.attention.in_proj_bias).chunk(3, 1)
            q = q.reshape(b, self.heads, self.head_dim, t).transpose(-2, -1)
            k = k.reshape(b, self.heads, self.head_dim, t)
            v = v.reshape(b, self.heads, self.head_dim, t).transpose(-2, -1)
            weights = (q * self.head_dim ** -0.5) @ k
            if (index + 1) % self.net.config.global_every:
                weights = weights + self.attention_bias
            h = (weights.softmax(-1) @ v).transpose(-2, -1).reshape(b, d, 1, t)
            x = x + self.linear(h, block.attention.out_proj)
            h = self.norm(x, block.norm2)
            if self.split_projections:
                a, c = [F.conv2d(h, weight[:, :, None, None], bias) for weight, bias in zip(
                    block.up.weight.chunk(2, 0), block.up.bias.chunk(2, 0))]
            else:
                a, c = self.linear(h, block.up).chunk(2, 1)
            x = x + self.linear(F.silu(a) * c, block.down)
        x = self.norm(x, self.net.norm)
        pooled = (x.mean(-1, keepdim=True) if self.net.config.pooling == "mean" else
                  self.net.pool(x.squeeze(2).transpose(1,2))[:,:,None,None])
        score = self.linear(pooled, self.net.score).flatten(1)
        value = self.linear(F.silu(self.linear(pooled, self.net.value[0])), self.net.value[2]).flatten(1)
        return (self.linear(x, self.net.policy).reshape(b, t), value, score[:, 0], score[:, 1].clamp(-8, 8),
                self.linear(x[..., :-1], self.net.ownership).squeeze(2).transpose(1, 2).reshape(b, self.board_size, self.board_size, 3),
                F.softplus(self.linear(pooled, self.net.moves).reshape(b)))
