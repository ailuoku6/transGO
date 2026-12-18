import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import ModelConfig


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * 8)
        self.down = nn.Linear(width * 4, width)
        self.use_sdpa = False

    def forward(self, x, mask=None, neighbors=None):
        h = self.norm1(x)
        if neighbors is not None:
            batch, tokens, width = h.shape
            heads = self.attention.num_heads
            qkv = F.linear(h, self.attention.in_proj_weight, self.attention.in_proj_bias)
            q, k, v = qkv.reshape(batch,tokens,3,heads,width//heads).permute(2,0,3,1,4).unbind(0)
            ids, valid = neighbors
            # Bound the temporary gathers. Pass attends only to itself.
            parts = []
            for start in range(0,tokens,32):
                ix = ids[start:start+32]
                scores = (q[:,:,start:start+32,None,:] * k[:,:,ix,:]).sum(-1) * (width//heads)**-.5
                weights = scores.masked_fill(~valid[start:start+32], -torch.inf).softmax(-1)
                parts.append((weights[...,None] * v[:,:,ix,:]).sum(-2))
            attended = torch.cat(parts,2).transpose(1,2).reshape(batch,tokens,width)
            x = x + self.attention.out_proj(attended)
        elif self.use_sdpa:
            batch, tokens, width = h.shape
            heads = self.attention.num_heads
            qkv = F.linear(h, self.attention.in_proj_weight, self.attention.in_proj_bias)
            q, k, v = qkv.reshape(batch, tokens, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind(0)
            # MHA True means blocked; SDPA True means allowed. Pass stays isolated.
            allowed = None if mask is None else ~mask
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
            attended = attended.transpose(1, 2).reshape(batch, tokens, width)
            x = x + self.attention.out_proj(attended)
        else:
            x = x + self.attention(h, h, h, attn_mask=mask, need_weights=False)[0]
        a, b = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(a) * b)


class PolicyValueNet(nn.Module):
    """Dynamic board size; local attention masks alternate with full attention.

    Local attention uses dense masks by default and optional gathered windows.
    All MPS operations use float32 to avoid backend-specific AMP/float64 failures.
    Value class order: loss, draw, win, from the player to move's perspective.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.width
        self.stem = nn.Conv2d(config.channels, d, 3, padding=1)
        # Also enforce the mask for direct callers supplying pre-expanded arrays.
        mask = None
        if config.channels == 31 and not config.move_hints:
            mask = torch.ones(1, 31, 1, 1)
            mask[:, [27, 28, 30]] = 0
        self.register_buffer("input_mask", mask, persistent=False)
        self.position = nn.Linear(6, d, bias=False)
        self.pass_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(Block(d, config.heads) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.policy = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3))
        self.score = nn.Linear(d, 2)
        self.ownership = nn.Linear(d, 3)
        self.moves = nn.Linear(d, 1)
        # Geometry has no learned state. Keep it out of checkpoint/state_dict
        # while reusing device tensors throughout a training phase.
        self.register_buffer("_coordinates", None, persistent=False)
        self.register_buffer("_local_mask", None, persistent=False)
        self._geometry_key = None
        self.register_buffer("_indices", None, persistent=False)
        self.register_buffer("_valid", None, persistent=False)
        if config.pooling == "attention":
            self.pool_query = nn.Linear(d,1,bias=False)
            nn.init.zeros_(self.pool_query.weight)
        elif config.pooling == "mean_max":
            self.pool_max = nn.Linear(d,d,bias=False)
            nn.init.zeros_(self.pool_max.weight)

    def masked_features(self, features):
        return features if self.input_mask is None else features * self.input_mask

    def _geometry(self, features):
        n = features.shape[-1]
        key = (n, features.device, features.dtype, self.config.window)
        if self._geometry_key != key:
            # A cache first built during inference must remain usable by
            # autograd later (position.weight needs the coordinates).
            with torch.inference_mode(False), torch.no_grad():
                axis = torch.linspace(-1, 1, n, device=features.device, dtype=features.dtype)
                row, col = torch.meshgrid(axis, axis, indexing="ij")
                self._coordinates = torch.stack(
                    [row, col, (math.pi*row).sin(), (math.pi*row).cos(),
                     (math.pi*col).sin(), (math.pi*col).cos()], dim=-1).reshape(n*n, 6)
                ij = torch.arange(n, device=features.device)
                rr, cc = torch.meshgrid(ij, ij, indexing="ij")
                points = torch.stack([rr.flatten(), cc.flatten()], dim=1)
                distant = (points[:, None] - points[None, :]).abs().amax(-1) > self.config.window // 2
                mask = torch.zeros(n*n+1, n*n+1, dtype=torch.bool, device=features.device)
                mask[:-1, :-1] = distant
                # Pass cannot become a global shortcut on local-only blocks.
                mask[-1, :-1] = True
                mask[:-1, -1] = True
                self._local_mask = mask
                if self.config.sparse_local:
                    count = min(n*n, self.config.window**2)
                    self._indices = mask.int().argsort(dim=1)[:,:count].contiguous()
                    self._valid = ~mask.gather(1, self._indices)
            self._geometry_key = key
        return self._coordinates, self._local_mask

    def forward(self, features, legal_mask=None):
        b, _, n, m = features.shape
        if n != m or features.shape[1] != self.config.channels:
            raise ValueError("expected configured channels and square geometry")
        coords, local_mask = self._geometry(features)
        stem = self.stem(self.masked_features(features)).flatten(2).transpose(1, 2)
        position = self.position(coords)
        # Keep the residual stream in FP32 under CUDA AMP. Attention and MLP
        # matmuls still use Tensor Cores, without rounding every residual sum.
        if features.is_cuda and torch.is_autocast_enabled("cuda"):
            x = stem.float() + position.float()
        else:
            x = stem + position
        token = self.pass_token.to(x.dtype) if self.blocks[0].use_sdpa else self.pass_token
        x = torch.cat([x, token.expand(b, -1, -1)], dim=1)
        for i, block in enumerate(self.blocks):
            local = (i+1) % self.config.global_every != 0
            neighbors = (self._indices,self._valid) if local and self.config.sparse_local else None
            if neighbors is None:
                x = block(x, local_mask if local else None)
            else:
                x = block(x, local_mask, neighbors)
        if features.is_cuda and torch.is_autocast_enabled("cuda"):
            # Small output heads are sensitive to rounding in peaked policies.
            # Keep them in FP32 while the expensive trunk matmuls use AMP.
            with torch.autocast("cuda", enabled=False):
                return self._heads(x.float(), legal_mask, b, n)
        return self._heads(x, legal_mask, b, n)

    def pool(self, x):
        if self.config.pooling == "attention":
            return (self.pool_query(x).softmax(1) * x).sum(1)
        pooled = x.mean(1)
        if self.config.pooling == "mean_max":
            pooled = pooled + self.pool_max(x.amax(1))
        return pooled

    def _heads(self, x, legal_mask, b, n):
        x = self.norm(x)
        pooled = self.pool(x)
        logits = self.policy(x).squeeze(-1)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.bool(), float("-inf"))
        score = self.score(pooled)
        return {"policy_logits": logits, "value_logits": self.value(pooled),
                "score_mean": score[:, 0], "score_logvar": score[:, 1].clamp(-8, 8),
                "ownership_logits": self.ownership(x[:, :-1]).reshape(b, n, n, 3),
                "moves_left": F.softplus(self.moves(pooled).squeeze(-1))}
