"""The IDWorld imagination head: ONE DiT that imagines, from the RGB tokens of a single backbone pass, the latent a frozen
teacher would compute on an imagined input (silhouette, head close-up, side view, back view, grey outfit).

  context   : DINOv2-S tokens of the frame (32 x 16 grid, 12 layers x 384 = 4608-d) + the student's human mask (1-d) -> d
  queries   : one learned query per target patch (+ the RGB token at the same body position for pose-preserving channels)
  trunk     : `depth` blocks of self-attention (queries), cross-attention (queries -> context), MLP; adaLN-Zero on a channel embedding
  output    : linear -> un-patchify -> small residual conv -> the teacher latent, normalised per channel (mean / std of the training set)

Same code and same hyper-parameters for every dataset; only the channel shapes (set by each dataset's teachers) differ.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

GRID = (32, 16)  # DINOv2-S token grid of a 448 x 224 input (patch 14)


class Block(nn.Module):
    """DiT block with adaLN-Zero: self-attention over the queries, cross-attention to the RGB context, MLP."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = [nn.LayerNorm(d, elementwise_affine=False) for _ in range(3)]
        self.nc = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.xattn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, ctx, e):
        """x: queries (b, n, d); ctx: context (b, 512, d); e: channel embedding (b, d)."""
        # adaLN-Zero: scale / shift / gate of each of the three sub-layers, from the channel embedding (zero at initialisation)
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.ada(e).unsqueeze(1).chunk(9, -1)
        kv = self.nc(ctx)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]  # self-attention over the queries
        h = self.n2(x) * (1 + s2) + b2
        x = x + g2 * self.xattn(h, kv, kv, need_weights=False)[0]  # cross-attention to the RGB context
        h = self.n3(x) * (1 + s3) + b3
        return x + g3 * self.mlp(h)


def patch_of(shape):
    """Patch size of a target: FoundationGait layer-2 maps (32 x 22) use one query per position; every other target uses 2 x 2."""
    return 1 if tuple(shape[1:]) == (32, 22) else 2


def person_box_grid(mask):
    """Sampling grid that maps each cell of a FoundationGait layer-2 map (32 x 22, computed on the 64 x 64 silhouette cut to 64 x 44)
    onto the 32 x 16 RGB token grid, through the person box found in the student's human mask (b, 1, 32, 16). Gait silhouettes are
    cropped to the person's height and centred, so the box gives the scale and the horizontal centre. -> (b, 32, 22, 2) in [-1, 1].
    """
    person = mask[:, 0] > 0.5
    dev = mask.device
    rows = person.any(2)  # (b, 32) token rows that contain the person
    col_mass = person.sum(1).float()  # (b, 16) person tokens per column
    row_idx = torch.arange(32, device=dev)
    col_idx = torch.arange(16, device=dev).float()
    # person box in RGB pixels of the 256 x 128 frame (one token = 8 x 8 pixels)
    top = torch.where(rows, row_idx, 99).min(1).values.float() * 8
    bottom = (torch.where(rows, row_idx, -1).max(1).values.float() + 1) * 8
    x_centre = (col_mass * (8 * col_idx + 4)).sum(1) / col_mass.sum(1).clamp(min=1)
    empty = ~rows.any(1)
    top[empty], bottom[empty], x_centre[empty] = 0.0, 256.0, 64.0
    scale = (bottom - top) / 64  # RGB pixels per silhouette pixel
    v = row_idx.float() * 2 + 1  # cell centres (rows) in the 64 x 64 silhouette
    u = 10 + torch.arange(22, device=dev).float() * 2 + 1  # cell centres (columns) in the uncut 64 x 64 silhouette
    y = top[:, None] + v[None] * scale[:, None]
    x = x_centre[:, None] + (u[None] - 32) * scale[:, None]
    grid_x = (x / 128 * 2 - 1)[:, None, :].expand(-1, 32, -1)
    grid_y = (y / 256 * 2 - 1)[:, :, None].expand(-1, -1, 22)
    return torch.stack([grid_x, grid_y], -1)


class Imaginer(nn.Module):
    """Parameter names (ctx, cpos, cemb, q0, al, blocks, norm, ada, out, refine) are those of the released checkpoints."""

    def __init__(self, shapes, aligned=(), d=512, depth=8, heads=8, ctx_dim=4609):
        """shapes: {channel: (C, H, W)} of the teacher latents; aligned: channels whose queries start from the RGB token at the same
        body position (pose-preserving targets: silhouette, grey outfit); the others (views, head) use cross-attention only.
        """
        super().__init__()
        self.names = list(shapes)
        self.shapes = {m: tuple(s) for m, s in shapes.items()}
        self.aligned = set(aligned)
        self.d = d
        P = {m: patch_of(s) for m, s in self.shapes.items()}
        self.P = P  # patch size per channel
        self.ctx = nn.Linear(ctx_dim, d)  # context projection
        self.cpos = nn.Parameter(torch.zeros(1, GRID[0] * GRID[1], d))  # context position embedding
        nn.init.trunc_normal_(self.cpos, std=0.02)
        self.cemb = nn.Embedding(len(self.names), d)  # channel embedding (adaLN-Zero condition)
        self.q0 = nn.ParameterDict(  # one learned query per target patch
            {
                m: nn.Parameter(torch.randn(1, (h // P[m]) * (w // P[m]), d) * 0.02)
                for m, (c, h, w) in self.shapes.items()
            }
        )
        self.al = nn.ModuleDict({m: nn.Linear(d, d) for m in self.names if m in self.aligned})  # RGB token -> query
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.ada = nn.Linear(d, 2 * d)  # adaLN-Zero of the output layer
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.out = nn.ModuleDict({m: nn.Linear(d, c * P[m] * P[m]) for m, (c, h, w) in self.shapes.items()})
        self.refine = nn.ModuleDict(  # residual 3 x 3 conv refinement after un-patchify
            {
                m: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))
                for m, (c, h, w) in self.shapes.items()
            }
        )
        for m in self.names:  # zero-initialised output and refinement
            nn.init.zeros_(self.out[m].weight)
            nn.init.zeros_(self.out[m].bias)
            nn.init.zeros_(self.refine[m][2].weight)
            nn.init.zeros_(self.refine[m][2].bias)

    def context(self, tokens, mask):
        """tokens (b, 4608, 32, 16), human mask (b, 1, 32, 16) -> context (b, 512, d); computed once and shared by every channel."""
        c = rearrange(torch.cat([tokens, mask], 1), 'b c h w -> b (h w) c')
        return self.ctx(c) + self.cpos

    def aligned_queries(self, ctx, m, mask):
        """The RGB context token at the same body position as each target patch (pose-preserving channels).
        Silhouette map: the token grid sampled through the person box; 64 x 32 human-space targets: 2 x 2 patches = the token grid, 1:1.
        """
        x = rearrange(ctx, 'b (h w) d -> b d h w', h=GRID[0])
        if tuple(self.shapes[m][1:]) == (32, 22):
            grid = person_box_grid(mask).float()
            x = F.grid_sample(x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False).to(ctx.dtype)
        return self.al[m](rearrange(x, 'b d h w -> b (h w) d'))

    def forward(self, ctx, m, mask):
        """-> normalised imagined latent of channel m, (b, C, H, W)."""
        C, H, W = self.shapes[m]
        p = self.P[m]
        b = ctx.shape[0]
        queries = self.q0[m].expand(b, -1, -1)
        if m in self.aligned:
            queries = queries + self.aligned_queries(ctx, m, mask)
        channel_id = torch.full((b,), self.names.index(m), device=ctx.device, dtype=torch.long)
        e = self.cemb(channel_id).to(ctx.dtype)
        for block in self.blocks:
            queries = block(queries, ctx, e)
        scale, shift = self.ada(e).unsqueeze(1).chunk(2, -1)
        y = self.out[m](self.norm(queries) * (1 + scale) + shift)
        y = rearrange(y, 'b (h w) (c p q) -> b c (h p) (w q)', h=H // p, w=W // p, p=p, q=p)  # un-patchify
        return y + self.refine[m](y)
