"""Independent Muse Glimmer Vision oracle, evaluated entirely in raster order.

Run python -m tools.reference.muse_glimmer_1_5_30b.vision FIXTURES. Raw .u8
inputs contain Pillow 12.1.1 RGB Lanczos patches [T,H,W,2,3,14,14]. Output
.f32 is the projected, normalized feature matrix in placeholder order.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .config import DEFAULT_CHECKPOINT

GRIDS = {"ramp": (32, 32), "odd": (34, 54), "contrast": (72, 108),
         "medium": (64, 64), "maximum": (128, 128), "single": (8, 12),
         "movie": (24, 38), "batch": (32, 32)}


def weights(directory):
    """Decode the checkpoint directly, including group-local BF16 rounding."""
    index = json.loads((directory / 'model.safetensors.index.json').read_text())['weight_map']
    raw = {}
    for shard in {file for k, file in index.items() if k.startswith('model.vision_')}:
        with safe_open(directory / shard, framework='pt', device='cuda:0') as f:
            for k in f.keys():
                if k.startswith('model.vision_'):
                    raw[k.removeprefix('model.vision_')] = f.get_tensor(k)
    for k in list(raw):
        if not k.endswith('weight_scale'):
            continue
        name = k.removesuffix('_scale')
        scale = raw.pop(k).float().unsqueeze(-1)
        if name + '_min' in raw:
            packed = raw.pop(name + '_packed').byte()
            codes = torch.stack([packed & 15, packed >> 4], dim=-1)
            bias = raw.pop(name + '_min').float().unsqueeze(-1)
        else:
            codes, bias = raw.pop(name), 0
        raw[name] = (codes.reshape(*scale.shape[:2], 32).float() * scale + bias).flatten(1).bfloat16()
    return raw


@torch.inference_mode()
def vision(raw, patches, height, width, *, native=False, observe=None):
    """FP32 math on represented inputs or native PyTorch BF16 activations."""
    dtype = torch.bfloat16 if native else torch.float32
    x = (patches.float() / 127.5 - 1).bfloat16().to(dtype).reshape(-1, height, width, 1176)
    frames = x.size(0)

    def linear(x, key):
        b = raw.get(key + '.bias')
        return F.linear(x, raw[key + '.weight'].to(dtype), None if b is None else b.to(dtype))

    def norm(x, key):
        return F.layer_norm(x.float(), (1536,), raw[key + '.weight'].float(),
                            raw[key + '.bias'].float(), 1e-5).to(dtype)

    # Evaluate the learned table on the swapped output grid. grid_sample's
    # zeros padding discards out-of-range taps, including along partial edges.
    table = raw['tower.patch_embedder.position_embedding_table.weight'].float().T.reshape(1, 1536, 32, 32)
    y = torch.arange(height, device=x.device, dtype=torch.float32)
    z = torch.arange(width, device=x.device, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid((y + .5) * 2 / height - 1, (z + .5) * 2 / width - 1,
                                      indexing='xy'), dim=-1)
    pos = F.grid_sample(table, grid[None], align_corners=False).flatten(2).transpose(1, 2)
    x = linear(x, 'tower.patch_embedder.patch_embedding') + pos.reshape(height, width, 1536).to(dtype)
    x = norm(x, 'tower.ln_pre')
    coords = torch.stack(torch.meshgrid(z + 1, y + 1, indexing='xy'), dim=-1)
    freq = 1 / (10000 ** (torch.arange(24, device=x.device) / 24))
    angles = (coords[..., None] * freq).flatten(-2)[:, :, None, :]
    cos, sin = angles.cos().to(dtype).float(), angles.sin().to(dtype).float()

    def rotate(t):
        a, b = t.float().chunk(2, dim=-1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(dtype)

    def attention(q, k, v):
        q, k, v = [t.flatten(1, 2).transpose(1, 2) for t in (q, k, v)]
        if native:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            # Bound score storage even for a 16K patch full-attention image.
            out = torch.cat([((a @ k.transpose(-2, -1)) / 96**.5).softmax(-1) @ v
                             for a in q.split(512, dim=2)], 2)
        return out.transpose(1, 2).reshape(frames, -1, 1536)

    for i in range(50):
        key = f'tower.layers.{i}.'
        h = norm(x, key + 'norm1')
        q, k, v = [linear(h, key + 'attn.' + name + '_proj').unflatten(-1, (16, 96))
                   for name in 'qkv']
        q, k = rotate(q), rotate(k)
        a = torch.empty_like(x)
        stride = max(height, width) if i % 4 == 3 or i == 49 else 32
        for row in range(0, height, stride):
            for col in range(0, width, stride):
                region = np.s_[:, row:row+stride, col:col+stride]
                a[region] = attention(q[region], k[region], v[region]).reshape_as(a[region])
        x = x + linear(a, key + 'attn.proj')
        h = norm(x, key + 'norm2')
        x = x + linear(F.gelu(linear(h, key + 'mlp.fc1')), key + 'mlp.fc2')
    x = norm(x, 'tower.ln_post')
    x = F.pixel_unshuffle(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).reshape(-1, 6144)
    if observe:
        observe('tower', x)
    x = F.gelu(linear(F.gelu(linear(x, 'adapter.fc1')), 'adapter.fc2'))
    if observe:
        observe('adapter', x)
    x = linear(x, 'projection').float()
    x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)).to(dtype)
    if observe:
        observe('perception', x)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('fixtures', type=Path)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    args = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    raw = weights(args.checkpoint)
    for name, grid in GRIDS.items():
        base = args.fixtures / name
        patches = torch.from_numpy(np.fromfile(base.with_suffix('.u8'), np.uint8)).cuda()
        ref = vision(raw, patches, *grid)
        native = vision(raw, patches, *grid, native=True).float()
        error = ((native - ref).norm() / ref.norm()).item()
        assert np.isfinite(error)
        print(name, grid, error, flush=True)
        ref.cpu().numpy().tofile(base.with_suffix('.f32'))
        base.with_suffix('.limit').write_text(f'{1.15 * error + 0.0005:.9g}\n')


if __name__ == '__main__':
    main()
