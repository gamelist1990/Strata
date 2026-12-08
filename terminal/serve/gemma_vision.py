"""Strata's native Gemma 4 E4B vision graph, using NumPy CPU GEMMs.

Only the image tower is loaded. Input to the numerical graph is resized RGB.
The projector returns float32 soft tokens, not token IDs or text descriptions.
"""
import base64
import io
import math
import re
from pathlib import Path
import threading

import numpy as np

from tools.gguf_reader import GGUFFile

WIDTH = 768
OUTPUT = 2560
PATCH = 16
MERGE = 3
HEADS = 12
HEAD_DIM = 64
EPS = np.float32(1e-6)
MAX_SOFT_TOKENS = 144
MAX_IMAGE_BYTES = 8 * 1024**2
MAX_IMAGES = 2
MAX_PIXELS = 16_000_000
DATA_IMAGE = re.compile(r"data:image/(?:png|jpe?g|webp|gif);base64,", re.I)
CLAMPS = ('input_min', 'input_max', 'output_min', 'output_max')


def _rms(x, weight=1):
    return x * (weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS))


def _phase(position):
    freq = np.power(np.float32(100), -np.arange(16, dtype=np.float32) / 16)
    angular = position[:, None, None] * freq
    return np.cos(angular), np.sin(angular)


def _rope2d(x, phase_x, phase_y):
    y = np.empty_like(x)
    for offset, (c, s) in ((0, phase_x), (32, phase_y)):
        a, b = x[..., offset:offset+16], x[..., offset+16:offset+32]
        y[..., offset:offset+16] = a*c-b*s
        y[..., offset+16:offset+32] = a*s+b*c
    return y


class GemmaVision:
    def __init__(self, path):
        path = Path(path)
        g = GGUFFile(path)
        meta = g.metadata
        expected = {
            'general.architecture': 'clip', 'clip.has_vision_encoder': True,
            'clip.vision.projector_type': 'gemma4v', 'clip.vision.projection_dim': OUTPUT,
            'clip.vision.embedding_length': WIDTH, 'clip.vision.patch_size': PATCH,
            'clip.vision.block_count': 16, 'clip.vision.attention.head_count': HEADS,
            'clip.vision.feed_forward_length': 3072, 'clip.vision.image_mean': [0.,0.,0.],
            'clip.vision.image_std': [1.,1.,1.],
            'clip.vision.attention.layer_norm_epsilon': float(EPS),
        }
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError('not the supported Gemma 4 E4B vision layout')
        ts = {t.name: t for t in g.tensors}
        if len(ts) != len(g.tensors):
            raise ValueError('duplicate tensors in Gemma vision projector')
        self._archive = np.memmap(path, mode='r', dtype=np.uint8)
        self._weights, self._clamp = {}, {}
        spans = []

        def tensor(name, dims, kind='F32'):
            t = ts.get(name)
            if t is None or t.shape != list(dims) or t.type_name != kind:
                raise ValueError(f'unexpected Gemma vision tensor: {name}')
            start = g.data_start + t.offset
            end = start + t.expected_bytes()
            if t.offset % g.alignment or end > self._archive.size:
                raise ValueError(f'out-of-bounds Gemma vision tensor: {name}')
            spans.append((start, end))
            dtype = '<f4' if kind == 'F32' else '<f2'
            return np.ndarray(tuple(reversed(dims)), dtype=dtype, buffer=self._archive, offset=start)

        self.patch = tensor('v.patch_embd.weight', (PATCH,PATCH,3,WIDTH), 'F16')
        self.pos = tensor('v.position_embd.weight', (WIDTH,10240,2))
        self.proj = tensor('mm.input_projection.weight', (WIDTH,OUTPUT), 'F16')
        self.std = None
        if 'v.std_bias' in ts or 'v.std_scale' in ts:
            self.std = tensor('v.std_bias', (WIDTH,)), tensor('v.std_scale', (WIDTH,))
        for i in range(16):
            p = f'v.blk.{i}.'
            for tag in ('ln1','ln2','attn_post_norm','ffn_post_norm','attn_q_norm','attn_k_norm'):
                dims = HEAD_DIM if tag in ('attn_q_norm','attn_k_norm') else WIDTH
                self._weights[p+tag] = tensor(p+tag+'.weight', (dims,))
            for tag, n_in, n_out in (
                ('attn_q',WIDTH,WIDTH), ('attn_k',WIDTH,WIDTH), ('attn_v',WIDTH,WIDTH),
                ('attn_out',WIDTH,WIDTH), ('ffn_gate',WIDTH,3072), ('ffn_up',WIDTH,3072),
                ('ffn_down',3072,WIDTH)
            ):
                name = p+tag
                self._weights[name] = tensor(name+'.weight', (n_in,n_out), 'F16')
                bounds = tuple(float(tensor(name+'.'+key, (1,))[0]) for key in CLAMPS)
                if not np.isfinite(bounds).all() or bounds[0] > bounds[1] or bounds[2] > bounds[3]:
                    raise ValueError(f'invalid Gemma vision clamp: {name}')
                self._clamp[name] = bounds
        spans.sort()
        if any(a[1] > b[0] for a,b in zip(spans, spans[1:])):
            raise ValueError('overlapping tensors in Gemma vision projector')
        self._lock = threading.Lock()

    def encode_rgb(self, rgb):
        """Return a contiguous [soft_tokens,2560] F32 matrix for a bounded RGB raster."""
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('expected H x W x 3 uint8 RGB')
        height, width = rgb.shape[:2]
        step = PATCH*MERGE
        if (height < step or width < step or height % step or width % step
                or height//step * (width//step) > MAX_SOFT_TOKENS):
            raise ValueError('unsupported Gemma image grid')
        with self._lock:
            return self._encode(rgb, height//PATCH, width//PATCH)

    def _encode(self, rgb, ny, nx):
        w = self._weights
        def linear(tag, x):
            lo, hi, a, b = self._clamp[tag]
            return np.clip(np.clip(x, lo, hi) @ w[tag].astype(np.float32).T, a, b)

        ix, iy = np.tile(np.arange(nx), ny), np.repeat(np.arange(ny), nx)
        image = rgb.astype(np.float32) * np.float32(2/255) - 1
        patches = image.reshape(ny,PATCH,nx,PATCH,3).transpose(0,2,4,1,3).reshape(ny*nx,-1)
        x = (patches @ self.patch.reshape(WIDTH,-1).astype(np.float32).T + self.pos[0,ix]) + self.pos[1,iy]
        phx, phy = _phase(ix.astype(np.float32)), _phase(iy.astype(np.float32))
        for i in range(16):
            p = f'v.blk.{i}.'
            h = _rms(x, w[p+'ln1'])
            q = _rope2d(_rms(linear(p+'attn_q',h).reshape(-1,HEADS,HEAD_DIM), w[p+'attn_q_norm']), phx, phy)
            k = _rope2d(_rms(linear(p+'attn_k',h).reshape(-1,HEADS,HEAD_DIM), w[p+'attn_k_norm']), phx, phy)
            v = _rms(linear(p+'attn_v',h).reshape(-1,HEADS,HEAD_DIM))
            # No causal mask or conventional 1/sqrt(d) factor in this tower.
            score = q.transpose(1,0,2) @ k.transpose(1,2,0)
            score -= score.max(axis=-1, keepdims=True)
            np.exp(score, out=score)
            score /= score.sum(axis=-1, keepdims=True)
            a = (score @ v.transpose(1,0,2)).transpose(1,0,2).reshape(-1,WIDTH)
            x = x + _rms(linear(p+'attn_out',a), w[p+'attn_post_norm'])
            h = _rms(x, w[p+'ln2'])
            g = linear(p+'ffn_gate',h)
            gelu = (g*.5)*(1 + np.tanh(np.float32(.7978845608028654)*(g+np.float32(.044715)*g*g*g)))
            x = x + _rms(linear(p+'ffn_down',gelu*linear(p+'ffn_up',h)), w[p+'ffn_post_norm'])
        x = x.reshape(ny//MERGE,MERGE,nx//MERGE,MERGE,WIDTH).mean(axis=(1,3)).reshape(-1,WIDTH)
        x *= np.float32(np.sqrt(WIDTH))
        if self.std:
            bias, scale = self.std
            x = (x-bias)*scale
        out = _rms(x) @ self.proj.astype(np.float32).T
        if not np.isfinite(out).all():
            raise ValueError('non-finite Gemma image embedding')
        return np.ascontiguousarray(out, dtype='<f4')


def decode_image(source):
    """Decode only inline images. Do not fetch arbitrary URLs or local files."""
    from PIL import Image, ImageOps
    prefix = DATA_IMAGE.match(source) if isinstance(source, str) else None
    if prefix is None:
        raise ValueError("Gemma expects an inline PNG, JPEG, WebP or GIF image (base64 data URL)")
    if len(source) - prefix.end() > (MAX_IMAGE_BYTES + 2) // 3 * 4:
        raise ValueError("Gemma image is too large (8 MiB maximum)")
    try:
        data = base64.b64decode(source[prefix.end():], validate=True)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Gemma image is too large (8 MiB maximum)")
        with Image.open(io.BytesIO(data), formats=("PNG","JPEG","WEBP","GIF")) as original:
            if original.width * original.height > MAX_PIXELS:
                raise ValueError("Gemma image is too large (16 megapixels maximum)")
            im = ImageOps.exif_transpose(original).convert("RGB")
            # Bounded 48 px groups, aspect-preserving up to lattice rounding.
            group = PATCH * MERGE
            r = im.width / im.height
            n = max(16, min(81, im.width * im.height // (group * group)))
            nx = min(n, max(1, round(math.sqrt(n*r))))
            ny = min(n//nx, max(1, round(nx/r)))
            return np.asarray(im.resize((nx*group,ny*group), Image.Resampling.BICUBIC))
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Gemma could not decode the supplied image") from exc


def splice_soft_tokens(ids, tok, encoded):
    marker = tok.special_ids["<|image|>"]
    begin, end = tok.special_ids["<|image>"], tok.special_ids["<image|>"]
    if ids.count(marker) != len(encoded):
        raise ValueError("Gemma image marker count does not match the attachments")
    out, embeddings = [], {}
    source = iter(encoded)
    for i in ids:
        if i != marker:
            out.append(i)
            continue
        image = next(source)
        out.append(begin)
        for row in image:
            embeddings[len(out)] = row.tobytes()
            out.append(0)
        out.append(end)
    return out, embeddings
