"""The L52 mini-CLIP: generated shape pictures, the byte-pair tokenizer and the two-tower model.

The definitions below are taken unchanged from the L52 notebook so that its checkpoint `ai01_L52_mini_clip.pt`
loads as it is. `load_clip` rebuilds the tokenizer from the merges stored in the checkpoint.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SHAPES = ['circle', 'square', 'triangle', 'diamond', 'cross', 'plus', 'ring', 'stripes']
COLOURS = ['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'cyan', 'white']
RGB = np.array([[0.90, 0.15, 0.15], [0.15, 0.75, 0.20], [0.20, 0.30, 0.95], [0.95, 0.90, 0.15],
                [0.60, 0.20, 0.80], [0.95, 0.55, 0.10], [0.15, 0.85, 0.85], [0.95, 0.95, 0.95]], dtype=np.float32)
SIZES = ['small', 'large']
POSITIONS = ['top left', 'top right', 'bottom left', 'bottom right']
IMG = 32
# Held out: one shape-colour pair per shape and per colour (circle-yellow, square-purple, ...). No training picture
# and no training caption has these pairs, in any size or position.
HELD_OUT = [(s, (s + 3) % 8) for s in range(8)]
SEEN = [(s, c) for s in range(8) for c in range(8) if (s, c) not in HELD_OUT]
# Six caption templates; the full caption is drawn half of the time, each shorter one a tenth of the time.
TEMPLATES = ['a {size} {colour} {shape} at the {pos}', 'a {colour} {shape}', 'a {size} {colour} {shape}',
             'a {colour} {shape} at the {pos}', 'a picture of a {colour} {shape}', '{colour} {shape}, {size}, {pos}']
TEMPLATE_P = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]


def sample_attrs(rng, n, pairs):
    """n rows (shape, colour, size, position), the shape-colour pair drawn from `pairs`."""
    pairs = np.array(pairs)
    sc = pairs[rng.integers(0, len(pairs), n)]
    return np.stack([sc[:, 0], sc[:, 1], rng.integers(0, 2, n), rng.integers(0, 4, n)], 1)


def all_tuples(pairs):
    return np.array([(s, c, z, p) for (s, c) in pairs for z in range(2) for p in range(4)])


def render(attrs, rng, chunk=1024):
    """Draw one shape per picture: uint8 array (n, 3, 32, 32). Large sets are drawn in chunks of 1024."""
    attrs = np.asarray(attrs)
    if len(attrs) > chunk:
        return np.concatenate([render(attrs[i:i + chunk], rng) for i in range(0, len(attrs), chunk)])
    n = len(attrs)
    shape, colour, size, pos = attrs.T
    cx = np.where(pos % 2 == 0, 9.5, 21.5) + rng.uniform(-1.5, 1.5, n)      # left or right half
    cy = np.where(pos // 2 == 0, 9.5, 21.5) + rng.uniform(-1.5, 1.5, n)     # top or bottom half
    r = np.where(size == 0, rng.uniform(4.0, 5.0, n), rng.uniform(7.0, 8.5, n))
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(np.float32)
    u = (xx[None] - cx[:, None, None]) / r[:, None, None]                   # coordinates relative to the centre
    v = (yy[None] - cy[:, None, None]) / r[:, None, None]
    au, av = np.abs(u), np.abs(v)
    rad, mx = np.sqrt(u * u + v * v), np.maximum(au, av)
    masks = [
        rad <= 1.0, mx <= 0.85, (v <= 0.8) & (au <= (v + 1.0) * 0.53), au + av <= 1.0,
        (np.abs(au - av) <= 0.28) & (mx <= 0.9), (np.minimum(au, av) <= 0.28) & (mx <= 0.95),
        (rad <= 1.0) & (rad >= 0.55), (mx <= 0.9) & (np.floor((v + 0.9) / 0.36) % 2 == 0),
    ]
    mask = np.zeros_like(u, dtype=bool)
    for k, m in enumerate(masks):
        mask |= m & (shape == k)[:, None, None]
    col = np.clip(RGB[colour] + rng.uniform(-0.08, 0.08, (n, 3)), 0, 1).astype(np.float32)
    bg = np.array([0.055, 0.067, 0.086], dtype=np.float32)
    img = np.where(mask[:, None], col[:, :, None, None], bg[None, :, None, None])
    img = img + rng.normal(0, 0.04, img.shape).astype(np.float32)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def caption(a, t=0):
    return TEMPLATES[t].format(shape=SHAPES[a[0]], colour=COLOURS[a[1]], size=SIZES[a[2]], pos=POSITIONS[a[3]])


def to_float(x_uint8):
    """uint8 pictures to floats between -1 and 1."""
    return torch.from_numpy(x_uint8).float().div_(255.0).sub_(0.5).div_(0.5)


class ByteBPE:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.cache = {}

    @staticmethod
    def words(text):
        parts = text.split(' ')
        return [parts[0]] + [' ' + p for p in parts[1:]]

    @classmethod
    def train(cls, corpus, n_merges):
        counts = {}
        for line in corpus:
            for w in cls.words(line):
                counts[w] = counts.get(w, 0) + 1
        seqs = {w: list(w.encode('utf-8')) for w in counts}
        merges = []
        for i in range(n_merges):
            pairs = {}
            for w, s in seqs.items():
                for x, y in zip(s, s[1:]):
                    pairs[(x, y)] = pairs.get((x, y), 0) + counts[w]
            if not pairs:
                break
            best = max(sorted(pairs), key=lambda p: pairs[p])     # ties: the smallest pair
            merges.append(best)
            for w, s in seqs.items():
                seqs[w] = cls._merge(s, best, 256 + i)
        return cls(merges)

    @staticmethod
    def _merge(s, pair, new):
        out, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) == pair:
                out.append(new)
                i += 2
            else:
                out.append(s[i])
                i += 1
        return out

    def encode_word(self, w):
        if w not in self.cache:
            s = list(w.encode('utf-8'))
            while len(s) > 1:
                cands = [(self.rank[p], p) for p in zip(s, s[1:]) if p in self.rank]
                if not cands:
                    break
                _, p = min(cands)
                s = self._merge(s, p, 256 + self.rank[p])
            self.cache[w] = s
        return self.cache[w]

    def encode(self, text):
        return [t for w in self.words(text) for t in self.encode_word(w)]

    @property
    def vocab(self):
        return 256 + len(self.merges) + 3                         # + start, end and padding markers

    def batch(self, texts, max_len):
        bos, eos, pad = self.vocab - 3, self.vocab - 2, self.vocab - 1
        out = torch.full((len(texts), max_len), pad, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [bos] + self.encode(t)[: max_len - 2] + [eos]
            out[i, : len(ids)] = torch.tensor(ids)
        return out


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(att.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class ImageTower(nn.Module):
    def __init__(self, d, depth, heads, patch):
        super().__init__()
        self.patch = nn.Conv2d(3, d, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, (IMG // patch) ** 2 + 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, 0])


class TextTower(nn.Module):
    def __init__(self, vocab, d, depth, heads, max_len):
        super().__init__()
        self.vocab = vocab
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)

    def forward(self, ids):
        pad, eos = self.vocab - 1, self.vocab - 2
        mask = (ids != pad)[:, None, None, :]                     # attend to real tokens only
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        for blk in self.blocks:
            x = blk(x, mask)
        at = (ids == eos).float().argmax(1)                       # the position of the end marker
        return self.norm(x[torch.arange(len(ids)), at])


class MiniCLIP(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.image = ImageTower(cfg['d_img'], cfg['depth_img'], cfg['heads'], cfg['patch'])
        self.text = TextTower(vocab, cfg['d_txt'], cfg['depth_txt'], cfg['heads'], cfg['max_len'])
        self.proj_i = nn.Linear(cfg['d_img'], cfg['d_emb'], bias=False)
        self.proj_t = nn.Linear(cfg['d_txt'], cfg['d_emb'], bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def embed_image(self, x):
        return F.normalize(self.proj_i(self.image(x)), dim=-1)

    def embed_text(self, ids):
        return F.normalize(self.proj_t(self.text(ids)), dim=-1)

    def scale(self):
        return self.log_scale.clamp(max=math.log(100.0)).exp()


def load_clip(path):
    """Model and tokenizer from an L52 checkpoint (weights only: torch.load never runs pickled code)."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    tok = ByteBPE(saved["bpe_merges"])
    model = MiniCLIP(saved["cfg"], tok.vocab)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, tok, saved["cfg"]
