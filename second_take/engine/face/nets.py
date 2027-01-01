# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Networks: audio -> mouth motion, and the lower-face renderer with its discriminator."""
import torch
import torch.nn.functional as F
from torch import nn


class ResBlock(nn.Module):
    """Pre-activation residual block, optionally modulated by a condition vector (FiLM)."""

    def __init__(self, cin: int, cout: int, cond: int = 0):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.film = nn.Linear(cond, 2 * cout) if cond else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x, cond=None):
        h = self.norm2(self.conv1(F.silu(self.norm1(x))))
        if self.film is not None:
            scale, shift = self.film(cond)[..., None, None].chunk(2, 1)
            h = h * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))


class Renderer(nn.Module):
    """U-Net: masked face + shape maps + reference frames -> lower face. Deterministic, so it cannot shimmer by itself."""

    def __init__(self, cin: int, cond: int, widths=(40, 80, 160, 256, 320), hidden: int = 256):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(cond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.stem = nn.Conv2d(cin, widths[0], 3, padding=1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        for i, w in enumerate(widths):
            self.down.append(ResBlock(w, w, hidden))
            if i + 1 < len(widths):
                self.pool.append(nn.Conv2d(w, widths[i + 1], 4, stride=2, padding=1))
        self.mid = nn.ModuleList([ResBlock(widths[-1], widths[-1], hidden) for _ in range(3)])
        self.up = nn.ModuleList()
        for i in range(len(widths) - 1, 0, -1):
            self.up.append(ResBlock(widths[i] + widths[i - 1], widths[i - 1], hidden))
        self.head = nn.Sequential(nn.GroupNorm(8, widths[0]), nn.SiLU(), nn.Conv2d(widths[0], 3, 3, padding=1))

    def forward(self, x, cond):
        c = self.embed(cond)
        h, skips = self.stem(x), []
        for i, block in enumerate(self.down):
            h = block(h, c)
            if i < len(self.pool):
                skips.append(h)
                h = self.pool[i](h)
        for block in self.mid:
            h = block(h, c)
        for block in self.up:
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = block(torch.cat([h, skips.pop()], 1), c)
        return self.head(h)


class Discriminator(nn.Module):
    """Patch discriminator. Sees neighbouring frames stacked, so it also judges motion."""

    def __init__(self, cin: int, width: int = 48):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers, c = [], cin
        for w in (width, width * 2, width * 4):
            layers.append(sn(nn.Conv2d(c, w, 4, stride=2, padding=1)))
            c = w
        layers += [sn(nn.Conv2d(c, width * 4, 3, padding=1)), sn(nn.Conv2d(width * 4, 1, 3, padding=1))]
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        features = []
        for layer in self.layers[:-1]:
            x = F.leaky_relu(layer(x), 0.2)
            features.append(x)
        return self.layers[-1](x), features


class MotionNet(nn.Module):
    """Whole-utterance audio features at 50 Hz -> motion coefficients at settings.FPS (bidirectional)."""

    def __init__(self, cin: int, cout: int, width: int = 256, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, width), nn.Dropout(dropout))
        self.conv = nn.ModuleList([nn.Conv1d(width, width, 5, padding=2) for _ in range(3)])
        self.stride = nn.Conv1d(width, width, 4, stride=2, padding=1)
        self.rnn = nn.LSTM(width, width, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, cout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.inp(x).transpose(1, 2)
        for conv in self.conv:
            h = h + self.drop(F.silu(conv(h)))
        h = self.stride(h).transpose(1, 2)
        return self.out(self.rnn(h)[0])
