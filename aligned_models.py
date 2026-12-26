"""PyTorch port of the active E-ConvNeXt implementation.

The implementation follows the public Paddle source in the E-ConvNeXt
repository (``cspconvnext.py``), including its stepped stem, CSP stages,
BatchNorm ConvNeXt blocks and ESE gates.

``DenseSkipCSPEConvNeXtOfficialTiny`` is the Dense Skip-CSP variant studied
in this project.  In every selected CSP stage, the untouched CSP branch is
projected once and then concatenated with the transformed branch before
every block.  Each block owns a light 1x1 fusion and a zero-initialized
residual scale, so the variant starts from the exact baseline path while
retaining a learnable spatial dense skip route.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def drop_path(x: Tensor, drop_prob: float = 0.0, training: bool = False) -> Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = torch.floor(keep + torch.rand(shape, dtype=x.dtype, device=x.device))
    return x.div(keep) * mask


class EffectiveSELayer(nn.Module):
    """The official channel-wise ESE gate with hard-sigmoid activation."""

    def __init__(self, channels: int):
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0)
        self.act = nn.Hardsigmoid()

    def logits(self, x: Tensor) -> Tensor:
        return self.fc(x.mean((2, 3), keepdim=True))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.act(self.logits(x))


class SqueezeExcitationLayer(nn.Module):
    """Standard SENet channel attention used as a fair ESE replacement."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.act = nn.Sigmoid()

    def logits(self, x: Tensor) -> Tensor:
        pooled = x.mean((2, 3), keepdim=True)
        return self.fc2(torch.relu(self.fc1(pooled)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.act(self.logits(x))


class ECALayer(nn.Module):
    """Efficient Channel Attention with a fixed k=3 local channel kernel."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("ECA kernel_size must be odd")
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.act = nn.Sigmoid()

    def logits(self, x: Tensor) -> Tensor:
        pooled = x.mean((2, 3)).unsqueeze(1)
        return self.conv(pooled).transpose(1, 2).unsqueeze(-1)

    def forward(self, x: Tensor) -> Tensor:
        return x * self.act(self.logits(x))


class ConvBNLayer(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, filter_size: int = 3,
                 stride: int = 1, groups: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(ch_in, ch_out, filter_size, stride=stride,
                              padding=padding, groups=groups)
        self.bn = nn.BatchNorm2d(ch_out)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class OfficialBlock(nn.Module):
    """Faithful active block from cspconvnext.py.

    The public implementation instantiates layer-scale/drop-path fields but
    leaves them disabled in ``forward``; this port follows the executable
    forward path rather than the commented reference block.
    """

    def __init__(self, dim: int, kernel_size: int = 7, if_group: int = 1,
                 attention: str = "ese"):
        super().__init__()
        groups = dim if if_group == 1 else 1
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2,
                                groups=groups)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, 1)
        self.norm2 = nn.BatchNorm2d(dim)
        self.ese = make_attention(attention, dim)

    def transform(self, x: Tensor) -> Tensor:
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.norm2(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        u = self.transform(x)
        return x + self.ese(u)


class DenseSpatialSkipFusion(nn.Module):
    """Dense Skip-CSP: concatenate the CSP bypass with the input of every
    later block.

    The projected bypass is spatial (B,C,H,W).  A zero-initialized
    ReZero-style scale makes ``forward(z, skip) == z`` at initialization and
    permits exact transplantation of baseline weights.
    """

    def __init__(self, channels: int, skip_channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channels + skip_channels, channels, kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.beta_raw = nn.Parameter(torch.zeros(()))

    def forward(self, z: Tensor, skip: Tensor) -> Tensor:
        delta = self.fuse(torch.cat([z, skip], dim=1))
        return z + torch.tanh(self.beta_raw) * delta


class OfficialCSPStage(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, depth: int,
                 p_rates: Sequence[float], kernel_size: int = 7,
                 if_group: int = 1,
                 spatial_skip_ratio: float | None = None,
                 skip_end_fusion: bool = False,
                 global_end_fusion: bool = False,
                 attention: str = "ese"):
        super().__init__()
        if spatial_skip_ratio is not None and not 0.0 < spatial_skip_ratio <= 1.0:
            raise ValueError("spatial_skip_ratio must be in (0, 1]")
        ch_mid = (ch_in + ch_out) // 2
        self.down = ConvBNLayer(ch_in, ch_mid, 2, stride=2)
        branch = ch_mid // 2
        self.conv1 = ConvBNLayer(ch_mid, branch, 1)
        self.conv2 = ConvBNLayer(ch_mid, branch, 1)
        self.blocks = nn.ModuleList([
            OfficialBlock(branch, kernel_size=kernel_size, if_group=if_group,
                          attention=attention)
            for _ in range(depth)
        ])
        # Factorial surgery (skip_end_fusion=True): the bypass no longer
        # reaches the stage output -- its ESE recalibration goes away with
        # the fused map -- while the bypass stream itself is kept alive as
        # the feature source for Dense Skip-CSP's per-block fusions.
        self.skip_end_fusion = skip_end_fusion
        # Single-factor factorial intervention: replace the end-fusion's
        # bypass input with its batch mean (no per-sample information, same
        # shapes/params/ESE/conv3).  The bypass stream feeding Dense
        # Skip-CSP's per-block fusions stays per-sample unless
        # globalize_skip_source is set.
        self.global_end_fusion = global_end_fusion
        self.attn = None if skip_end_fusion else make_attention(attention, ch_mid)
        if skip_end_fusion:
            self.conv3 = ConvBNLayer(branch, ch_out, 1)
        else:
            self.conv3 = ConvBNLayer(ch_mid, ch_out, 1)
        if spatial_skip_ratio is not None:
            skip_channels = max(1, int(round(branch * spatial_skip_ratio)))
            # The bypass projection is shared by all blocks in this stage;
            # each block still owns an independent concatenation/fusion.
            self.skip_project = nn.Sequential(
                nn.Conv2d(branch, skip_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(skip_channels),
                nn.GELU(),
            )
            self.spatial_fusions = nn.ModuleList([
                DenseSpatialSkipFusion(branch, skip_channels)
                for _ in range(depth)
            ])
        else:
            self.skip_project = None
            self.spatial_fusions = None

    def forward(self, x: Tensor) -> Tensor:
        x = self.down(x)
        y1 = self.conv1(x)
        y2 = self.conv2(x)
        if self.spatial_fusions is not None:
            skip = self.skip_project(y1)
            for block, fusion in zip(self.blocks, self.spatial_fusions):
                # The same CSP bypass reaches every deeper block, while z
                # carries the progressively transformed block history.
                y2 = block(fusion(y2, skip))
        else:
            for block in self.blocks:
                y2 = block(y2)
        if self.skip_end_fusion:
            return self.conv3(y2)
        if self.global_end_fusion:
            # single-factor intervention: the end-fusion bypass carries no
            # per-sample information (batch mean, broadcast); shapes, params,
            # ESE and conv3 are untouched.
            y1 = y1.mean(0, keepdim=True).expand_as(y1)
        y = torch.cat([y1, y2], dim=1)
        y = self.attn(y)
        return self.conv3(y)


class EConvNeXtOfficialTiny(nn.Module):
    arch = "tiny"
    depths = (3, 3, 9, 3)
    dims = (64, 128, 256, 512, 1024)

    def __init__(self, num_classes: int = 1000, drop_path_rate: float = 0.0,
                 kernel_size: int = 7, if_group: int = 1,
                 attention: str = "ese", depth_boost: dict | None = None,
                 skip_end_fusion: bool = False,
                 global_end_fusion_stages: Sequence[int] = ()):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNLayer(3, 32, 2, stride=2),
            ConvBNLayer(32, 32, 3, stride=1, padding=1),
            ConvBNLayer(32, 64, 3, stride=1, padding=1),
        )
        boost = dict(depth_boost or {})
        depths = [d + boost.get(i, 0) for i, d in enumerate(self.depths)]
        global_stages = set(global_end_fusion_stages)
        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stages = nn.ModuleList()
        pos = 0
        for i, depth in enumerate(depths):
            self.stages.append(OfficialCSPStage(
                self.dims[i], self.dims[i + 1], depth,
                rates[pos:pos + depth], kernel_size=kernel_size, if_group=if_group,
                skip_end_fusion=skip_end_fusion,
                global_end_fusion=i in global_stages, attention=attention))
            pos += depth
        self.norm = nn.BatchNorm1d(self.dims[-1])
        self.head = nn.Linear(self.dims[-1], num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.norm(x.mean((-2, -1)))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.forward_features(x))


class DenseSkipCSPEConvNeXtOfficialTiny(EConvNeXtOfficialTiny):
    """Dense Skip-CSP with direct spatial CSP-bypass fusion before every
    selected block."""

    def __init__(self, num_classes: int = 1000, skip_ratio: float = 0.25,
                 active_stages: Sequence[int] = (2, 3), attention: str = "ese",
                 freeze_skip_beta: bool = False, skip_end_fusion: bool = False,
                 global_end_fusion_stages: Sequence[int] = (), **kwargs):
        super().__init__(num_classes=num_classes,
                         skip_end_fusion=skip_end_fusion,
                         global_end_fusion_stages=global_end_fusion_stages,
                         **kwargs)
        rates = torch.linspace(0, kwargs.get("drop_path_rate", 0.0), sum(self.depths)).tolist()
        pos = 0
        global_stages = set(global_end_fusion_stages)
        for i, depth in enumerate(self.depths):
            if i in active_stages:
                self.stages[i] = OfficialCSPStage(
                    self.dims[i], self.dims[i + 1], depth,
                    rates[pos:pos + depth],
                    kernel_size=kwargs.get("kernel_size", 7),
                    if_group=kwargs.get("if_group", 1),
                    spatial_skip_ratio=skip_ratio, attention=attention,
                    skip_end_fusion=skip_end_fusion,
                    global_end_fusion=i in global_stages)
            pos += depth
        self.apply(self._init_weights)
        if freeze_skip_beta:
            for mod in self.modules():
                if mod.__class__.__name__ == 'DenseSpatialSkipFusion':
                    mod.beta_raw.requires_grad_(False)
                    mod.beta_raw.zero_()


def build_model(name: str, **kwargs) -> nn.Module:
    if name in {"se", "senet"}:
        kwargs["attention"] = "se"
        return EConvNeXtOfficialTiny(**kwargs)
    if name in {"eca"}:
        kwargs["attention"] = "eca"
        return EConvNeXtOfficialTiny(**kwargs)
    if name in {"baseline", "official", "original"}:
        return EConvNeXtOfficialTiny(**kwargs)
    if name in {"denseskipcsp", "dense_skip_csp"}:
        return DenseSkipCSPEConvNeXtOfficialTiny(**kwargs)
    raise ValueError(f"unknown model: {name}")


def make_attention(kind: str, channels: int) -> nn.Module:
    if kind == "ese":
        return EffectiveSELayer(channels)
    if kind == "se":
        return SqueezeExcitationLayer(channels, reduction=16)
    if kind == "eca":
        return ECALayer(channels, kernel_size=3)
    raise ValueError(f"unknown attention kind: {kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name in ("baseline", "denseskipcsp"):
        model = build_model(name, num_classes=100)
        x = torch.randn(2, 3, 224, 224)
        y = model(x)
        print(name, tuple(y.shape), count_parameters(model))
