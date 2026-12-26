"""CSPResNet + Dense Skip-CSP (second-backbone transfer, PROTOCOL_CSPRESNET_v1).

Baseline: timm 1.0.27 create_model('cspresnet50') used AS-IS (parameter names and
submodules untouched). Dense variant replaces the block-branch line of stages[2]
and stages[3] with per-block gated fusion of a stage-shared projected bypass,
exactly mirroring the E-ConvNeXt Dense Skip-CSP design:
    skip = P(xs)                       1x1 (O -> O/4, no bias) + BN + GELU
    for each block i:
        delta_i = GELU(BN(W_i([z, skip])))   W_i: 1x1 (O + O/4 -> O, no bias)
        z = block_i(z + tanh(beta_i) * delta_i)   beta_i zero-initialized
All other submodules (conv_down, conv_exp, split, conv_transition_b, stage-end
concat + conv_transition, block internals) are the stock timm modules.

Gates: stage2 has 5 blocks, stage3 has 2 blocks (7 beta gates in total).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model
from timm.models.cspnet import CrossStage


class DenseCrossStage(nn.Module):
    """Wrap a stock CrossStage; identical forward when all betas are zero."""

    def __init__(self, base_stage: CrossStage, act=nn.GELU):
        super().__init__()
        out_chs = base_stage.conv_transition.out_channels
        half = base_stage.expand_chs // 2          # bypass (xs) and block-branch width
        skip_chs = max(1, out_chs // 4)            # P output width (1/4 of stage out)

        self.conv_down = base_stage.conv_down
        self.conv_exp = base_stage.conv_exp
        self.blocks = base_stage.blocks
        self.conv_transition_b = base_stage.conv_transition_b
        self.conv_transition = base_stage.conv_transition
        self.expand_chs = base_stage.expand_chs

        # stage-shared bypass projection P: 1x1 (half -> skip_chs, no bias) + BN + GELU
        self.skip_proj = nn.Sequential(
            nn.Conv2d(half, skip_chs, kernel_size=1, bias=False),
            nn.BatchNorm2d(skip_chs),
            act(),
        )
        # per-block gated fusion: [z, skip] (half + skip_chs -> half, no bias) + BN + GELU
        n_blocks = len(base_stage.blocks)
        self.fusions = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(half + skip_chs, half, kernel_size=1, bias=False),
                nn.BatchNorm2d(half),
                act(),
            ) for _ in range(n_blocks)
        ])
        self.beta_raw = nn.Parameter(torch.zeros(n_blocks))

    def forward(self, x):
        x = self.conv_down(x)
        x = self.conv_exp(x)
        xs, xb = x.split(self.expand_chs // 2, dim=1)
        skip = self.skip_proj(xs)
        z = xb
        for i, block in enumerate(self.blocks):
            delta = self.fusions[i](torch.cat([z, skip], dim=1))
            z = block(z + torch.tanh(self.beta_raw[i]) * delta)
        z = self.conv_transition_b(z).contiguous()
        return self.conv_transition(torch.cat([xs, z], dim=1))


def build_cspresnet_baseline(num_classes: int = 100) -> nn.Module:
    """Stock timm cspresnet50 — untouched."""
    return create_model('cspresnet50', pretrained=False, num_classes=num_classes)


def build_cspresnet_denseskip(num_classes: int = 100, dense_stages=(2, 3)) -> nn.Module:
    """Stock cspresnet50 with stages listed in dense_stages wrapped by DenseCrossStage."""
    model = create_model('cspresnet50', pretrained=False, num_classes=num_classes)
    for i in dense_stages:
        model.stages[i] = DenseCrossStage(model.stages[i])
    return model


W_WIDE = 1.10  # frozen by PROTOCOL_CSPRESNET_ADDENDUM A5 search: closest under-target width


def _scaled_cspresnet50_cfg(w: float):
    from timm.models.cspnet import CspModelCfg, CspStemCfg, CspStagesCfg

    def scale(c):
        return max(8, int(round(c * w / 8)) * 8)

    return CspModelCfg(
        stem=CspStemCfg(out_chs=64, kernel_size=7, stride=4, pool='max'),
        stages=CspStagesCfg(
            depth=(3, 3, 5, 2),
            out_chs=tuple(scale(c) for c in (128, 256, 512, 1024)),
            stride=(1, 2),
            expand_ratio=2.,
            bottle_ratio=0.5,
            cross_linear=True,
        ),
    )


def build_cspresnet_wide(num_classes: int = 100, w: float = W_WIDE) -> nn.Module:
    """Capacity-matched widened baseline: same connectivity as cspresnet50,
    stage output channels scaled by w; NO dense structures of any kind.
    w=1.10 -> 24,945,700 params (98.6% of the dense variant's 25,291,179)."""
    from timm.models.cspnet import CspNet
    return CspNet(cfg=_scaled_cspresnet50_cfg(w), num_classes=num_classes)


def copy_baseline_into_dense(baseline: nn.Module, dense: nn.Module) -> None:
    """Copy all matching parameter/buffer names from baseline into dense
    (the dense-only keys: skip_proj, fusions, beta_raw stay at their init)."""
    bsd = baseline.state_dict()
    dsd = dense.state_dict()
    missing = [k for k in bsd if k not in dsd]
    extra = [k for k in dsd if k not in bsd]
    assert not missing, f'baseline keys absent in dense: {missing[:5]}'
    for k in bsd:
        dsd[k].copy_(bsd[k])
    dense.load_state_dict(dsd)


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    if name == 'cspresnet_baseline':
        return build_cspresnet_baseline(num_classes)
    if name == 'cspresnet_denseskip':
        return build_cspresnet_denseskip(num_classes)
    if name == 'cspresnet_wide':
        return build_cspresnet_wide(num_classes)
    raise ValueError(f'unknown model: {name}')


def knockout_beta(model: nn.Module) -> None:
    """Zero every fusion gate (same operation as the E-ConvNeXt beta knockout)."""
    for mod in model.modules():
        if hasattr(mod, 'beta_raw') and isinstance(mod.beta_raw, nn.Parameter):
            with torch.no_grad():
                mod.beta_raw.zero_()


if __name__ == '__main__':
    for name in ('cspresnet_baseline', 'cspresnet_denseskip'):
        m = build_model(name)
        y = m(torch.randn(2, 3, 224, 224))
        print(name, tuple(y.shape), f'{sum(p.numel() for p in m.parameters()):,} params')
