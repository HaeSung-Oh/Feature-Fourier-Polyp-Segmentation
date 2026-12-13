import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from functools import partial

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model

# =============================================================================
# Utils
# =============================================================================

def make_gn(c: int, preferred=(32, 16, 8, 4, 2, 1)):
    """channels에 맞는 GroupNorm 그룹 수를 자동 선택"""
    for g in preferred:
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


# =============================================================================
# PVTv2 Encoder (기존 코드 재사용)
# =============================================================================

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class PyramidVisionTransformerImpr(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dims=[64, 128, 256, 512], num_heads=[1, 2, 4, 8],
                 mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
                 norm_layer=nn.LayerNorm, depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):
        super().__init__()
        self.depths = depths
        self.embed_dims = embed_dims

        self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4, in_chans=in_chans, embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1], embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2, in_chans=embed_dims[2], embed_dim=embed_dims[3])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.block1 = nn.ModuleList([Block(dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0],
            qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, 
            drop_path=dpr[cur + i], norm_layer=norm_layer, sr_ratio=sr_ratios[0]) for i in range(depths[0])])
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList([Block(dim=embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1],
            qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path=dpr[cur + i], norm_layer=norm_layer, sr_ratio=sr_ratios[1]) for i in range(depths[1])])
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList([Block(dim=embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2],
            qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path=dpr[cur + i], norm_layer=norm_layer, sr_ratio=sr_ratios[2]) for i in range(depths[2])])
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList([Block(dim=embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3],
            qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path=dpr[cur + i], norm_layer=norm_layer, sr_ratio=sr_ratios[3]) for i in range(depths[3])])
        self.norm4 = norm_layer(embed_dims[3])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward_features(self, x):
        B = x.shape[0]
        outs = []

        x, H, W = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, H, W)
        x = self.norm1(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        x, H, W = self.patch_embed2(x)
        for blk in self.block2:
            x = blk(x, H, W)
        x = self.norm2(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        x, H, W = self.patch_embed3(x)
        for blk in self.block3:
            x = blk(x, H, W)
        x = self.norm3(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        x, H, W = self.patch_embed4(x)
        for blk in self.block4:
            x = blk(x, H, W)
        x = self.norm4(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        return outs

    def forward(self, x):
        return self.forward_features(x)


@register_model
class pvt_v2_b0(PyramidVisionTransformerImpr):
    def __init__(self, in_chans=3, **kwargs):
        super(pvt_v2_b0, self).__init__(
            in_chans=in_chans,
            patch_size=4, embed_dims=[32, 64, 160, 256], num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4], qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.1
        )


@register_model
class pvt_v2_b2(PyramidVisionTransformerImpr):
    def __init__(self, in_chans=3, **kwargs):
        super(pvt_v2_b2, self).__init__(
            in_chans=in_chans,
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4], qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.1
        )


class PVTv2Encoder(nn.Module):
    def __init__(self, in_chans=3, variant='b2', ckpt_path=None):
        super().__init__()
        self.variant = variant
        
        if variant == 'b0':
            self.model = pvt_v2_b0(in_chans=in_chans)
            self.out_channels = [32, 64, 160, 256]
        elif variant == 'b2':
            self.model = pvt_v2_b2(in_chans=in_chans)
            self.out_channels = [64, 128, 320, 512]
        else:
            raise ValueError(f"Unsupported variant: {variant}. Choose 'b0' or 'b2'.")

        if ckpt_path is not None and os.path.isfile(ckpt_path):
            print(f'[PVTv2Encoder-{variant}] Loading pretrained weights from {ckpt_path}')
            state = torch.load(ckpt_path, map_location='cpu')
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']

            new_state = {}
            for k, v in state.items():
                nk = k[7:] if k.startswith('module.') else k
                new_state[nk] = v

            if in_chans == 1:
                wkey = 'patch_embed1.proj.weight'
                if wkey in new_state and new_state[wkey].shape[1] == 3:
                    w = new_state[wkey]
                    new_state[wkey] = w.mean(dim=1, keepdim=True)
                    print(f'[PVTv2Encoder-{variant}] Converted patch_embed1 from 3ch to 1ch')

            missing, unexpected = self.model.load_state_dict(new_state, strict=False)
            print(f'[PVTv2Encoder-{variant}] Loaded: missing={len(missing)}, unexpected={len(unexpected)}')
        elif ckpt_path is not None:
            print(f'[PVTv2Encoder-{variant}] Warning: checkpoint not found at {ckpt_path}')

    def forward(self, x):
        return self.model(x)


class DualPVTv2Encoder(nn.Module):
    def __init__(self, rgb_variant='b2', gray_variant='b0', 
                 rgb_ckpt=None, gray_ckpt=None):
        super().__init__()
        
        self.rgb_encoder = PVTv2Encoder(in_chans=3, variant=rgb_variant, ckpt_path=rgb_ckpt)
        self.gray_encoder = PVTv2Encoder(in_chans=1, variant=gray_variant, ckpt_path=gray_ckpt)
        
        self.rgb_channels = self.rgb_encoder.out_channels
        self.gray_channels = self.gray_encoder.out_channels
        self.need_projection = (self.rgb_channels != self.gray_channels)
        
        if self.need_projection:
            print(f"[DualPVTv2Encoder] Channel projection enabled")
            self.gray_projections = nn.ModuleList([
                nn.Conv2d(gray_ch, rgb_ch, kernel_size=1, bias=False)
                for rgb_ch, gray_ch in zip(self.rgb_channels, self.gray_channels)
            ])

    def forward(self, x_rgb, x_gray):
        feats_rgb = self.rgb_encoder(x_rgb)
        feats_gray = self.gray_encoder(x_gray)
        
        if self.need_projection:
            feats_gray = [
                proj(feat) for proj, feat in zip(self.gray_projections, feats_gray)
            ]
        
        return feats_rgb, feats_gray

# =============================================================================
# 🎯 Band-Decomposed Spectral Covariance Modulation (BDSCM)
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

def make_gn(channels, num_groups=16):
    num_groups = min(num_groups, channels)
    while channels % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    return nn.GroupNorm(num_groups, channels)


class LowRankCovarianceAligner(nn.Module):
    """
    피처 amplitude의 채널 간 공분산을 저/고주파 대역별로 정렬.
    """
    def __init__(self, channels: int, rank: int = 32,
                 low_freq_ratio: float = 0.25, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.rank = min(rank, channels)
        self.low_freq_ratio = low_freq_ratio
        self.eps = eps

        self.proj = nn.Linear(channels, self.rank, bias=False)
        nn.init.orthogonal_(self.proj.weight)

        self.inv_proj = nn.Linear(self.rank, channels, bias=False)
        nn.init.orthogonal_(self.inv_proj.weight)

        self.alpha_low = nn.Parameter(torch.tensor(0.8))
        self.alpha_high = nn.Parameter(torch.tensor(0.2))

    def _get_radial_mask(self, fH: int, fW: int,
                         device: torch.device) -> torch.Tensor:
        """
        rfft2 출력(H x W//2+1)에 대한 저주파 radial mask.
        """
        r = int(min(fH, fW) * self.low_freq_ratio)
        gy = torch.arange(fH, device=device).float()
        gx = torch.arange(fW, device=device).float()
        gy = torch.min(gy, torch.tensor(fH, device=device).float() - gy)
        dist = (gy.unsqueeze(1) ** 2 + gx.unsqueeze(0) ** 2).sqrt()
        return (dist <= r).float()

    def _low_rank_cov(self, amp: torch.Tensor) -> torch.Tensor:
        """
        Low-rank covariance matrix 계산.
        amp: (B, C, fH, fW), 반환: (B, r, r)
        """
        B, C, fH, fW = amp.shape
        N = fH * fW
        x = amp.reshape(B, C, N)
        x_proj = self.proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        x_proj = x_proj - x_proj.mean(dim=-1, keepdim=True)
        cov = (x_proj @ x_proj.transpose(-2, -1)) / (N - 1 + self.eps)
        return cov

    def _whiten_color(self,
                      amp_target: torch.Tensor,
                      cov_target: torch.Tensor,
                      cov_guide: torch.Tensor) -> torch.Tensor:
        """
        Whitening + Coloring 변환.
        """
        B, C, fH, fW = amp_target.shape
        N = fH * fW

        try:
            L_t, V_t = torch.linalg.eigh(cov_target)
            L_g, V_g = torch.linalg.eigh(cov_guide)
        except RuntimeError:
            return amp_target

        L_t = L_t.clamp(min=self.eps)
        L_g = L_g.clamp(min=self.eps)

        W_inv = V_t @ torch.diag_embed(L_t ** -0.5) @ V_t.transpose(-2, -1)
        W_col = V_g @ torch.diag_embed(L_g ** 0.5) @ V_g.transpose(-2, -1)
        T = W_col @ W_inv

        x = amp_target.reshape(B, C, N)
        x_proj = self.proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        x_proj = x_proj - x_proj.mean(dim=-1, keepdim=True)
        x_aligned_proj = T @ x_proj

        x_aligned = self.inv_proj(
            x_aligned_proj.permute(0, 2, 1)
        ).permute(0, 2, 1)

        orig_mean = x.mean(dim=-1, keepdim=True)
        x_aligned = x_aligned + orig_mean
        x_aligned = F.relu(x_aligned) + self.eps

        return x_aligned.reshape(B, C, fH, fW)

    def forward(self,
                feat_target: torch.Tensor,
                feat_guide: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_target: (B, C, H, W) 조작 대상 RGB encoder feature
            feat_guide: (B, C, H, W) guide feature
        Returns:
            (B, C, H, W) covariance-aligned modulated feature
        """
        B, C, H, W = feat_target.shape

        fft_t = torch.fft.rfft2(feat_target, norm='ortho')
        fft_g = torch.fft.rfft2(feat_guide, norm='ortho')

        amp_t = fft_t.abs()
        amp_g = fft_g.abs()
        phase = torch.angle(fft_t)

        fH, fW = amp_t.shape[-2], amp_t.shape[-1]

        mask = self._get_radial_mask(fH, fW, feat_target.device)
        mask = mask.unsqueeze(0).unsqueeze(0)

        amp_t_low = amp_t * mask
        amp_t_high = amp_t * (1.0 - mask)
        amp_g_low = amp_g * mask
        amp_g_high = amp_g * (1.0 - mask)

        cov_t_low = self._low_rank_cov(amp_t_low)
        cov_g_low = self._low_rank_cov(amp_g_low)
        cov_t_high = self._low_rank_cov(amp_t_high)
        cov_g_high = self._low_rank_cov(amp_g_high)

        aligned_low = self._whiten_color(amp_t_low, cov_t_low, cov_g_low)
        aligned_high = self._whiten_color(amp_t_high, cov_t_high, cov_g_high)

        a_low = self.alpha_low.clamp(0.0, 1.0)
        a_high = self.alpha_high.clamp(0.0, 1.0)

        new_amp = (a_low * aligned_low + (1.0 - a_low) * amp_t_low +
                   a_high * aligned_high + (1.0 - a_high) * amp_t_high)

        new_fft = new_amp * torch.exp(1j * phase)
        modulated = torch.fft.irfft2(new_fft, s=(H, W), norm='ortho')

        return modulated


class BDSCMSpectralModulation(nn.Module):
    """
    기존 ChannelWiseSpectralFiLM을 대체하는 drop-in replacement.
    """
    def __init__(self, channels: int, rank: int = 32,
                 low_freq_ratio: float = 0.25):
        super().__init__()
        self.aligner = LowRankCovarianceAligner(
            channels=channels,
            rank=rank,
            low_freq_ratio=low_freq_ratio,
        )

    def forward(self, rgb: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        return self.aligner(feat_target=rgb, feat_guide=guide)

# =============================================================================
# 🎯 Improved Directional Guidance with Attention
# =============================================================================

class NonLocalDirectionalEdgeEnhancement(nn.Module):
    def __init__(self, channels):
        super().__init__()

        # Query/key projection with channel reduction for lower attention cost.
        self.qk_channels = max(channels // 8, 16)
        self.q_proj = nn.Conv2d(channels, self.qk_channels, 1)
        self.k_proj = nn.Conv2d(channels, self.qk_channels, 1)

        # Fuse row/column non-local differences.
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.GroupNorm(max(channels // 16, 1), channels),
            nn.ReLU(inplace=True)
        )

        # Boundary map generator.
        self.edge_map = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, rgb_feat, gray_feat):
        B, C, H, W = gray_feat.shape

        Q = self.q_proj(gray_feat)
        K = self.k_proj(gray_feat)

        # Row-wise non-local difference.
        Q_h = Q.permute(0, 2, 3, 1)  # (B, H, W, C')
        K_h = K.permute(0, 2, 1, 3)  # (B, H, C', W)
        attn_h = torch.softmax(
            torch.matmul(Q_h, K_h) / (self.qk_channels ** 0.5),
            dim=-1
        )
        V_h = gray_feat.permute(0, 2, 3, 1)  # (B, H, W, C)
        agg_h = torch.matmul(attn_h, V_h).permute(0, 3, 1, 2)
        D_h = gray_feat - agg_h

        # Column-wise non-local difference.
        Q_v = Q.permute(0, 3, 2, 1)  # (B, W, H, C')
        K_v = K.permute(0, 3, 1, 2)  # (B, W, C', H)
        attn_v = torch.softmax(
            torch.matmul(Q_v, K_v) / (self.qk_channels ** 0.5),
            dim=-1
        )
        V_v = gray_feat.permute(0, 3, 2, 1)  # (B, W, H, C)
        agg_v = torch.matmul(attn_v, V_v).permute(0, 3, 2, 1)
        D_v = gray_feat - agg_v

        D = self.fusion(torch.cat([D_h, D_v], dim=1))
        E = self.edge_map(D)

        return rgb_feat * E


# =============================================================================
# Decoder
# =============================================================================

class ResConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            make_gn(out_ch),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            make_gn(out_ch)
        )
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.proj(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.act(x + residual)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ResConvBlock(in_ch + skip_ch, out_ch)
    
    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SimpleDecoder(nn.Module):
    def __init__(self, encoder_channels=[64, 128, 320, 512], decoder_channels=[256, 128, 64, 32]):
        super().__init__()
        
        self.up4 = DecoderBlock(encoder_channels[3], encoder_channels[2], decoder_channels[0])
        self.up3 = DecoderBlock(decoder_channels[0], encoder_channels[1], decoder_channels[1])
        self.up2 = DecoderBlock(decoder_channels[1], encoder_channels[0], decoder_channels[2])
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            ResConvBlock(decoder_channels[2], decoder_channels[3])
        )
        
        self.out_conv = nn.Conv2d(decoder_channels[3], 1, kernel_size=1)
        
        # Deep supervision
        self.ds4 = nn.Conv2d(decoder_channels[0], 1, 1)
        self.ds3 = nn.Conv2d(decoder_channels[1], 1, 1)
        self.ds2 = nn.Conv2d(decoder_channels[2], 1, 1)
    
    def forward(self, feats):
        """
        feats: [f1, f2, f3, f4] from encoder
        """
        f1, f2, f3, f4 = feats
        
        d3 = self.up4(f4, f3)
        d2 = self.up3(d3, f2)
        d1 = self.up2(d2, f1)
        d0 = self.up1(d1)
        
        out = self.out_conv(d0)
        
        # Deep supervision outputs
        H, W = out.shape[-2:]
        ds4 = F.interpolate(self.ds4(d3), size=(H, W), mode='bilinear', align_corners=False)
        ds3 = F.interpolate(self.ds3(d2), size=(H, W), mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds2(d1), size=(H, W), mode='bilinear', align_corners=False)
        
        return out, ds2, ds3, ds4


# =============================================================================
# 🎯 Complete Model with BDSCM + Non-local Directional Edge Enhancement
# =============================================================================

class CI_v2_boundary_v2_rb2_gb0_FiLM_ch_nominus_ncdee_bdscm_r32(nn.Module):
    """
    BDSCM + Non-local directional edge enhancement:
    - Dual Encoder (RGB + Grayscale)
    - Band-Decomposed Spectral Covariance Modulation
    - Non-local Directional Edge Enhancement (기존 구조 유지 + attention만 추가)
    """
    def __init__(self, in_channels=3, out_channels=1,
                 rgb_variant='b2', gray_variant='b0',
                 rgb_ckpt=None,
                 gray_ckpt=None, 
                 out_size=None, depthwise_separable=True, norm='gn'):
        super().__init__()
        
        # === Dual Encoders ===
        self.encoder = DualPVTv2Encoder(
            rgb_variant=rgb_variant, 
            gray_variant=gray_variant,
            rgb_ckpt=rgb_ckpt, 
            gray_ckpt=gray_ckpt
        )
        
        encoder_channels = [64, 128, 320, 512]
        
        # === 🎯 Band-Decomposed Spectral Covariance Modulation (각 stage) ===
        self.spectral_mod1 = BDSCMSpectralModulation(encoder_channels[0], rank=32)
        self.spectral_mod2 = BDSCMSpectralModulation(encoder_channels[1], rank=32)
        self.spectral_mod3 = BDSCMSpectralModulation(encoder_channels[2], rank=32)
        self.spectral_mod4 = BDSCMSpectralModulation(encoder_channels[3], rank=16)
        
        # === 🎯 Improved Directional Guidance + Attention (각 stage) ===
        self.boundary1 = NonLocalDirectionalEdgeEnhancement(encoder_channels[0])
        self.boundary2 = NonLocalDirectionalEdgeEnhancement(encoder_channels[1])
        self.boundary3 = NonLocalDirectionalEdgeEnhancement(encoder_channels[2])
        self.boundary4 = NonLocalDirectionalEdgeEnhancement(encoder_channels[3])
        
        # === Feature Fusion ===
        self.fusion1 = nn.Sequential(
            nn.Conv2d(encoder_channels[0] * 1, encoder_channels[0], 1),
            make_gn(encoder_channels[0]),
            nn.ReLU(inplace=True)
        )
        self.fusion2 = nn.Sequential(
            nn.Conv2d(encoder_channels[1] * 1, encoder_channels[1], 1),
            make_gn(encoder_channels[1]),
            nn.ReLU(inplace=True)
        )
        self.fusion3 = nn.Sequential(
            nn.Conv2d(encoder_channels[2] * 1, encoder_channels[2], 1),
            make_gn(encoder_channels[2]),
            nn.ReLU(inplace=True)
        )
        self.fusion4 = nn.Sequential(
            nn.Conv2d(encoder_channels[3] * 1, encoder_channels[3], 1),
            make_gn(encoder_channels[3]),
            nn.ReLU(inplace=True)
        )
        
        # === Decoder ===
        self.decoder = SimpleDecoder(encoder_channels=encoder_channels)
    
        # Print model info
        params_e = sum(p.numel() for p in self.encoder.parameters())
        params_d = sum(p.numel() for p in self.decoder.parameters())
        #params_boundary = sum(p.numel() for p in [self.boundary1, self.boundary2, self.boundary3, self.boundary4])
        print(f"[Model Info - BDSCM]")
        print(f"  Encoder:   {params_e:,} params")
        print(f"  Decoder:   {params_d:,} params")
        #print(f"  Boundary:  {params_boundary:,} params (기존 구조 + attention)")
        print(f"  Total:     {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) RGB input
        Returns:
            out: (B, 1, H, W) segmentation mask
            ds_outputs: list of deep supervision outputs
        """
        # Convert RGB to Grayscale
        x_gray = TF.rgb_to_grayscale(x)
        
        # Dual encoding
        feats_rgb, feats_gray = self.encoder(x, x_gray)
        
        # === Stage-wise Processing ===
        fused_feats = []
        
        for i, (frgb, fgray, spec_mod, boundary) in enumerate(zip(
            feats_rgb, feats_gray,
            [self.spectral_mod1, self.spectral_mod2, self.spectral_mod3, self.spectral_mod4],
            [self.boundary1, self.boundary2, self.boundary3, self.boundary4],
        )):
            # 1. 🎯 BDSCM spectral modulation (FFT guidance from gray)
            guided = spec_mod(frgb, fgray)
            
            # 2. 🎯 Boundary extraction + attention from grayscale
            boundary_enhanced = boundary(guided, fgray)
                        
            fused_feats.append(boundary_enhanced)
        
        # === Decode ===
        out, ds2, ds3, ds4 = self.decoder(fused_feats)
        
        if self.training:
            return out, ds2, ds3, ds4
        else:
            return out
