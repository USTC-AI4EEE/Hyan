import math
from collections.abc import Sequence
from typing import Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, ndgrid, to_2tuple

_int_or_tuple_2_t = Union[int, Tuple[int, int]]


def window_partition(
    x: torch.Tensor,
    window_size: Tuple[int, int],
) -> torch.Tensor:
    """Partition into non-overlapping windows.

    Args:
        x: Input tensor of shape (B, H, W, C).
        window_size: Window size (height, width).

    Returns:
        Windows tensor of shape (num_windows*B, window_size[0], window_size[1], C).
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size[0], window_size[0], W // window_size[1], window_size[1], C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], C)
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: Tuple[int, int],
    img_size: Tuple[int, int],
) -> torch.Tensor:
    """Merge windows back to feature map.

    Args:
        windows: Windows tensor of shape (num_windows * B, window_size[0], window_size[1], C).
        window_size: Window size (height, width).
        img_size: Image size (height, width).

    Returns:
        Feature map tensor of shape (B, H, W, C).
    """
    H, W = img_size
    C = windows.shape[-1]
    x = windows.view(
        -1, H // window_size[0], W // window_size[1], window_size[0], window_size[1], C
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, C)
    return x


class WindowAttention(nn.Module):
    """Window based multi-head self attention (W-MSA) module with relative position bias.

    Supports both shifted and non-shifted window attention with continuous relative
    position bias and cosine attention.
    """

    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        qkv_bias_separate: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        device=None,
        dtype=None,
    ) -> None:
        """Initialize window attention module.

        Args:
            dim: Number of input channels.
            window_size: The height and width of the window.
            num_heads: Number of attention heads.
            qkv_bias: If True, add a learnable bias to query, key, value.
            qkv_bias_separate: If True, use separate bias for q, k, v projections.
            attn_drop: Dropout ratio of attention weight.
            proj_drop: Dropout ratio of output.
        """
        dd = {"device": device, "dtype": dtype}
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        self.qkv_bias_separate = qkv_bias_separate

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1), **dd)))

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True, **dd),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False, **dd),
        )

        self.qkv = nn.Linear(dim, dim * 3, bias=False, **dd)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim, **dd))
            self.register_buffer("k_bias", torch.zeros(dim, **dd), persistent=False)
            self.v_bias = nn.Parameter(torch.zeros(dim, **dd))
        else:
            self.q_bias = None
            self.k_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, **dd)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

        self._make_pair_wise_relative_positions(**dd)

    def _make_pair_wise_relative_positions(self, device=None, dtype=None) -> None:
        """Create pair-wise relative position index and coordinates table."""
        # get relative_coords_table
        relative_coords_h = torch.arange(
            -(self.window_size[0] - 1), self.window_size[0], device=device, dtype=torch.float32
        )
        relative_coords_w = torch.arange(
            -(self.window_size[1] - 1), self.window_size[1], device=device, dtype=torch.float32
        )
        relative_coords_table = torch.stack(ndgrid(relative_coords_h, relative_coords_w))
        relative_coords_table = (
            relative_coords_table.permute(1, 2, 0).contiguous().unsqueeze(0)
        )  # 1, 2*Wh-1, 2*Ww-1, 2

        relative_coords_table[:, :, :, 0] /= self.window_size[0] - 1
        relative_coords_table[:, :, :, 1] /= self.window_size[1] - 1

        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = (
            torch.sign(relative_coords_table)
            * torch.log2(torch.abs(relative_coords_table) + 1.0)
            / math.log2(8)
        )
        self.register_buffer(
            "relative_coords_table", relative_coords_table.to(dtype=dtype), persistent=False
        )

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0], device=device, dtype=torch.long)
        coords_w = torch.arange(self.window_size[1], device=device, dtype=torch.long)
        coords = torch.stack(ndgrid(coords_h, coords_w))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass of window attention.

        Args:
            x: Input features with shape of (num_windows*B, N, C).
            mask: Attention mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None.

        Returns:
            Output features with shape of (num_windows*B, N, C).
        """
        B_, N, C = x.shape

        if self.q_bias is None:
            qkv = self.qkv(x)
        else:
            qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
            if self.qkv_bias_separate:
                qkv = self.qkv(x)
                qkv += qkv_bias
            else:
                qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # cosine attention
        attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
        logit_scale = torch.clamp(self.logit_scale, max=math.log(1.0 / 0.01)).exp()
        attn = attn * logit_scale

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(
            -1, self.num_heads
        )
        relative_position_bias = relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1
        ).contiguous()  # nH, Wh*Ww, Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            num_win = mask.shape[0]
            attn = attn.view(-1, num_win, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, input_dim, bias=False)
        self.up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        x = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return x


class AxialAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, attn_drop=0.0, proj_drop=0.0):
        """Attend across the vertical levels at each grid point."""
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by a positive number of heads")
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(attn_drop)
        self.proj_dropout = nn.Dropout(proj_drop)
        self.norm = nn.RMSNorm(embed_dim)

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))

    def forward(self, x: torch.Tensor):
        B, H, W, L, C = x.shape

        x_reshaped = x.reshape(B * H * W, L, C)

        qkv = self.qkv(x_reshaped).reshape(B * H * W, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
        logit_scale = torch.clamp(self.logit_scale, max=math.log(1.0 / 0.01)).exp()
        attn_scores = attn_scores * logit_scale

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(B * H * W, L, C)

        attn_output = self.out_proj(attn_output)
        attn_output = self.proj_dropout(attn_output)

        x_reshaped = self.norm(attn_output)

        x_out = x_reshaped.reshape(B, H, W, L, C)
        return x_out


class SGNoiseInjection(nn.Module):
    """Blend spatially correlated noise with the features at each level."""

    def __init__(self, dim: int, noise_dim: int):
        super().__init__()

        self.logit = nn.Sequential(nn.Linear(dim, dim // 4), nn.SiLU(), nn.Linear(dim // 4, dim))
        self.noise_norm = nn.BatchNorm1d(dim)
        self.amp_gate = nn.Sigmoid()

        self.noise_proj = nn.Linear(14 * noise_dim, 14 * dim, bias=False)

        nn.init.normal_(self.logit[0].weight, std=0.2)
        nn.init.constant_(self.logit[0].bias, -2.0)

    def forward(self, x: torch.Tensor, noise: torch.Tensor, shape: Tuple[int, int, int, int, int]):
        """
        x:    [B, -1, C]
        noise: [B, L, noise_dim, H, W]
        """
        B, L, H, W, C = shape
        x = x.reshape(B, L, H, W, C).permute(0, 2, 3, 1, 4).reshape(-1, L, C)
        noise = noise.permute(0, 3, 4, 1, 2).reshape(B * H * W, -1)

        projected_noise = self.noise_proj(noise).reshape(-1, L, C).permute(0, 2, 1)
        projected_noise = self.noise_norm(projected_noise).permute(0, 2, 1)
        gate = self.amp_gate(self.logit(x))

        blended = torch.sqrt(gate) * projected_noise + torch.sqrt(1 - gate) * x
        blended = blended.reshape(B, H, W, L, C).permute(0, 3, 1, 2, 4).reshape(B, -1, C)
        gate = gate.reshape(B, H, W, L, C).permute(0, 3, 1, 2, 4)
        return blended, gate


class _WeatherSwinTBlock(nn.Module):
    """Modified Swin Transformer V2 Block.

    A modified transformer block with window attention and shifted window attention
    for modeling long-range dependencies efficiently.
    """

    def __init__(
        self,
        dim: int,
        in_res: _int_or_tuple_2_t,
        num_heads: int,
        window_size: _int_or_tuple_2_t = 7,
        shift_size: _int_or_tuple_2_t = 0,
        always_partition: bool = False,
        dynamic_mask: bool = False,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: Type[nn.Module] = nn.RMSNorm,
        device=None,
        dtype=None,
        *,
        noise_inject: bool = False,
    ):
        """
        Args:
            dim: Number of input channels.
            in_res: Input resolution.
            num_heads: Number of attention heads.
            window_size: Window size.
            shift_size: Shift size for SW-MSA.
            always_partition: Always partition into full windows and shift
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: If True, add a learnable bias to query, key, value.
            proj_drop: Dropout rate.
            attn_drop: Attention dropout rate.
            drop_path: Stochastic depth rate.
            act_layer: Activation layer.
            norm_layer: Normalization layer.
        """
        dd = {"device": device, "dtype": dtype}
        super().__init__()
        self.dim = dim
        self.in_res = to_2tuple(in_res)
        self.num_heads = num_heads
        self.target_shift_size = to_2tuple(shift_size)  # store for later resize
        self.always_partition = always_partition
        self.dynamic_mask = dynamic_mask
        self.window_size, self.shift_size = self._calc_window_shift(window_size, shift_size)
        self.window_area = self.window_size[0] * self.window_size[1]
        self.mlp_ratio = mlp_ratio

        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            **dd,
        )
        self.norm1 = norm_layer(dim, **dd)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.axial_attn = AxialAttention(dim, num_heads, attn_drop, proj_drop)

        self.norm2 = norm_layer(dim, **dd)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.glu = SwiGLU(
            input_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
        )

        self.dropout = nn.Dropout(proj_drop)
        self.noise_inject = noise_inject
        if noise_inject:
            # The spelling of this attribute is part of the checkpoint keys.
            self.pertubation_layer = SGNoiseInjection(dim, 16)

        self.norm3 = norm_layer(dim, **dd)
        self.drop_path3 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.register_buffer(
            "attn_mask",
            None if self.dynamic_mask else self.get_attn_mask(**dd),
            persistent=False,
        )

    def get_attn_mask(
        self,
        x: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Generate attention mask for shifted window attention.

        Args:
            x: Input tensor for dynamic shape calculation.

        Returns:
            Attention mask or None if no shift.
        """
        if any(self.shift_size):
            # calculate attention mask for SW-MSA
            if x is None:
                img_mask = torch.zeros((1, *self.in_res, 1), device=device, dtype=dtype)  # 1 H W 1
            else:
                img_mask = torch.zeros(
                    (1, x.shape[1], x.shape[2], 1), device=x.device, dtype=x.dtype
                )  # 1 H W 1
            cnt = 0
            for h in (
                (0, -self.window_size[0]),
                (-self.window_size[0], -self.shift_size[0]),
                (-self.shift_size[0], None),
            ):
                # Modified -> lon repeat
                for w in (
                    (0, -self.window_size[1]),
                    (-self.window_size[1], None),
                ):
                    img_mask[:, h[0] : h[1], w[0] : w[1], :] = cnt
                    cnt += 1
            mask_windows = window_partition(
                img_mask, self.window_size
            )  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(-1, self.window_area)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
                attn_mask == 0, float(0.0)
            )
        else:
            attn_mask = None
        return attn_mask

    def _calc_window_shift(
        self,
        target_window_size: _int_or_tuple_2_t,
        target_shift_size: Optional[_int_or_tuple_2_t] = None,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Calculate window size and shift size based on input resolution.

        Args:
            target_window_size: Target window size.
            target_shift_size: Target shift size.

        Returns:
            Tuple of (adjusted_window_size, adjusted_shift_size).
        """
        target_window_size = to_2tuple(target_window_size)
        if target_shift_size is None:
            # if passed value is None, recalculate from default window_size // 2 if it was active
            target_shift_size = self.target_shift_size
            if any(target_shift_size):
                # if there was previously a non-zero shift, recalculate based on current window_size
                target_shift_size = (target_window_size[0] // 2, target_window_size[1] // 2)
        else:
            target_shift_size = to_2tuple(target_shift_size)

        if self.always_partition:
            return target_window_size, target_shift_size

        target_window_size = to_2tuple(target_window_size)
        target_shift_size = to_2tuple(target_shift_size)
        window_size = [
            r if r <= w else w for r, w in zip(self.in_res, target_window_size, strict=True)
        ]
        shift_size = [
            0 if r <= w else s
            for r, w, s in zip(self.in_res, window_size, target_shift_size, strict=True)
        ]
        return tuple(window_size), tuple(shift_size)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        """Apply windowed attention with optional shift.

        Args:
            x: Input tensor of shape (B, L, H, W, C).

        Returns:
            Output tensor of shape (B, L, H, W, C).
        """
        B, L, H, W, C = x.shape

        x = x.reshape(B * L, H, W, C)

        # cyclic shift
        has_shift = any(self.shift_size)
        if has_shift:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(1, 2)
            )
        else:
            shifted_x = x

        pad_h = (self.window_size[0] - H % self.window_size[0]) % self.window_size[0]
        pad_w = (self.window_size[1] - W % self.window_size[1]) % self.window_size[1]
        shifted_x = torch.nn.functional.pad(shifted_x, (0, 0, 0, pad_w, 0, pad_h))
        _, Hp, Wp, _ = shifted_x.shape

        # partition windows
        x_windows = window_partition(
            shifted_x, self.window_size
        )  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_area, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        if getattr(self, "dynamic_mask", False):
            attn_mask = self.get_attn_mask(shifted_x)
        else:
            attn_mask = self.attn_mask
        attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], C)
        shifted_x = window_reverse(attn_windows, self.window_size, (Hp, Wp))  # B H' W' C
        shifted_x = shifted_x[:, :H, :W, :].contiguous()

        # reverse cyclic shift
        if has_shift:
            x = torch.roll(shifted_x, shifts=self.shift_size, dims=(1, 2))
        else:
            x = shifted_x
        return x.reshape(B, L, H, W, C)

    def _attend(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.norm1(self._attn(x)))
        x = x.permute(0, 2, 3, 1, 4)
        x = x + self.drop_path2(self.norm2(self.axial_attn(x)))
        return x.permute(0, 3, 1, 2, 4)

    def _feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm3(self.dropout(self.glu(x)))


class WeatherSwinTBlock(_WeatherSwinTBlock):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, levels, height, width, channels = x.shape
        x = self._attend(x).reshape(batch, -1, channels)
        x = x + self.drop_path3(self._feed_forward(x))
        return x.reshape(batch, levels, height, width, channels)


class SGWeatherSwinTBlock(_WeatherSwinTBlock):
    """Swin block that can inject noise into the feed-forward residual."""

    def forward(
        self, x: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, levels, height, width, channels = x.shape
        x = self._attend(x).reshape(batch, -1, channels)
        residual = self._feed_forward(x)
        gate = None
        if self.noise_inject:
            if noise is None:
                raise ValueError("Noise injection requires a noise tensor")
            residual, gate = self.pertubation_layer(
                residual, noise, (batch, levels, height, width, channels)
            )
        x = x + self.drop_path3(residual)
        return x.reshape(batch, levels, height, width, channels), gate


class WeatherSwinTLayer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim: int,
        in_res: Sequence[int],
        num_heads: int,
        window_size: Tuple[int, int] = (6, 12),
        global_attn: bool = False,
        learnable_emb: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.is_swin = True
        self.learnable_emb = learnable_emb

        self.swin_0 = WeatherSwinTBlock(
            dim=dim,
            in_res=in_res,
            num_heads=num_heads,
            window_size=window_size if not global_attn else in_res,
            attn_drop=attn_drop,
            proj_drop=0,
            drop_path=drop_path,
        )

        self.swin_1 = WeatherSwinTBlock(
            dim=dim,
            in_res=in_res,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=(window_size[0] // 2, window_size[1] // 2),
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
        )

        if learnable_emb:
            self.emb = nn.Parameter(
                torch.randn([1, num_layers, dim, in_res[0], in_res[1]], dtype=torch.float32)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B, L, C, H, W = x.shape
        if self.learnable_emb:
            x = x + self.emb
        x = x.permute(0, 1, 3, 4, 2)
        x = self.swin_0(x)
        x = self.swin_1(x)
        x = x.permute(0, 1, 4, 2, 3)
        return x


class SGWeatherSwinTLayer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim: int,
        in_res: Sequence[int],
        num_heads: int,
        window_size: Tuple[int, int] = (6, 12),
        global_attn: bool = False,
        learnable_emb: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        noise_inject: bool = False,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.is_swin = True
        self.learnable_emb = learnable_emb

        self.swin_0 = SGWeatherSwinTBlock(
            dim=dim,
            in_res=in_res,
            num_heads=num_heads,
            window_size=window_size if not global_attn else in_res,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            noise_inject=False,
        )

        self.swin_1 = SGWeatherSwinTBlock(
            dim=dim,
            in_res=in_res,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=(window_size[0] // 2, window_size[1] // 2),
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            noise_inject=noise_inject,
        )

        if learnable_emb:
            self.emb = nn.Parameter(
                torch.randn([1, num_layers, dim, in_res[0], in_res[1]], dtype=torch.float32)
            )

    def forward(
        self, x: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # B, L, C, H, W = x.shape
        if self.learnable_emb:
            x = x + self.emb
        x = x.permute(0, 1, 3, 4, 2)
        x, _ = self.swin_0(x, noise)
        x, gate = self.swin_1(x, noise)
        x = x.permute(0, 1, 4, 2, 3)
        return x, gate
