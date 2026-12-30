"""Encoder, stochastic processor, and decoder for the Hyan model."""

import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ._torch_harmonics.sht import InverseRealSHT
from .weather_swin import SGWeatherSwinTLayer, WeatherSwinTLayer


class PatchEmbed(nn.Module):
    def __init__(
        self, in_chans: int = 3, embed_dim: int = 96, norm_layer: Optional[nn.Module] = None
    ):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.emb_l = nn.Linear(in_chans, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=(120 / 121, 1.0), mode="bilinear", align_corners=False)
        x = x.permute(0, 2, 3, 1)
        x = self.emb_l(x)
        x = x.permute(0, 3, 1, 2)

        return x


class PatchMerging(nn.Module):
    def __init__(self, dim: int, norm_layer: nn.Module = nn.LayerNorm, need_reduction: bool = True):
        super().__init__()
        self.is_swin = False

        self.dim = dim
        self.need_reduction = need_reduction

        self.norm = norm_layer(4 * dim)

        if need_reduction:
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: B, L, C, H, W
        """
        B, L, C, H, W = x.shape

        x = x.permute(0, 1, 3, 4, 2)

        x0 = x[:, :, 0::2, 0::2, :]
        x1 = x[:, :, 1::2, 0::2, :]
        x2 = x[:, :, 0::2, 1::2, :]
        x3 = x[:, :, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.contiguous().view(B, -1, 4 * C)

        x = self.norm(x).contiguous().view(B, L, H // 2, W // 2, 4 * C)

        if self.need_reduction:
            x = self.reduction(x)

        x = x.permute(0, 1, 4, 2, 3)

        return x


class PatchExpand(nn.Module):
    def __init__(self, dim: int, dim_scale: int = 2, norm_layer: nn.Module = nn.LayerNorm):
        super().__init__()
        self.is_swin = False
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: B, L, C, H, W
        """
        B, L, C, H, W = x.shape
        x = x.permute(0, 1, 3, 4, 2)
        x = self.expand(x)

        x = rearrange(x, "b l h w (p1 p2 c)-> b l (h p1) (w p2) c", p1=2, p2=2, c=C // 2)
        x = self.norm(x)

        x = x.permute(0, 1, 4, 2, 3)

        return x


class EncoderLayer(nn.Module):
    def __init__(
        self,
        num_layers: int = 14,
        in_chans: int = 96,
        in_res: Sequence[int] = (120, 240),
        num_heads: int = 6,
        n_layers: int = 2,
        window_size: Tuple[int, int] = (6, 12),
        down_sample: bool = True,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        learnable_emb: bool = False,
    ):
        super().__init__()
        self.swin_layers = nn.ModuleList()

        for _ in range(n_layers):
            self.swin_layers.append(
                WeatherSwinTLayer(
                    num_layers=num_layers,
                    dim=in_chans,
                    in_res=in_res,
                    num_heads=num_heads,
                    window_size=window_size,
                    proj_drop=dropout,
                    drop_path=drop_path,
                    learnable_emb=learnable_emb,
                )
            )

        if down_sample:
            self.down = PatchMerging(in_chans)
        else:
            self.down = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x : B, L, C, H, W
        for layer in self.swin_layers:
            x = layer(x)

        if self.down is not None:
            output = self.down(x)
        else:
            output = x

        return output, x


class Encoder(nn.Module):
    def __init__(
        self,
        in_len: int = 2,
        in_res: Sequence[int] = (121, 240),
        in_chans: Sequence[int] = (4, 13, 13, 13, 13, 13),
        out_chans: int = 128,
        embed_dim: int = 96,
        num_heads: Sequence[int] = (3, 6),
        n_layers: Sequence[int] = (1, 1),
        window_size: Tuple[int, int] = (6, 12),
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.in_len = in_len
        self.in_chans = tuple(in_chans)
        self.n_layers = n_layers

        self.emb_layers = nn.ModuleList()
        self.enc_layers = nn.ModuleList()

        total_l = in_chans[1] + 1

        for i in range(total_l):
            if i == 0:
                self.emb_layers.append(
                    PatchEmbed(
                        in_chans=in_chans[0] * in_len + 2,  # 2 AUX
                        embed_dim=embed_dim,
                    )
                )
            else:
                self.emb_layers.append(
                    PatchEmbed(in_chans=(len(in_chans) - 1) * in_len, embed_dim=embed_dim)
                )

        # PatchEmbed interpolates the 121 input latitudes to 120 rows.
        c_dim = embed_dim
        res = (in_res[0] - 1, in_res[1])

        for i in range(len(n_layers)):
            self.enc_layers.append(
                EncoderLayer(
                    in_chans=c_dim,
                    in_res=res,
                    num_heads=num_heads[i],
                    window_size=window_size,
                    n_layers=n_layers[i],
                    down_sample=i + 1 < len(n_layers),
                    dropout=dropout,
                    drop_path=drop_path,
                    learnable_emb=i == 0,
                )
            )

            if i != len(n_layers) - 1:
                c_dim = c_dim * 2
                res = (res[0] // 2, res[1] // 2)

        self.out_res = res
        self.out_proj = nn.Linear(embed_dim * 2 ** (len(n_layers) - 1), out_chans)

    @staticmethod
    def resort_input(
        data_splits: Tuple[torch.Tensor, ...] | List[torch.Tensor],
    ) -> List[torch.Tensor]:
        # Keep surface channels together and group pressure variables by level.
        pressure = torch.stack(data_splits[1:], dim=1).transpose(1, 2)
        return [data_splits[0], *(pressure[:, i] for i in range(pressure.shape[1]))]

    def forward(
        self, x: torch.Tensor, aux: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if self.in_len not in (1, 2):
            raise ValueError("The encoder expects one or two input frames")
        inputs = torch.split(x, self.in_chans * self.in_len, dim=1)
        groups_per_frame = len(self.in_chans)
        groups = self.resort_input(inputs[:groups_per_frame])
        if self.in_len == 2:
            latest_groups = self.resort_input(inputs[groups_per_frame:])
            groups = [
                torch.cat([earlier, latest], dim=1)
                for earlier, latest in zip(groups, latest_groups, strict=True)
            ]

        # Static fields are appended only to the surface group.
        static_fields = aux.repeat([x.shape[0] // aux.shape[0], 1, 1, 1])
        groups[0] = torch.cat([groups[0], static_fields], dim=1)
        embeddings = [embed(group) for embed, group in zip(self.emb_layers, groups, strict=True)]
        output = torch.stack(embeddings, dim=1)

        skips = list()

        for layer in self.enc_layers:
            output, skip = layer(output)
            skips.append(skip)

        # B, L, C, H, W
        output = output.permute(0, 1, 3, 4, 2)
        output = self.out_proj(output)
        output = output.permute(0, 1, 4, 2, 3)

        return output, skips


class Processor(nn.Module):
    def __init__(
        self,
        in_res: Sequence[int] = (60, 120),
        inout_chans: int = 192,
        num_heads: int = 6,
        n_layers: int = 6,
        window_size: Tuple[int, int] = (6, 12),
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.n_layers = n_layers
        self.inout_chans = inout_chans
        self.isht = InverseRealSHT(
            in_res[0] * 4, in_res[1] * 4, lmax=in_res[0] * 4, grid="equiangular"
        )

        self.norm = nn.RMSNorm(inout_chans)

        self.swin_layers = nn.ModuleList()

        for i in range(n_layers):
            layer_options = dict(
                num_layers=14,
                dim=inout_chans,
                in_res=in_res,
                num_heads=num_heads,
                window_size=window_size,
                proj_drop=dropout,
                drop_path=drop_path,
                learnable_emb=(i == 0),
            )
            if i + 1 < self.n_layers:
                layer = SGWeatherSwinTLayer(**layer_options, noise_inject=True)
            else:
                layer = WeatherSwinTLayer(**layer_options)
            self.swin_layers.append(layer)

        self.npm_0 = PatchMerging(1, need_reduction=False)
        self.npm_1 = PatchMerging(4, need_reduction=False)

    def get_random_seed(self, sample_ratio: int = 1, device: str = "cpu") -> torch.Tensor:
        L_MAX = 120
        LAYER = 14
        alpha = 0
        l_idx = torch.arange(L_MAX, dtype=torch.float32).view(1, 1, -1, 1).to(device)
        m_idx = torch.arange(L_MAX, dtype=torch.float32).view(1, 1, 1, -1).to(device)
        tril_mask = m_idx <= l_idx
        m_zero_mask = m_idx == 0
        sigma_sq = 10.0 ** (-alpha * l_idx) / 10
        # For m > 0 the real and imaginary parts each receive half the variance.
        scale_real = torch.where(
            m_zero_mask,
            torch.sqrt(sigma_sq),
            torch.sqrt(sigma_sq / 2.0),
        )
        scale_imag = torch.where(
            m_zero_mask,
            torch.zeros_like(sigma_sq),
            torch.sqrt(sigma_sq / 2.0),
        )
        real_part = torch.randn(sample_ratio * LAYER, 1, L_MAX, L_MAX, device=device)
        imag_part = torch.randn(sample_ratio * LAYER, 1, L_MAX, L_MAX, device=device)
        real_part = real_part * scale_real * tril_mask
        imag_part = imag_part * scale_imag * tril_mask
        coeffs = torch.complex(real_part, imag_part)
        coeffs = coeffs * tril_mask.to(torch.complex64)

        return self.npm_1(self.npm_0(self.isht(coeffs).reshape(sample_ratio, -1, 1, 120, 240)))

    def forward(self, x: torch.Tensor, sample_ratio: int = 1) -> torch.Tensor:
        # x: B, L, C, H, W
        x = x.permute(0, 1, 3, 4, 2)
        x = self.norm(x).permute(0, 1, 4, 2, 3)

        for i, layer in enumerate(self.swin_layers):
            if i + 1 < self.n_layers:
                noise = self.get_random_seed(sample_ratio, x.device)
                x, _ = layer(x, noise)
            else:
                x = layer(x)

        return x


class DecoderLayer(nn.Module):
    def __init__(
        self,
        in_res: Sequence[int] = (60, 120),
        in_chans: int = 192,
        num_heads: int = 6,
        n_layers: int = 1,
        window_size: Tuple[int, int] = (6, 12),
        up_sample: bool = True,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.n_layers = n_layers

        if up_sample:
            self.up = PatchExpand(dim=in_chans)
            res = [in_res[0] * 2, in_res[1] * 2]
        else:
            self.up = None
            in_chans = in_chans * 2
            res = in_res

        self.proj = nn.Linear(in_chans, in_chans // 2)
        self.swin_layers = nn.ModuleList()

        for _ in range(n_layers):
            self.swin_layers.append(
                WeatherSwinTLayer(
                    num_layers=14,
                    dim=in_chans // 2,
                    in_res=res,
                    num_heads=num_heads,
                    window_size=window_size,
                    proj_drop=dropout,
                    drop_path=drop_path,
                )
            )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # x: B, L, C, H, W
        if self.up is not None:
            x = self.up(x)
        s = skip.repeat(x.shape[0] // skip.shape[0], 1, 1, 1, 1)
        x = self.proj(torch.cat([x, s], dim=2).permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        for i in range(self.n_layers):
            x = self.swin_layers[i](x)

        return x


class OutputProjLayer(nn.Module):
    def __init__(self, embed_dim: int, out_ch: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_l = nn.Linear(embed_dim, out_ch)
        self.scale_factor = (121 / 120, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B, L, C, H, W
        B, L, C, H, W = x.shape
        x = x.permute(0, 1, 3, 4, 2)
        x = self.norm(x)
        x = self.proj_l(x)
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, H, W)
        x = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        ).reshape(B, L, -1, 121, 240)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_res: Sequence[int] = (60, 120),
        in_chans: int = 192,
        out_chans: Sequence[int] = (4, 13, 13, 13, 13, 13),
        embed_dim: int = 96,
        num_heads: Sequence[int] = (6, 3),
        n_layers: Sequence[int] = (1, 1),
        window_size: Tuple[int, int] = (6, 12),
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.out_chans = out_chans

        self.in_proj = nn.Linear(in_chans, embed_dim * 2 ** (len(n_layers) - 1))

        self.dec_layers = nn.ModuleList()
        self.proj_layers = nn.ModuleList()

        res = in_res
        dim = embed_dim * 2 ** (len(n_layers) - 1)

        for i in range(len(n_layers)):
            self.dec_layers.append(
                DecoderLayer(
                    in_chans=dim,
                    in_res=res,
                    num_heads=num_heads[i],
                    window_size=window_size,
                    n_layers=n_layers[i],
                    up_sample=i != 0,
                    dropout=dropout,
                    drop_path=drop_path,
                )
            )

            if i != 0:
                res = [res[0] * 2, res[1] * 2]
                dim = dim // 2

        total_l = out_chans[1] + 1

        for i in range(total_l):
            if i == 0:
                self.proj_layers.append(OutputProjLayer(embed_dim=embed_dim, out_ch=out_chans[0]))
            else:
                self.proj_layers.append(
                    OutputProjLayer(embed_dim=embed_dim, out_ch=len(out_chans) - 1)
                )

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        # x: B, L, C, H, W
        B, L, C, H, W = x.shape
        x = x.permute(0, 1, 3, 4, 2)
        x = self.in_proj(x)
        x = x.permute(0, 1, 4, 2, 3)

        output = x

        for layer, skip in zip(self.dec_layers, reversed(skips), strict=True):
            output = layer(output, skip)

        outputs = list()
        for i in range(L):
            tmp_output = self.proj_layers[i](output[:, i : i + 1])
            outputs.append(tmp_output)

        final_output = torch.cat(outputs[1:], dim=1).transpose(1, 2).reshape(B, -1, 121, 240)
        final_output = torch.cat([outputs[0][:, 0], final_output], dim=1)

        return final_output


class Model(nn.Module):
    def __init__(
        self,
        in_len: int = 2,
        in_res: Sequence[int] = (121, 240),
        in_chans: Sequence[int] = (4, 13, 13, 13, 13, 13, 13),
        embed_dim: int = 96,
        model_dim: int = 144,
        num_heads_enc: Sequence[int] = (3, 6, 6),
        num_heads_bot: int = 6,
        num_heads_dec: Sequence[int] = (6, 6, 3),
        n_layers_enc: Sequence[int] = (1, 1, 1),
        n_layers_bot: int = 32,
        n_layers_dec: Sequence[int] = (1, 1, 1),
        window_size: Tuple[int, int] = (6, 12),
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.time_emb_proj = nn.Linear(16, model_dim)

        # Preserve the encoder prefix used by the released checkpoints.
        self.encodr = Encoder(
            in_len=in_len,
            in_res=in_res,
            in_chans=in_chans,
            out_chans=model_dim,
            embed_dim=embed_dim,
            num_heads=num_heads_enc,
            n_layers=n_layers_enc,
            window_size=window_size,
            dropout=dropout,
            drop_path=drop_path,
        )

        self.processor = Processor(
            inout_chans=model_dim,
            in_res=self.encodr.out_res,
            num_heads=num_heads_bot,
            n_layers=n_layers_bot,
            window_size=window_size,
            dropout=dropout,
            drop_path=drop_path,
        )

        self.decoder = Decoder(
            in_res=self.encodr.out_res,
            in_chans=model_dim,
            out_chans=in_chans,
            embed_dim=embed_dim,
            num_heads=num_heads_dec,
            n_layers=n_layers_dec,
            window_size=window_size,
            dropout=dropout,
            drop_path=drop_path,
        )

        self.register_buffer(
            "weight",
            torch.tensor(
                [1, 0.1, 0.1, 0.1]
                + [
                    0.13202394,
                    0.13110881,
                    0.12837611,
                    0.11763419,
                    0.10680961,
                    0.09335502,
                    0.07760173,
                    0.05993762,
                    0.05052338,
                    0.04079764,
                    0.03082038,
                    0.02065309,
                    0.01035848,
                ]
                * 6,
                dtype=torch.float32,
            ).reshape([1, -1, 1, 1]),
            persistent=False,
        )

        self.register_buffer(
            "lat_weight",
            torch.tensor(self.get_weight(121), dtype=torch.float32).reshape([1, 1, -1, 1]),
            persistent=False,
        )

    @staticmethod
    def get_weight(n_lat: int) -> np.ndarray:
        step = 180 / (n_lat - 1)
        sin_results = list()
        weight = np.zeros((n_lat,), dtype=np.float32)

        for i in range(n_lat):
            if i == 0:
                sin_results.append(
                    math.sin(math.radians(90)) - math.sin(math.radians(90 - step / 2))
                )
            elif i == n_lat - 1:
                sin_results.append(
                    math.sin(math.radians(-90 + step / 2)) - math.sin(math.radians(-90))
                )
            else:
                sin_results.append(
                    math.sin(math.radians(90 - step / 2 - (i - 1) * step))
                    - math.sin(math.radians(90 - step / 2 - i * step))
                )

        sin_sum = sum(sin_results) / n_lat

        for i in range(n_lat):
            weight[i] = sin_results[i] / sin_sum

        return weight

    def load_ckpt(self, ckpt_path: str | Path) -> None:
        """Load a complete Hyan checkpoint, requiring every key and shape to match."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)

    def get_mae_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = torch.abs(x - y) * self.weight * self.lat_weight
        return loss.mean()

    def get_crps_loss(self, x: torch.Tensor, y: torch.Tensor, sample_ratio: int) -> torch.Tensor:
        if sample_ratio < 2 or x.shape[0] != sample_ratio:
            raise ValueError("CRPS requires at least two samples and a matching sample count")
        crps_t1 = (torch.abs(x - y) * self.weight * self.lat_weight).mean()
        crps_t2 = 0

        for i in range(sample_ratio):
            for j in range(i):
                crps_t2 = crps_t2 + (torch.abs(x[i] - x[j]) * self.weight * self.lat_weight).mean()
        crps_t2 = crps_t2 / sample_ratio / (sample_ratio - 1)

        loss = crps_t1 - crps_t2
        return loss

    @staticmethod
    def get_time_emb(date_str: Tuple[str], device: str) -> torch.Tensor:
        ref_date = datetime(1979, 1, 1)
        hours_list = []

        for ds in date_str:
            current_time = datetime.strptime(ds, "%Y-%m-%dT%H:%M:%S")
            delta = current_time - ref_date
            total_hours = delta.total_seconds() / 3600.0
            hours_list.append(total_hours)

        t_tensor = torch.tensor(hours_list, dtype=torch.float32, device=device)  # B

        N = 8
        lambda_min = 24
        lambda_max = 8765.81256

        scales = torch.logspace(
            torch.log10(torch.tensor(lambda_min)),
            torch.log10(torch.tensor(lambda_max)),
            steps=N,
            device=device,
        )  # N

        angles = 2 * torch.pi * t_tensor.unsqueeze(1) / scales.unsqueeze(0)  # B N

        sin_vals = torch.sin(angles)
        cos_vals = torch.cos(angles)

        time_emb = torch.cat([sin_vals, cos_vals], dim=1)  # B 2N

        return time_emb.reshape(len(date_str), 1, 1, 1, 16)

    def forecast(
        self, x: torch.Tensor, aux: torch.Tensor, date_str: Tuple[str], sample_ratio: int = 1
    ) -> torch.Tensor:
        time_emb = self.get_time_emb(date_str, x.device)

        output, skips = self.encodr(x, aux)

        output = output.permute(0, 1, 3, 4, 2)
        output = output + self.time_emb_proj(time_emb)
        output = output.permute(0, 1, 4, 2, 3)

        output = self.processor(output, sample_ratio)
        output = self.decoder(output, skips)

        return output

    def pretrain(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        aux: torch.Tensor,
        date_str: Tuple[str],
        sample_ratio: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.forecast(x, aux, date_str, sample_ratio)
        return output, self.get_mae_loss(output, y)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        aux: torch.Tensor,
        data_str: Tuple[str],
        flag: str,
        sample_ratio: int = 1,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if flag == "pretrain":
            return self.pretrain(x, y, aux, data_str, sample_ratio)
        if flag == "forecast":
            return self.forecast(x, aux, data_str, sample_ratio)
        raise ValueError(f"Unknown model mode {flag!r}")
