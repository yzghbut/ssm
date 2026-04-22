from functools import partial

import torch
import torch.nn as nn
import spconv.pytorch as spconv
import flash_attn
from timm.layers import DropPath

from libs.srope import MBLieRoPE
from models.builder import MODELS
from models.modules import PointModule, PointSequential, Embedding, GridPooling, GridUnpooling
from models.utils import offset2bincount
from models.utils.structure import Point

try:
    from mamba_ssm import Mamba2
except Exception:
    Mamba2 = None


def _expand_stage_value(value, num_stages):
    if isinstance(value, (list, tuple)):
        assert len(value) == num_stages
        return tuple(value)
    return (value,) * num_stages


def _expand_stage_bases(value, num_stages):
    if value is None:
        return (None,) * num_stages
    if isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(
        value[0], (list, tuple)
    ):
        assert len(value) == num_stages
        return tuple(None if stage is None else tuple(stage) for stage in value)
    return (tuple(value),) * num_stages


class FallbackMamba2(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        hidden = max(d_model, int(d_model * expand))
        self.in_proj = nn.Linear(d_model, hidden * 2, bias=False)
        self.dwconv = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=hidden,
            bias=True,
        )
        self.state_proj = nn.Linear(hidden, d_state, bias=False)
        self.state_gate = nn.Linear(d_state, hidden, bias=False)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        value = self.dwconv(value.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        value = self.act(value)
        state = torch.tanh(self.state_proj(value))
        value = value * torch.sigmoid(gate) * torch.sigmoid(self.state_gate(state))
        return self.out_proj(value)


def build_mamba_layer(channels, d_state, d_conv, expand):
    if Mamba2 is not None:
        return Mamba2(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
    return FallbackMamba2(
        d_model=channels,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
    )


class PointMamba(PointModule):
    def __init__(self, channels, d_state=16, d_conv=4, expand=2, order_index=0):
        super().__init__()
        self.channels = channels
        self.order_index = order_index
        self.mamba_fwd = build_mamba_layer(channels, d_state, d_conv, expand)
        self.mamba_bwd = build_mamba_layer(channels, d_state, d_conv, expand)
        self.fuse = nn.Linear(2 * channels, channels, bias=False)
        self.out_norm = nn.LayerNorm(channels)

    @staticmethod
    def _flatten_valid_tokens(padded, lengths):
        return torch.cat(
            [padded[i, : length] for i, length in enumerate(lengths.tolist())], dim=0
        )

    def forward(self, point: Point):
        assert (
            "serialized_order" in point.keys()
        ), "PointMamba requires serialized_order. Enable serialization before the block."

        order = point.serialized_order[self.order_index]
        inverse = point.serialized_inverse[self.order_index]
        lengths = offset2bincount(point.offset)

        ordered_feat = point.feat[order]
        sequences = ordered_feat.split(lengths.tolist())
        padded_fwd = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        padded_bwd = nn.utils.rnn.pad_sequence(
            [seq.flip(0) for seq in sequences], batch_first=True
        )

        out_fwd = self.mamba_fwd(padded_fwd)
        out_bwd = self.mamba_bwd(padded_bwd)
        out_fwd = self._flatten_valid_tokens(out_fwd, lengths)
        out_bwd = torch.cat(
            [
                out_bwd[i, : length].flip(0)
                for i, length in enumerate(lengths.tolist())
            ],
            dim=0,
        )

        point.feat = self.out_norm(self.fuse(torch.cat([out_fwd, out_bwd], dim=-1)))[
            inverse
        ]
        return point


class PointROPEAttention(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size,
        rope_freq,
        rope_bases=None,
        rope_base_z_scale=0.3,
        rope_learnable_gate=True,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.order_index = order_index

        self.patch_size = patch_size
        self.attn_drop = attn_drop

        self.qkv = torch.nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = torch.nn.Linear(channels, channels)
        self.proj_drop = torch.nn.Dropout(proj_drop)
        self.softmax = torch.nn.Softmax(dim=-1)

        head_dim = channels // num_heads
        if rope_bases is None:
            rope_bases = (rope_freq,)
            n_bands = 1
        else:
            rope_bases = tuple(rope_bases)
            n_bands = len(rope_bases)

        assert head_dim % n_bands == 0, (
            f"head_dim {head_dim} must be divisible by n_bands {n_bands}. "
            "Update channels/heads or reduce the number of rope bands."
        )
        self.rope = MBLieRoPE(
            head_dim=head_dim,
            n_bands=n_bands,
            bases=rope_bases,
            z_aniso=rope_base_z_scale,
            learnable_directions=True,
            learnable_generators=True,
            learnable_gate=rope_learnable_gate,
            phase_table_size=2048,
            coord_scale=1.0,
        )

    def forward(self, point):

        H = self.num_heads
        C = self.channels

        pad, unpad, cu_seqlens = point.get_padding_and_inverse(self.patch_size)

        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        if "coord" in point.keys():
            pos = point.coord[order]
        else:
            pos = point.grid_coord[order].float() * point.grid_size

        qkv = self.qkv(point.feat)[order]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(-1, H, C // H)
        k = k.reshape(-1, H, C // H)

        q = self.rope(q.float(), pos).to(qkv.dtype)
        k = self.rope(k.float(), pos).to(qkv.dtype)

        qkv_rotated = torch.stack(
            [q, k, v.reshape(-1, H, C // H)], dim=1
        )

        feat = flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv_rotated.to(torch.float16),
            cu_seqlens,
            max_seqlen=self.patch_size,
            dropout_p=self.attn_drop if self.training else 0,
            softmax_scale=self.scale,
        ).reshape(-1, C)

        feat = feat.to(qkv.dtype)
        feat = feat[inverse]

        # ffn
        feat = self.proj(feat)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        cpe_indice_key=None,
        enable_conv=True,
        enable_mamba=False,
        enable_attn=True,
        rope_freq=100.0,
        rope_bases=None,
        rope_base_z_scale=0.3,
        rope_learnable_gate=True,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm

        self.enable_conv = enable_conv
        self.enable_mamba = enable_mamba
        self.enable_attn = enable_attn

        if self.enable_conv:
            self.conv = PointSequential(
                spconv.SubMConv3d(
                    channels,
                    channels,
                    kernel_size=3,
                    bias=True,
                    indice_key=cpe_indice_key,
                ),
                nn.Linear(channels, channels),
                norm_layer(channels),
            )
        else:
            self.norm0 = PointSequential(
                norm_layer(channels),
            )

        if self.enable_mamba:
            self.norm_m = PointSequential(norm_layer(channels))
            self.mamba = PointMamba(
                channels=channels,
                d_state=mamba_d_state,
                d_conv=mamba_d_conv,
                expand=mamba_expand,
                order_index=order_index,
            )
            self.drop_path_m = PointSequential(
                DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )

        if self.enable_attn:
            self.norm1 = PointSequential(norm_layer(channels))
            self.attn = PointROPEAttention(
                channels=channels,
                patch_size=patch_size,
                rope_freq=rope_freq,
                rope_bases=rope_bases,
                rope_base_z_scale=rope_base_z_scale,
                rope_learnable_gate=rope_learnable_gate,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                order_index=order_index,
            )
            self.norm2 = PointSequential(norm_layer(channels))
            self.mlp = PointSequential(
                MLP(
                    in_channels=channels,
                    hidden_channels=int(channels * mlp_ratio),
                    out_channels=channels,
                    act_layer=act_layer,
                    drop=proj_drop,
                )
            )
            self.drop_path = PointSequential(
                DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )

    def forward(self, point: Point):
        if self.enable_conv:
            shortcut = point.feat
            point = self.conv(point)
            point.feat = shortcut + point.feat
        else:
            point = self.norm0(point)

        if self.enable_mamba:
            shortcut = point.feat
            if self.pre_norm:
                point = self.norm_m(point)
            point = self.drop_path_m(self.mamba(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm_m(point)

        if self.enable_attn:
            shortcut = point.feat
            if self.pre_norm:
                point = self.norm1(point)
            point = self.drop_path(self.attn(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm1(point)

            shortcut = point.feat
            if self.pre_norm:
                point = self.norm2(point)
            point = self.drop_path(self.mlp(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm2(point)

        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


@MODELS.register_module(name=["LitePT", "SSMRopePT"])
class LitePT(PointModule):
    def __init__(
        self,
        in_channels=4,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_mamba=(False, False, False, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        enc_rope_bases=None,
        enc_rope_base_z_scale=0.3,
        enc_rope_learnable_gate=True,
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_mamba=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        dec_rope_bases=None,
        dec_rope_base_z_scale=0.3,
        dec_rope_learnable_gate=True,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enc_mode=False,
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.enc_mode = enc_mode
        self.shuffle_orders = shuffle_orders

        self.enc_conv = enc_conv
        self.enc_mamba = enc_mamba
        self.enc_attn = enc_attn
        self.dec_conv = dec_conv
        self.dec_mamba = dec_mamba
        self.dec_attn = dec_attn

        enc_rope_bases = _expand_stage_bases(enc_rope_bases, self.num_stages)
        enc_rope_base_z_scale = _expand_stage_value(
            enc_rope_base_z_scale, self.num_stages
        )
        enc_rope_learnable_gate = _expand_stage_value(
            enc_rope_learnable_gate, self.num_stages
        )

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.num_stages == len(enc_conv)
        assert self.num_stages == len(enc_mamba)
        assert self.num_stages == len(enc_attn)
        assert self.num_stages == len(enc_rope_freq)
        assert self.enc_mode or self.num_stages == len(dec_depths) + 1
        assert self.enc_mode or self.num_stages == len(dec_channels) + 1
        assert self.enc_mode or self.num_stages == len(dec_num_head) + 1
        assert self.enc_mode or self.num_stages == len(dec_patch_size) + 1
        assert self.enc_mode or self.num_stages == len(dec_conv) + 1
        assert self.enc_mode or self.num_stages == len(dec_mamba) + 1
        assert self.enc_mode or self.num_stages == len(dec_attn) + 1
        assert self.enc_mode or self.num_stages == len(dec_rope_freq) + 1

        # norm layers
        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm

        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[
                sum(enc_depths[:s]) : sum(enc_depths[: s + 1])
            ]
            enc = PointSequential()
            if s > 0:
                enc.add(
                    GridPooling(
                        in_channels=enc_channels[s - 1],
                        out_channels=enc_channels[s],
                        stride=stride[s - 1],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                        re_serialization=enc_attn[s] or enc_mamba[s],
                        serialization_order=self.order
                    ),

                    name="down",
                )
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_conv=enc_conv[s],
                        enable_mamba=enc_mamba[s],
                        enable_attn=enc_attn[s],
                        rope_freq=enc_rope_freq[s],
                        rope_bases=enc_rope_bases[s],
                        rope_base_z_scale=enc_rope_base_z_scale[s],
                        rope_learnable_gate=enc_rope_learnable_gate[s],
                        mamba_d_state=mamba_d_state,
                        mamba_d_conv=mamba_d_conv,
                        mamba_expand=mamba_expand,
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder
        if not self.enc_mode:
            dec_rope_bases = _expand_stage_bases(dec_rope_bases, self.num_stages - 1)
            dec_rope_base_z_scale = _expand_stage_value(
                dec_rope_base_z_scale, self.num_stages - 1
            )
            dec_rope_learnable_gate = _expand_stage_value(
                dec_rope_learnable_gate, self.num_stages - 1
            )
            dec_drop_path = [
                x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
            ]
            self.dec = PointSequential()
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[
                    sum(dec_depths[:s]) : sum(dec_depths[: s + 1])
                ]
                dec_drop_path_.reverse()
                dec = PointSequential()
                dec.add(
                    GridUnpooling(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                    ),

                    name="up",
                )
                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            channels=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            qk_scale=qk_scale,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=ln_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            cpe_indice_key=f"stage{s}",
                            enable_conv=dec_conv[s],
                            enable_mamba=dec_mamba[s],
                            enable_attn=dec_attn[s],
                            rope_freq=dec_rope_freq[s],
                            rope_bases=dec_rope_bases[s],
                            rope_base_z_scale=dec_rope_base_z_scale[s],
                            rope_learnable_gate=dec_rope_learnable_gate[s],
                            mamba_d_state=mamba_d_state,
                            mamba_d_conv=mamba_d_conv,
                            mamba_expand=mamba_expand,
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

    def forward(self, data_dict):
        """
        data_dict is the batched input point cloud, it should contain as least:
        1. feat [N, input_dim]: input feature for the point cloud
        2. grid_coord [N, 3]: voxelized coordinate after grid sampling 
           or/and
           coord [N, 3]: original coordinate + grid_size: grid_size used for grid sampling
        3. offset [batch_size]: separator of point clouds in batched data
           or/and
           batch [N]: batch index of each point
        """
        point = Point(data_dict)
        if self.enc_attn[0] or self.enc_mamba[0]:
            point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()

        point = self.embedding(point)
        point = self.enc(point)

        if not self.enc_mode:
            point = self.dec(point)

        return point
