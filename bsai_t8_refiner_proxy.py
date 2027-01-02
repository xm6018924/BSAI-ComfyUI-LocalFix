"""BSAI LocalFix: MAGI-2 原生 refiner 数据代理（S4，dense 单设备路径）。

本模块属 ``_BSAI_LocalFix`` 自愈层，**不改 T8 上游源码**。忠实移植官方
``inference/pipeline/refiner_data_proxy.py`` 的 ``SingleData`` 打包口径，剥离官方
依赖的 ``VarlenHandler`` / flash-attn local-attn / window token 重排（现阶段走纯
dense 注意力，窗口化留作性能优化）。

打包顺序（官方固定，勿改）：
  1. video_x_t   [Nv, 48]   低清潜变量条件（img2tokens 后）
  2. audio_x_t   [Na, 64]   音频潜变量
  3. txt_feat    [Nt, 5120] 文本特征
  4. ref_audio   [Nra,64]   参考音频特征
  5. ref_video   [Nrv, 48]  参考视频特征

通道维 pad 到各组最大通道（5120）；Adapter 按模态掩码切片各自输入维，padding 行不参与。

配置口径（官方 ``configs/magi2_refiner.json``）：
  patch_size=1 / t_patch_size=1 / frame_receptive_field=11 /
  spatial_rope_interpolation="extra" / coords_style="v1" / text_offset=0。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from bsai_t8_refiner import RefinerArchConfig
from bsai_t8_refiner_model import VIDEO, AUDIO, TEXT

# 官方 evaluation_config 固化值
REFINER_GUIDANCE_VIDEO = 2.0
REFINER_GUIDANCE_AUDIO = 5.0
REFINER_NOISE_VALUE = 220
REFINER_AUDIO_NOISE_SCALE = -1.0
REFINER_STEPS = 5
REFINER_SHIFT = 5.0


def get_coords(
    shape: Tuple[int, int, int],
    ref_feat_shape: Tuple[int, int, int],
    offset_thw: Tuple[int, int, int] = (0, 0, 0),
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """生成 9 维坐标：(t,h,w, T,H,W, refT,refH,refW)。对齐官方 ``get_coords``。"""
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape
    off_t, off_h, off_w = offset_thw

    time_rng = torch.arange(ori_t, device=device, dtype=dtype) + off_t
    height_rng = torch.arange(ori_h, device=device, dtype=dtype) + off_h
    width_rng = torch.arange(ori_w, device=device, dtype=dtype) + off_w
    tg, hg, wg = torch.meshgrid(time_rng, height_rng, width_rng, indexing="ij")
    coords = torch.stack([tg, hg, wg], dim=-1).reshape(-1, 3)
    meta = torch.tensor([ori_t, ori_h, ori_w, ref_t, ref_h, ref_w],
                        device=device, dtype=dtype)
    meta = meta.expand(coords.size(0), -1)
    return torch.cat([coords, meta], dim=-1)


def img2tokens(x: torch.Tensor) -> torch.Tensor:
    """[B,C,t,h,w] -> [B, t*h*w, C]。patch=1，等价 reshape（对齐官方 img2col 展开）。"""
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c).contiguous()


@dataclass
class RefinerPacked:
    """单 batch 打包结果：模型前向三序列 + 反拆所需的分组长度/掩码。"""

    token_sequence: torch.Tensor          # [N, maxch]
    coords: torch.Tensor                  # [N, 9]
    modality_mapping: torch.Tensor        # [N]
    lengths: Dict[str, int] = field(default_factory=dict)
    masks: Dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def video_out(self) -> torch.Tensor:
        """视频输出：首段视频 token（前 n_video 行）前 48 列。"""
        nv = self.lengths["video"]
        return self.token_sequence[:nv, :48]

    @property
    def audio_out(self) -> torch.Tensor:
        """音频输出：音频段（视频段之后）前 64 列。"""
        nv, na = self.lengths["video"], self.lengths["audio"]
        return self.token_sequence[nv:nv + na, :64]


class RefinerProxy:
    """refiner 条件打包 / 反拆。batch=1，dense 路径。"""

    def __init__(
        self,
        t: int,
        h: int,
        w: int,
        patch_size: int = 1,
        t_patch_size: int = 1,
        spatial_rope_interpolation: str = "extra",
        text_offset: int = 0,
    ):
        self.t = t
        self.h = h
        self.w = w
        self.patch_size = patch_size
        self.t_patch_size = t_patch_size
        self.interp = spatial_rope_interpolation
        self.text_offset = text_offset

    # ------------------------------------------------------------------
    # 坐标
    # ------------------------------------------------------------------
    def _video_coords(self, n_video: int) -> torch.Tensor:
        p, tp = self.patch_size, self.t_patch_size
        shape = (self.t // tp, self.h // p, self.w // p)
        if self.interp == "inter":
            ref_shape = (self.t // tp, 32, 32)
        else:
            ref_shape = shape
        return get_coords(shape=shape, ref_feat_shape=ref_shape)

    def _audio_coords(self, n_audio: int) -> torch.Tensor:
        ref_t = (n_audio - 1) // 8 + 1
        ref_t = ref_t // self.t_patch_size
        return get_coords(shape=(n_audio, 1, 1), ref_feat_shape=(ref_t, 1, 1))

    def _text_coords(self, n_text: int) -> torch.Tensor:
        off = (-n_text, 0, 0)
        return get_coords(shape=(n_text, 1, 1), ref_feat_shape=(1, 1, 1), offset_thw=off)

    def _ref_audio_coords(self, n_ref_audio: int, n_audio: int) -> torch.Tensor:
        ref_t = math.ceil(((n_ref_audio - 1) // 8 + 1) / self.t_patch_size)
        if n_ref_audio > 1:
            ref_t = max(ref_t, 2)
        off = (2 * n_audio, 0, 0)
        return get_coords(shape=(n_ref_audio, 1, 1), ref_feat_shape=(ref_t, 1, 1),
                          offset_thw=off)

    def _ref_video_coords(self, n_ref_video: int) -> torch.Tensor:
        s = int(math.ceil(math.sqrt(n_ref_video))) if n_ref_video > 0 else 10
        off = (1000, 0, 0)
        return get_coords(shape=(1, s, s), ref_feat_shape=(1, s, s), offset_thw=off)[:n_ref_video]

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def pack(
        self,
        x_t: torch.Tensor,            # [B,48,t,h,w] LQ 潜变量
        ref_video_feat: torch.Tensor,  # [B,48,t,h,w] 参考视频特征
        audio_x_t: torch.Tensor,       # [B,Na,64]
        ref_audio_feat: torch.Tensor,   # [B,Nra,64]
        txt_feat: torch.Tensor,        # [B,Nt,5120]
        audio_len: int,
        ref_audio_len: int,
        txt_len: int,
        ref_video_len: int,
    ) -> RefinerPacked:
        assert x_t.shape[0] == 1, "现阶段 dense 路径只支持 batch=1"
        device = x_t.device
        dtype = x_t.dtype

        video_tok = img2tokens(x_t)[0]                 # [Nv,48]
        ref_video_tok = img2tokens(ref_video_feat)[0]  # [Nrv,48]
        audio_tok = audio_x_t[0].contiguous()
        ref_audio_tok = ref_audio_feat[0].contiguous()
        text_tok = txt_feat[0].contiguous()

        n_video = video_tok.shape[0]
        n_audio = audio_tok.shape[0]
        n_text = text_tok.shape[0]
        n_ref_audio = ref_audio_tok.shape[0]
        n_ref_video = ref_video_tok.shape[0]

        groups = [video_tok, audio_tok, text_tok, ref_audio_tok, ref_video_tok]
        max_ch = max(g.shape[-1] for g in groups)
        padded = [g if g.shape[-1] == max_ch else
                  torch.nn.functional.pad(g, (0, max_ch - g.shape[-1])) for g in groups]
        token_sequence = torch.cat(padded, dim=0)

        coords = torch.cat([
            self._video_coords(n_video),
            self._audio_coords(n_audio),
            self._text_coords(n_text),
            self._ref_audio_coords(n_ref_audio, n_audio),
            self._ref_video_coords(n_ref_video),
        ], dim=0)

        v_map = torch.full((n_video,), VIDEO, dtype=torch.int64, device=device)
        a_map = torch.full((n_audio,), AUDIO, dtype=torch.int64, device=device)
        t_map = torch.full((n_text,), TEXT, dtype=torch.int64, device=device)
        ra_map = torch.full((n_ref_audio,), AUDIO, dtype=torch.int64, device=device)
        rv_map = torch.full((n_ref_video,), VIDEO, dtype=torch.int64, device=device)
        modality = torch.cat([v_map, a_map, t_map, ra_map, rv_map], dim=0)

        masks = {
            "video": modality == VIDEO,
            "audio": modality == AUDIO,
            "text": modality == TEXT,
        }
        lengths = {
            "video": n_video, "audio": n_audio, "text": n_text,
            "ref_audio": n_ref_audio, "ref_video": n_ref_video,
        }
        coords = coords.to(dtype)
        return RefinerPacked(token_sequence, coords, modality, lengths, masks)

    def depack(self, packed: RefinerPacked, out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """模型输出 [N, maxch] -> (video [Nv,48], audio [Na,64])，按固定段序取首段。"""
        nv, na = packed.lengths["video"], packed.lengths["audio"]
        return out[:nv, :48], out[nv:nv + na, :64]
