"""BSAI LocalFix: MAGI-2 原生 refiner 后端桥接（S5）。

本模块属 ``_BSAI_LocalFix`` 自愈层，**不改 T8 上游源码**。分两层：

1. 纯本地权重工厂 :func:`build_refiner_model` —— 构造 ``RefinerModel``、反量化载入
   checkpoint、绑定蒸馏 LoRA 上设备/dtype，不依赖 T8 后端模块。
2. :class:`T8RefinerBackend` 门面 —— 由 T8 hook 注入 ``vae2_2 / turbo_vaed / text``
   后端模块，封装视频编码 / 文本编码 / 潜变量解码；mp4 帧读写用 decord / imageio。

编码器 / 解码器 / 文本编码的具体 API 口径见备忘 §3A：
  - ``vae2_2.load_video_encoder(path, device)``；``forward([B,3,T,H,W] [-1,1])``
    → ``[B,48,1+k,H/16,W/16]``。
  - ``text.encode_text(path, prompt, device)`` → CPU bf16 ``[tokens,5120]``；
    uncond 空特征 = ``zeros[1,0,5120]``。
  - ``turbo_vaed.load_decoder(dir, device, dtype)``；``windows(latent)`` 逐段出像素。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from bsai_t8_refiner import RefinerArchConfig
from bsai_t8_refiner_model import RefinerModel
import bsai_t8_refiner_io as io
from bsai_t8_refiner_paths import RefinerPaths


# --------------------------------------------------------------------------
# 纯本地权重工厂
# --------------------------------------------------------------------------

def build_refiner_model(
    paths: RefinerPaths,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    lora_scale: float = 1.0,
) -> Tuple[RefinerModel, Dict[str, Any]]:
    """构造 refiner DiT 并载入 checkpoint + LoRA。

    返回 ``(model, report)``；``report`` 含 ``kind / checkpoint / lora`` 装载统计。
    缺 checkpoint 直接抛错（由接线层决定是否回退旧链）。
    """
    if paths.checkpoint is None:
        raise FileNotFoundError("refiner checkpoint 未解析到，无法装载原生模型")

    cfg = RefinerArchConfig()
    model = RefinerModel(cfg)

    rep_ckpt = io.load_into_model(
        model, str(paths.checkpoint), cfg, device=str(device)
    )
    rep_lora: Dict[str, Any] = {"loaded": 0, "missing": [], "shape_mismatch": []}
    if paths.lora is not None:
        rep_lora = io.load_lora_into_model(
            model, str(paths.lora), cfg, device=str(device), lora_scale=lora_scale
        )

    model.eval()
    model.to(device=device, dtype=dtype)
    report = {"kind": paths.checkpoint_kind, "checkpoint": rep_ckpt, "lora": rep_lora}
    return model, report


# --------------------------------------------------------------------------
# T8 模块注册表（hook 注入；节点经 default_backend() 取门面）
# --------------------------------------------------------------------------

_REGISTRY: Dict[str, Any] = {"vae2_2": None, "turbo_vaed": None, "text": None}


def register_t8_modules(**modules: Any) -> None:
    """由 T8 hook 注入后端模块（vae2_2 / turbo_vaed / text），幂等覆盖。"""
    for key in ("vae2_2", "turbo_vaed", "text"):
        if key in modules and modules[key] is not None:
            _REGISTRY[key] = modules[key]


def default_backend() -> T8RefinerBackend:
    """按注册表构造门面；未注入的模块留空。"""
    return T8RefinerBackend(**_REGISTRY)


# --------------------------------------------------------------------------
# T8 后端门面（模块由 hook 注入；未注入时调用方应回退旧链，不抛崩链）
# --------------------------------------------------------------------------

class T8RefinerBackend:
    """持有 T8 backend 模块引用，封装编码/解码/文本调用。"""

    def __init__(self, vae2_2: Any = None, turbo_vaed: Any = None, text: Any = None):
        self.vae2_2 = vae2_2
        self.turbo_vaed = turbo_vaed
        self.text = text

    @property
    def available(self) -> bool:
        return self.vae2_2 is not None and self.turbo_vaed is not None

    # ---- 视频编码 ----
    def load_video_encoder(self, vae_path: str, device: torch.device) -> Any:
        if self.vae2_2 is None:
            raise RuntimeError("T8 vae2_2 模块未注入，无法装载视频编码器")
        return self.vae2_2.load_video_encoder(str(vae_path), device)

    def encode_video(self, encoder: Any, frames: torch.Tensor) -> torch.Tensor:
        """frames `[B,3,T,H,W]` fp32 `[-1,1]` → 归一化潜变量 `[B,48,...]`。"""
        return encoder(frames)

    # ---- 文本 ----
    def encode_text(self, text_path: str, prompt: str, device: torch.device) -> torch.Tensor:
        if self.text is None:
            raise RuntimeError("T8 text 模块未注入，无法编码文本特征")
        feat = self.text.encode_text(str(text_path), prompt, device)
        return feat

    @staticmethod
    def null_text_feature(dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """空文本无条件特征（官方 use_negative_prompt=False 口径）：`[1,0,5120]`。"""
        return torch.zeros(1, 0, 5120, dtype=dtype)

    # ---- 高分解码 ----
    def load_turbo_decoder(self, turbo_dir: str, device: torch.device,
                           dtype: torch.dtype) -> Any:
        if self.turbo_vaed is None:
            raise RuntimeError("T8 turbo_vaed 模块未注入，无法装载高分解码器")
        return self.turbo_vaed.load_decoder(str(turbo_dir), device, dtype)

    def decode_latent(self, decoder: Any, latent: torch.Tensor) -> torch.Tensor:
        """逐段解码潜变量，拼回像素 `[T,H,W,3]` 0..1（CPU）。"""
        chunks = []
        for chunk in decoder.windows(latent):
            chunks.append(chunk.cpu())
        pixel = torch.cat(chunks, dim=1)  # [b, T, H, W, 3]
        return pixel[0]


# --------------------------------------------------------------------------
# mp4 帧读写（decord 读，imageio/cv2 写；归一化口径与 T8 media 对齐）
# --------------------------------------------------------------------------

def read_mp4_frames(mp4: str) -> Tuple[torch.Tensor, float]:
    """读取 mp4 → `[T,H,W,3]` float32 0..1（CPU），附 fps。"""
    import decord
    vr = decord.VideoReader(mp4)
    fps = float(vr.get_avg_fps())
    frames = vr[:].asnumpy()  # [T,H,W,3] uint8
    t = torch.from_numpy(frames).to(torch.float32) / 255.0
    return t, fps


def frames_to_video_tensor(frames: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """`[T,H,W,3]` 0..1 → `[1,3,T,h,w]` fp32 `[-1,1]`，H/W 缩到目标 16 整除尺寸。"""
    import torch.nn.functional as F
    T, H, W, _ = frames.shape
    h, w = target_hw
    x = frames.permute(0, 3, 1, 2)  # [T,3,H,W]
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    x = x.to(torch.float32).mul_(2.0).sub_(1.0)
    return x.permute(1, 0, 2, 3).unsqueeze(0)  # [1,3,T,h,w]


def write_mp4(frames01: torch.Tensor, fps: float, dst: str) -> str:
    """`[T,H,W,3]` 0..1 → 写 mp4（H.264）。返回 dst 路径。"""
    import numpy as np
    arr = (frames01.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    try:
        import imageio.v2 as imageio
        imageio.mimwrite(dst, arr, fps=fps, codec="libx264", quality=8)
    except Exception:
        import cv2
        h, w = arr.shape[1:3]
        writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for i in range(arr.shape[0]):
            writer.write(cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR))
        writer.release()
    return dst
