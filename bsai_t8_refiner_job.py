"""BSAI LocalFix: 原生 MAGI-2 refiner 任务编排（S5 入口）。

本模块属 ``_BSAI_LocalFix`` 自愈层。把权重工厂、视频/文本编码、去噪 runner、
高分解码、mp4 合成串成一条原生链路；与 WanGP 子进程桥接无关。

分段生命周期（24GB 显存友好）：
  读 mp4 帧 → 装视频编码器 → 编码出 LQ 潜变量 → **释放编码器** →
  编码文本特征(cond) / 空特征(uncond) → 装 refiner DiT+LoRA → denoise →
  **释放 refiner** → 装 turbo 解码器 → 解码出像素 → 写 mp4 → 释放解码器。

任一段抛异常由接线层捕获并回退旧链；本模块不吞错。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from bsai_t8_refiner_paths import RefinerPaths
from bsai_t8_refiner_backend import (
    T8RefinerBackend,
    build_refiner_model,
    read_mp4_frames,
    frames_to_video_tensor,
    write_mp4,
)
from bsai_t8_refiner_runner import RefinerRunner


def _parse_resolution(resolution: str) -> Tuple[int, int]:
    """'1920x1088' → (W, H)。"""
    m = re.match(r"\s*(\d+)\s*x\s*(\d+)\s*", str(resolution))
    if not m:
        return 1920, 1088
    return int(m.group(1)), int(m.group(2))


def _div16(n: int) -> int:
    return max(16, (n // 16) * 16)


def _free(*objs: Any) -> None:
    for o in objs:
        try:
            del o
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_native_refiner(
    *,
    paths: RefinerPaths,
    backend: T8RefinerBackend,
    mp4: str,
    prompt: str,
    out_dir: str,
    steps: int = 5,
    seed: int = 42,
    resolution: str = "1920x1088",
    guidance_video: float = 2.0,
    guidance_audio: float = 5.0,
    flow_shift: float = 5.0,
    lora_scale: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
    interrupt: Callable[[], None] = lambda: None,
    log_cb: Callable[[str], None] = lambda _: None,
) -> str:
    """跑完整原生 refiner 链路，返回成品 mp4 绝对路径。失败抛异常。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not backend.available:
        raise RuntimeError("T8 编码/解码后端未注入，原生 refiner 不可用")
    if not os.path.isfile(mp4):
        raise FileNotFoundError(f"预览片不存在: {mp4}")

    W, H = _parse_resolution(resolution)
    latent_h, latent_w = H // 16, W // 16
    log_cb(f"[native-refiner] 目标 {W}x{H}，潜变量网格 {latent_w}x{latent_h}，{steps} 步")

    # 1. 读帧
    frames, fps = read_mp4_frames(mp4)
    T, H0, W0, _ = frames.shape
    enc_hw = (_div16(H0), _div16(W0))
    log_cb(f"[native-refiner] 输入 {T} 帧 @{fps:.2f}fps，编码器输入 {enc_hw[1]}x{enc_hw[0]}")

    # 2. 视频编码（LQ 潜变量），随后释放编码器
    interrupt()
    encoder = backend.load_video_encoder(str(paths.video_vae), device)
    frames_tensor = frames_to_video_tensor(frames, enc_hw).to(device)
    latent_video = backend.encode_video(encoder, frames_tensor)
    _free(encoder, frames_tensor, frames)
    log_cb(f"[native-refiner] LQ 潜变量 {tuple(latent_video.shape)}")

    # 3. 文本特征 cond / uncond
    interrupt()
    txt_feat = backend.encode_text(str(paths.text_encoder), prompt, device)
    null_txt = T8RefinerBackend.null_text_feature(dtype)
    if txt_feat.ndim == 2:
        txt_feat = txt_feat.unsqueeze(0)
    log_cb(f"[native-refiner] 文本特征 {tuple(txt_feat.shape)}")

    # 4. 装载 refiner DiT + LoRA，去噪
    interrupt()
    model, rep = build_refiner_model(paths, device, dtype, lora_scale=lora_scale)
    log_cb(f"[native-refiner] 权重 {paths.checkpoint_kind}，"
           f"ckpt 载入 {rep['checkpoint'].get('loaded')}，"
           f"LoRA {rep['lora'].get('loaded')}")

    runner = RefinerRunner(
        model, model.cfg, device,
        guidance_video=guidance_video, guidance_audio=guidance_audio,
        shift=flow_shift, noise_value=220,
    )
    refined = runner.denoise(
        latent_video, txt_feat, null_txt,
        target_latent_hw=(latent_h, latent_w),
        steps=steps, seed=seed,
    )
    _free(model, runner, latent_video, txt_feat, null_txt)
    log_cb(f"[native-refiner] 精修潜变量 {tuple(refined.shape)}")

    # 5. 高分解码
    interrupt()
    decoder = backend.load_turbo_decoder(str(paths.turbo_vae_dir), device, dtype)
    pixels = backend.decode_latent(decoder, refined)  # [T,H,W,3] 0..1
    _free(decoder, refined)
    log_cb(f"[native-refiner] 解码像素 {tuple(pixels.shape)}")

    # 6. 写 mp4
    os.makedirs(out_dir, exist_ok=True)
    stem = Path(mp4).stem
    dst = str(Path(out_dir) / f"{stem}_native_refined_{W}x{H}.mp4")
    write_mp4(pixels, fps, dst)
    log_cb(f"[native-refiner] 成品 -> {dst}")
    return dst
