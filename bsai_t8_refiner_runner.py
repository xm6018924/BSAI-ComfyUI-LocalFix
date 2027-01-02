"""BSAI LocalFix: MAGI-2 原生 refiner 去噪 runner（S4，核心循环，离线可测）。

本模块属 ``_BSAI_LocalFix`` 自愈层，**不改 T8 上游源码**。按官方
``inference_engine.evaluate_magi2_refiner_with_latent``（备忘 §3B）接线：

  潜变量 trilinear 上采样 → 视频噪声初始化（σ[220]）→ 每步 cond/uncond 双前向 →
  分离视频/音频 CFG → FlowMatch Euler 步进 → 返回精修后视频潜变量。

编码器（mp4→潜变量）、文本编码、turbo_vae 解码、mp4 合成由 S5 接线层注入，本模块
只持有已装载的 refiner DiT 与去噪循环，便于离线用桩模型验证 CFG 与步进口径。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from bsai_t8_refiner import RefinerArchConfig
from bsai_t8_refiner_proxy import RefinerProxy, VIDEO, AUDIO, TEXT
from bsai_t8_refiner_sched import (
    RefinerFlowEuler,
    zerosnr_sigmas,
    init_refiner_latent,
)


class RefinerRunner:
    """持有 refiner DiT，跑 5 步双前向 CFG 去噪。

    参数:
        model: 已装载权重 + LoRA 的 ``RefinerModel``。
        cfg: 架构配置（与模型一致）。
        device: 推理设备。
        guidance_video / guidance_audio: 双 CFG 系数（官方 2.0 / 5.0）。
        shift: 调度器 shift（官方 5.0）。
        noise_value: ZeroSNR σ 索引（官方 220）；0 = 不加噪。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: RefinerArchConfig,
        device: torch.device,
        guidance_video: float = 2.0,
        guidance_audio: float = 5.0,
        shift: float = 5.0,
        noise_value: int = 220,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.g_video = guidance_video
        self.g_audio = guidance_audio
        self.shift = shift
        self.noise_value = noise_value
        self._sigmas = zerosnr_sigmas(1000, device=str(device))

    # ------------------------------------------------------------------
    # 单分支前向：打包条件 → 模型前向 → 反拆速度
    # ------------------------------------------------------------------
    def _forward_branch(
        self,
        latent_video: torch.Tensor,
        txt_feat: torch.Tensor,
        audio_latent: torch.Tensor,
        ref_audio_feat: torch.Tensor,
        proxy: RefinerProxy,
        grid_thw: Tuple[int, int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        packed = proxy.pack(
            x_t=latent_video,
            ref_video_feat=torch.empty_like(latent_video),
            audio_x_t=audio_latent,
            ref_audio_feat=ref_audio_feat,
            txt_feat=txt_feat,
            audio_len=audio_latent.shape[1],
            ref_audio_len=ref_audio_feat.shape[1],
            txt_len=txt_feat.shape[1],
            ref_video_len=0,
        )
        out = self.model(packed.token_sequence, packed.coords, packed.modality_mapping)
        v_video, v_audio = proxy.depack(packed, out)
        # 视频速度还原到网格 [1,48,T,h,w]；音频保持 token 布局 [Na,64]。
        T, h, w = grid_thw
        v_video = v_video.reshape(1, self.cfg.video_in, T, h, w)
        v_audio = v_audio.unsqueeze(0)
        return v_video, v_audio

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def denoise(
        self,
        latent_video: torch.Tensor,
        txt_feat: torch.Tensor,
        null_txt_feat: torch.Tensor,
        target_latent_hw: Tuple[int, int],
        steps: int = 5,
        seed: int = 42,
        audio_latent: Optional[torch.Tensor] = None,
        ref_audio_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """对低清视频潜变量做原生 refiner 精修，返回同布局精修潜变量。

        ``latent_video``: `[1,48,T,h,w]`；``target_latent_hw`` = 目标潜变量 (H,W)。
        音频出厂置零（``audio_latent`` 传空即 `[1,0,64]`）。
        """
        latent_video = latent_video.to(self.device)
        th, tw = target_latent_hw
        _, _, t, _, _ = latent_video.shape

        # 1. 潜变量空间 trilinear 上采样到目标网格（官方 size=(T*2-1, H, W)）
        latent_video = F.interpolate(
            latent_video,
            size=(t * 2 - 1, th, tw),
            mode="trilinear",
            align_corners=True,
        )

        # 2. 视频噪声初始化（σ[220] 低噪起修）
        gen = torch.Generator(device=self.device).manual_seed(seed)
        latent_video = init_refiner_latent(latent_video, self.noise_value, self._sigmas, gen)

        if audio_latent is None:
            audio_latent = torch.zeros(1, 0, self.cfg.audio_in, device=self.device)
        if ref_audio_feat is None:
            ref_audio_feat = torch.zeros(1, 0, self.cfg.audio_in, device=self.device)
        audio_latent = audio_latent.to(self.device)
        ref_audio_feat = ref_audio_feat.to(self.device)

        proxy = RefinerProxy(t=latent_video.shape[2], h=th, w=tw)
        scheduler = RefinerFlowEuler(shift=self.shift)
        scheduler.set_timesteps(steps, device=str(self.device))

        txt_feat = txt_feat.to(self.device)
        null_txt_feat = null_txt_feat.to(self.device)

        for step_idx, tstep in enumerate(scheduler.timestep_list):
            grid_thw = (latent_video.shape[2], th, tw)
            # cond / uncond 双前向
            cv, ca = self._forward_branch(latent_video, txt_feat, audio_latent,
                                          ref_audio_feat, proxy, grid_thw)
            uv, ua = self._forward_branch(latent_video, null_txt_feat, audio_latent,
                                          ref_audio_feat, proxy, grid_thw)

            # 分离 CFG
            cfg_v = uv + self.g_video * (cv - uv)
            if ca.numel() > 0 and ua.numel() > 0:
                cfg_a = ua + self.g_audio * (ca - ua)
            else:
                cfg_a = None

            (latent_video,) = scheduler.step(cfg_v, tstep, latent_video)
            if cfg_a is not None and audio_latent.numel() > 0:
                (audio_latent,) = scheduler.step(cfg_a, tstep, audio_latent)

        return latent_video
