"""BSAI LocalFix: MAGI-2 原生 refiner 调度器与噪声表（S4，离线可测）。

本模块属 ``_BSAI_LocalFix`` 自愈层，**不改 T8 上游源码**。

口径对齐官方 ``inference/pipeline/sampler.py``（``FlowUniPCMultistepScheduler``）与
``inference_engine.py``（``ZeroSNRDDPMDiscretization``）：
  - 流匹配预测（``flow_prediction``）：``x0 = sample - sigma_t * v``；
  - σ 时间表：``linspace(1,0,steps+1)[:-1]`` → shift 映射 ``s*σ/(1+(shift-1)σ)`` → 补 0；
  - 现阶段先实现 **FlowMatch Euler** 单步法（5 步 + 蒸馏 LoRA 足够出片）；
    若画质需要，再升级为官方 UniPC solver_order=2 预测/校正，接口保持 ``step(v,t,sample)`` 不变。

噪声初始化用的 ZeroSNR σ 表单独在 :func:`zerosnr_sigmas`，索引 ``noise_value=220``。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch


# --------------------------------------------------------------------------
# ZeroSNR 噪声初始化 σ 表（官方 ZeroSNRDDPMDiscretization，n=1000, flip=True）
# --------------------------------------------------------------------------

def zerosnr_sigmas(
    num_timesteps: int = 1000,
    linear_start: float = 0.00085,
    linear_end: float = 0.0120,
    shift_scale: float = 1.0,
    device: str = "cpu",
) -> torch.Tensor:
    """返回 zero-SNR 重标定后的 ``sqrt(ᾱ)`` 序列（长度 num_timesteps，已 flip）。"""
    betas = (
        torch.linspace(linear_start ** 0.5, linear_end ** 0.5, num_timesteps,
                       dtype=torch.float64) ** 2
    )
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0).numpy()
    # shift_scale=1.0 时除式退化为 1
    alphas_cumprod = alphas_cumprod / (
        shift_scale + (1 - shift_scale) * alphas_cumprod
    )
    acp = torch.tensor(alphas_cumprod, dtype=torch.float32)
    sqrt_acp = acp.sqrt()
    first = sqrt_acp[0].clone()
    last = sqrt_acp[-1].clone()
    sqrt_acp = (sqrt_acp - last) * (first / (first - last))
    return torch.flip(sqrt_acp, (0,)).to(device)


def init_refiner_latent(
    latent: torch.Tensor,
    noise_value: int,
    sigmas: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """视频潜变量条件加噪：``x = x*sigma + noise*sqrt(1-sigma²)``。

    ``noise_value=0`` 时不加噪（直接用条件潜变量）。
    """
    if noise_value == 0:
        return latent
    sigma = float(sigmas[noise_value].to(latent.dtype))
    noise = torch.randn(latent.shape, dtype=latent.dtype, device=latent.device,
                        generator=generator)
    return latent * sigma + noise * math.sqrt(max(0.0, 1.0 - sigma ** 2))


# --------------------------------------------------------------------------
# FlowMatch Euler 调度器（接口对齐官方 step(velocity, t, sample)）
# --------------------------------------------------------------------------

class RefinerFlowEuler:
    """流匹配 Euler 步进；σ/shift 时间表对齐官方 UniPC scheduler。"""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigmas: torch.Tensor = torch.empty(0)
        self.timesteps: torch.Tensor = torch.empty(0, dtype=torch.int64)
        self.step_index: int = 0

    def set_timesteps(self, num_inference_steps: int, device: str = "cpu",
                      shift: Optional[float] = None):
        shift = self.shift if shift is None else shift
        sigmas = np.linspace(1.0, 0.0, num_inference_steps + 1)[:-1].copy()
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        sigmas = np.concatenate([sigmas, [0.0]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas).to(device)
        self.timesteps = torch.from_numpy(
            (torch.from_numpy(sigmas[:-1]) * self.num_train_timesteps).numpy()
        ).to(device=device, dtype=torch.int64)
        self.step_index = 0

    @property
    def timestep_list(self) -> torch.Tensor:
        return self.timesteps

    def step(self, velocity: torch.Tensor, timestep: torch.Tensor,
             sample: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """FlowMatch Euler：由速度 v 与当前样本推进到下一 σ。

        x0 = sample - σ_i * v；sample_next = (1-σ_next)*x0 + σ_next*v。
        """
        i = self.step_index
        sigma = float(self.sigmas[i])
        sigma_next = float(self.sigmas[i + 1])
        x0 = sample - sigma * velocity
        sample_next = (1.0 - sigma_next) * x0 + sigma_next * velocity
        self.step_index += 1
        return (sample_next,)
