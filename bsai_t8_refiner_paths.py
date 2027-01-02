"""BSAI LocalFix: MAGI-2 refiner 权重 / 资产路径解析（S5 接线用，只读解析不重载）。

目录边界：kano 整合包唯一维护目录是 ``C:\\BSAI\\BSAI-ComfyUI-kano``；本地
``ComfyUI/models/magi2`` 优先，G 盘副本仅作兜底。权重不进 C 盘系统目录。

候选子目录与文件（与本机实测一致）：
  - ``Magi2 pro Refiner\\magi2_refiner_int8_convrot.safetensors``（pro convrot，6.53G）
  - ``Magi2 pro Refiner\\magi2_refiner_distill_1step_lora.safetensors``（蒸馏 LoRA，1.09G）
  - ``Magi2 Refiner\\magi2_refiner_bf16.safetensors``（bf16 明文，12.56G）
  - ``Magi2 Refiner\\magi2_refiner_int8_convrot.safetensors``（std comfy_quant，7.91G）
  - ``turbo_vae\\model.safetensors`` + ``config.json``（高分解码器）
  - ``Wan2.2_VAE.pth``（视频编码器）；``ear_vae.pyt``（音频，refiner 出厂置零暂不用）
  - ``text_encoder\\``（Qwen3.5-27B）
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# kano 整合包根（本文件位于 ComfyUI/custom_nodes/_BSAI_LocalFix/，向上三级）
_HERE = Path(__file__).resolve()
_KANO_ROOT = _HERE.parents[3]
_COMFYUI_ROOT = _KANO_ROOT / "ComfyUI"

# 权重搜索根：本地优先，G 盘兜底
_CANDIDATE_ROOTS: List[Path] = [
    _COMFYUI_ROOT / "models" / "magi2",
    Path(r"G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\models\magi2"),
]

# 各档位对应的相对路径（相对 magi2 根）
_CHECKPOINTS: Dict[str, Path] = {
    "bf16": Path(r"Magi2 Refiner") / "magi2_refiner_bf16.safetensors",
    "pro_int8": Path(r"Magi2 pro Refiner") / "magi2_refiner_int8_convrot.safetensors",
    "std_int8": Path(r"Magi2 Refiner") / "magi2_refiner_int8_convrot.safetensors",
}
_LORA_REL = Path(r"Magi2 pro Refiner") / "magi2_refiner_distill_1step_lora.safetensors"
_TURBO_VAE_DIR = Path("turbo_vae")
_VIDEO_VAE = Path("Wan2.2_VAE.pth")
_EAR_VAE = Path("ear_vae.pyt")
_TEXT_ENC = Path("text_encoder")


@dataclass
class RefinerPaths:
    """解析后的资产路径；命中与否用 ``exists`` 判定，缺项不抛异常。"""

    checkpoint: Optional[Path] = None
    checkpoint_kind: str = ""          # bf16 / pro_int8 / std_int8
    lora: Optional[Path] = None
    turbo_vae_dir: Optional[Path] = None
    video_vae: Optional[Path] = None
    ear_vae: Optional[Path] = None
    text_encoder: Optional[Path] = None
    missing: List[str] = field(default_factory=list)

    def report(self) -> Dict[str, object]:
        return {
            "checkpoint": str(self.checkpoint) if self.checkpoint else None,
            "checkpoint_kind": self.checkpoint_kind,
            "lora": str(self.lora) if self.lora else None,
            "turbo_vae_dir": str(self.turbo_vae_dir) if self.turbo_vae_dir else None,
            "video_vae": str(self.video_vae) if self.video_vae else None,
            "text_encoder": str(self.text_encoder) if self.text_encoder else None,
            "missing": self.missing,
        }


def _resolve(rel: Path) -> Optional[Path]:
    for root in _CANDIDATE_ROOTS:
        p = root / rel
        if p.exists():
            return p
    return None


def _resolve_dir(rel: Path) -> Optional[Path]:
    for root in _CANDIDATE_ROOTS:
        p = root / rel
        if p.is_dir():
            return p
    return None


def select_checkpoint(choice: str) -> tuple[Optional[Path], str]:
    """按档位选择主 checkpoint。

    ``choice``: ``bf16`` / ``int8`` / ``auto``。
    ``int8`` 默认 pro convrot（更轻、BSAI 量化口径）；``auto`` 取首个存在的 checkpoint。
    返回 (path, kind)。
    """
    choice = (choice or "auto").lower()
    if choice == "bf16":
        rels = [("bf16", _CHECKPOINTS["bf16"])]
    elif choice == "int8":
        rels = [("pro_int8", _CHECKPOINTS["pro_int8"]),
                ("std_int8", _CHECKPOINTS["std_int8"])]
    else:  # auto：轻量优先 pro_int8 → std_int8 → bf16
        rels = [("pro_int8", _CHECKPOINTS["pro_int8"]),
                ("std_int8", _CHECKPOINTS["std_int8"]),
                ("bf16", _CHECKPOINTS["bf16"])]

    for kind, rel in rels:
        p = _resolve(rel)
        if p is not None:
            return p, kind
    return None, ""


def resolve_paths(weight_choice: str = "auto") -> RefinerPaths:
    """解析全部 refiner 资产路径，缺项记入 ``missing``，不抛异常。"""
    out = RefinerPaths()
    cp, kind = select_checkpoint(weight_choice)
    out.checkpoint, out.checkpoint_kind = cp, kind
    if cp is None:
        out.missing.append("checkpoint")

    out.lora = _resolve(_LORA_REL)
    if out.lora is None:
        out.missing.append("lora")

    out.turbo_vae_dir = _resolve_dir(_TURBO_VAE_DIR)
    if out.turbo_vae_dir is None:
        out.missing.append("turbo_vae")

    out.video_vae = _resolve(_VIDEO_VAE)
    if out.video_vae is None:
        out.missing.append("video_vae")

    out.ear_vae = _resolve(_EAR_VAE)
    out.text_encoder = _resolve_dir(_TEXT_ENC)
    if out.text_encoder is None:
        out.missing.append("text_encoder")
    return out
