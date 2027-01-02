"""BSAI LocalFix: MAGI-2 原生 refiner DiT —— 架构配置 / 权重规格校验 / 蒸馏 LoRA 映射（S2 离线阶段）。

本模块属于 ``_BSAI_LocalFix`` 自愈层，**不修改 T8 上游插件的任何文件**。上游被 Manager
更新 / ``git reset --hard`` 冲掉注入的 hook 后，LocalFix 引导层会在下次启动时重新写入
hook，再由 hook 调用本模块 ``apply()`` 重新生效。

阶段口径（对应 docs/备忘-无WanGP原生refiner移植方案.md）：
  - S2（本文件）：固化官方 refiner 架构配置；按单文件 safetensors header 枚举权重键，
    校验形状 / 量化格式 / scale 配对；把蒸馏 LoRA 的 ``.student_low`` 键映射到
    ``lora_A`` / ``lora_B`` 槽位。**不 import T8 后端、不开 ComfyUI、不整包加载权重**。
  - S3 起：refiner DiT 模型类、convrot/comfy_quant 反量化前向、数据代理与采样器再挂到这里。

架构来源（官方仓库 SandAI-org/MAGI-2-preview，``Magi2RefinerModelConfig``）：
  - 30 层 / hidden 4096 / head_dim 128 / q 头 32 / kv 头 8；video 48、audio 64、text 5120；
  - mm 多模态层 ``[0,1,28,29]``（这 4 层 3 模态各存一份权重，其余 26 层单模态）；
  - 全 dense SwiGLU7，**无 MoE**；intermediate = 4096*4*2/3 //4*4 = 10920；
  - 纯残差结构，**无 mHC 残差流**（与生成器 T8 的 HyperConnection 不同，勿混用）。

本机三套权重的量化格式（header 实测，校验时按键特征自动判别）：
  - ``convrot``：线性权重 I8 + 同名 ``*.weight.convrot_scale`` F16（块宽 64；down 块 172）；
    down_proj 输入维按 128 对齐垫到 11008。
  - ``comfy_quant``：I8 + ``*.weight_scale`` F32(rows,1) + ``*.comfy_quant`` U8(72,)；
    down_proj 保留 BF16，down 输入维 = 10920。
  - ``bf16``：全 BF16 明文权重，无 scale；down 输入维 = 10920。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

MARKER = "_bsai_t8_refiner_patched"

# 线性投影算子（attention 两个 + mlp 两个），供 LoRA / scale 遍历复用
_ATTN_OPS = ("linear_qkv", "linear_g", "linear_proj")
_MLP_OPS = ("up_gate_proj", "down_proj")


# --------------------------------------------------------------------------
# 架构配置（固化官方口径，可被显式覆盖，但默认值就是本机三套权重的真实形状）
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RefinerArchConfig:
    num_layers: int = 30
    hidden_size: int = 4096
    head_dim: int = 128
    num_heads_q: int = 32
    num_heads_kv: int = 8
    video_in: int = 48
    audio_in: int = 64
    text_in: int = 5120
    intermediate: int = 10920          # swiglu7: 4096*4*2/3 //4*4
    down_in_padded: int = 11008         # convrot 块对齐后的 down 输入维（10920 -> 11008）
    mm_layers: Tuple[int, ...] = (0, 1, 28, 29)
    lora_rank: int = 128

    @property
    def qkv_out(self) -> int:
        """单模态 qkv 融合输出维 = q 维 + 2×kv 维。"""
        return (self.num_heads_q + 2 * self.num_heads_kv) * self.head_dim

    def modality(self, layer_idx: int) -> int:
        return 3 if layer_idx in self.mm_layers else 1


# --------------------------------------------------------------------------
# 量化格式判别
# --------------------------------------------------------------------------


def classify_format(keys: Dict[str, object]) -> str:
    """按权重键后缀判别单文件权重的量化格式：convrot / comfy_quant / bf16。"""
    if any(k.endswith(".convrot_scale") for k in keys):
        return "convrot"
    if any(k.endswith(".comfy_quant") for k in keys):
        return "comfy_quant"
    return "bf16"


# --------------------------------------------------------------------------
# 期望权重规格（键 -> 形状）
# --------------------------------------------------------------------------


def _adapter_spec(cfg: RefinerArchConfig) -> Dict[str, Tuple[int, ...]]:
    H = cfg.hidden_size
    return {
        "pre_adapter.video_embedder.weight": (H, cfg.video_in),
        "pre_adapter.video_embedder.bias": (H,),
        "pre_adapter.audio_embedder.weight": (H, cfg.audio_in),
        "pre_adapter.audio_embedder.bias": (H,),
        "pre_adapter.text_embedder.weight": (H, cfg.text_in),
        "pre_adapter.text_embedder.bias": (H,),
        "pre_adapter.rope.bands": (16,),
        "post_adapter.final_linear_video.weight": (cfg.video_in, H),
        "post_adapter.final_linear_audio.weight": (cfg.audio_in, H),
        "post_adapter.final_norm_video.weight": (H,),
        "post_adapter.final_norm_audio.weight": (H,),
    }


def _layer_spec(cfg: RefinerArchConfig, fmt: str, i: int) -> Dict[str, Tuple[int, ...]]:
    m = cfg.modality(i)
    H = cfg.hidden_size
    hd = cfg.head_dim
    qkv_rows = m * cfg.qkv_out
    g_rows = m * cfg.num_heads_q
    proj_rows = m * cfg.num_heads_q * hd
    ug_rows = m * 2 * cfg.intermediate
    down_in = cfg.down_in_padded if fmt == "convrot" else cfg.intermediate
    down_rows = m * H

    spec: Dict[str, Tuple[int, ...]] = {
        f"block.layers.{i}.attention.pre_norm.weight": (m * H,),
        f"block.layers.{i}.attention.linear_qkv.weight": (qkv_rows, H),
        f"block.layers.{i}.attention.linear_g.weight": (g_rows, H),
        f"block.layers.{i}.attention.linear_proj.weight": (proj_rows, H),
        f"block.layers.{i}.attention.q_norm.weight": (m * hd,),
        f"block.layers.{i}.attention.k_norm.weight": (m * hd,),
        f"block.layers.{i}.mlp.pre_norm.weight": (m * H,),
        f"block.layers.{i}.mlp.up_gate_proj.weight": (ug_rows, H),
        f"block.layers.{i}.mlp.down_proj.weight": (down_rows, down_in),
    }

    if fmt == "convrot":
        # 块宽 64 的 convrot scale；down 输入维对齐后块数 11008/64 = 172
        for op, rows in (("linear_qkv", qkv_rows), ("linear_g", g_rows),
                         ("linear_proj", proj_rows)):
            spec[f"block.layers.{i}.attention.{op}.weight.convrot_scale"] = (rows, 64)
        spec[f"block.layers.{i}.mlp.up_gate_proj.weight.convrot_scale"] = (ug_rows, 64)
        spec[f"block.layers.{i}.mlp.down_proj.weight.convrot_scale"] = (down_rows, 172)
    elif fmt == "comfy_quant":
        # 逐行 scale + comfy_quant 元数据；键挂在 op 前缀上（无 .weight）；down_proj 保留 BF16，不带 scale
        for op, rows in (("linear_qkv", qkv_rows), ("linear_g", g_rows),
                         ("linear_proj", proj_rows)):
            prefix = f"block.layers.{i}.attention.{op}"
            spec[prefix + ".weight_scale"] = (rows, 1)
            spec[prefix + ".comfy_quant"] = (72,)
        ug_prefix = f"block.layers.{i}.mlp.up_gate_proj"
        spec[ug_prefix + ".weight_scale"] = (ug_rows, 1)
        spec[ug_prefix + ".comfy_quant"] = (72,)
    # bf16：无线性 scale，以上权重即全部期望键。
    return spec


def build_spec(cfg: RefinerArchConfig, fmt: str) -> Dict[str, Tuple[int, ...]]:
    spec = _adapter_spec(cfg)
    for i in range(cfg.num_layers):
        spec.update(_layer_spec(cfg, fmt, i))
    return spec


# --------------------------------------------------------------------------
# 权重 header 枚举（只读结构，不整包加载张量）
# --------------------------------------------------------------------------


def _open_header(path: str) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    from safetensors import safe_open
    info: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    with safe_open(path, framework="pt", device="cpu") as h:
        for k in h.keys():
            sl = h.get_slice(k)
            info[k] = (str(sl.get_dtype()), tuple(sl.get_shape()))
    return info


def inspect_checkpoint(path: str, cfg: Optional[RefinerArchConfig] = None) -> Dict[str, object]:
    """离线校验单文件 refiner 权重：缺失 / 多余 / 形状不符 / scale 配对。

    返回 ``{ok, format, n_keys, expected, missing, extra, shape_mismatch, scale_broken, notes}``。
    """
    cfg = cfg or RefinerArchConfig()
    info = _open_header(path)
    fmt = classify_format(info)
    spec = build_spec(cfg, fmt)

    missing = [k for k in spec if k not in info]
    extra = [k for k in info if k not in spec]
    shape_mismatch = [
        {"key": k, "expected": list(spec[k]), "actual": list(info[k][1])}
        for k in spec if k in info and tuple(info[k][1]) != tuple(spec[k])
    ]

    scale_broken: List[str] = []
    linear_ops = ("linear_qkv", "linear_g", "linear_proj", "up_gate_proj", "down_proj")

    def _is_linear_weight(k: str) -> bool:
        return k.endswith(".weight") and k.startswith("block.layers.") and any(
            f".{op}." in k for op in linear_ops
        )

    if fmt == "convrot":
        for k in info:
            if _is_linear_weight(k) and k + ".convrot_scale" not in info:
                scale_broken.append(k)
    elif fmt == "comfy_quant":
        for k in info:
            if not _is_linear_weight(k) or k.endswith("down_proj.weight"):
                continue  # down_proj 保留 BF16，不带 scale
            if k[: -len(".weight")] + ".weight_scale" not in info:
                scale_broken.append(k)

    notes: List[str] = []
    if fmt == "convrot":
        notes.append("convrot: down_proj 输入维按 128 对齐垫到 %d" % cfg.down_in_padded)
    ok = not (missing or shape_mismatch or scale_broken)
    return {
        "ok": ok,
        "format": fmt,
        "n_keys": len(info),
        "expected": len(spec),
        "missing": missing,
        "extra": extra,
        "shape_mismatch": shape_mismatch,
        "scale_broken": scale_broken,
        "notes": notes,
    }


# --------------------------------------------------------------------------
# 蒸馏 LoRA（.student_low）映射与校验
# --------------------------------------------------------------------------

# 每个算子：(完整 op 路径, 分组, 输入维, 输出维, LoRA rank)。
# 门控线性 linear_g 的 rank = q 头数（32），其余算子 rank = 128；down 输入用原始 intermediate（不垫 11008）。
def _lora_ops(cfg: RefinerArchConfig) -> List[Tuple[str, str, int, int, int]]:
    H = cfg.hidden_size
    return [
        ("attention.linear_g", "attention", cfg.hidden_size, cfg.num_heads_q, cfg.num_heads_q),
        ("attention.linear_proj", "attention", cfg.num_heads_q * cfg.head_dim, H, cfg.lora_rank),
        ("attention.linear_qkv", "attention", H, cfg.qkv_out, cfg.lora_rank),
        ("mlp.down_proj", "mlp", cfg.intermediate, H, cfg.lora_rank),
        ("mlp.up_gate_proj", "mlp", H, 2 * cfg.intermediate, cfg.lora_rank),
    ]


def inspect_lora(path: str, cfg: Optional[RefinerArchConfig] = None) -> Dict[str, object]:
    """校验蒸馏 LoRA 的 rank / 模态维 / 形状，并给出 ``.student_low`` -> 槽位的改名映射。"""
    cfg = cfg or RefinerArchConfig()
    info = _open_header(path)
    expected: Dict[str, Tuple[int, ...]] = {}
    rename: Dict[str, str] = {}

    for i in range(cfg.num_layers):
        m = cfg.modality(i)
        for op, _group, in_dim, out_dim, rank in _lora_ops(cfg):
            pre = f"block.layers.{i}.{op}"
            expected[pre + ".lora_A.student_low"] = (m, rank, in_dim)
            expected[pre + ".lora_B.student_low"] = (m, out_dim, rank)
            rename[pre + ".lora_A.student_low"] = pre + ".lora_A"
            rename[pre + ".lora_B.student_low"] = pre + ".lora_B"

    missing = [k for k in expected if k not in info]
    extra = [k for k in info if k not in expected]
    shape_mismatch = [
        {"key": k, "expected": list(expected[k]), "actual": list(info[k][1])}
        for k in expected if k in info and tuple(info[k][1]) != tuple(expected[k])
    ]
    return {
        "ok": not (missing or shape_mismatch),
        "n_keys": len(info),
        "expected": len(expected),
        "missing": missing,
        "extra": extra,
        "shape_mismatch": shape_mismatch,
        "rename": rename,
    }


def map_lora_state_dict(
    state: Dict[str, object], cfg: Optional[RefinerArchConfig] = None
) -> Dict[str, object]:
    """把载入的 LoRA 张量按 ``.student_low`` 改名到模型槽位 ``lora_A`` / ``lora_B``。

    仅做键名改写，张量保持原样；``lora_scale``（α/rank）取值留待 S3 对照官方 LoRA 加载代码确认。
    """
    out: Dict[str, object] = {}
    # 直接按后缀规则改写，避免重复跑一遍 header 校验
    for k, v in state.items():
        if k.endswith(".lora_A.student_low"):
            out[k[: -len(".student_low")]] = v
        elif k.endswith(".lora_B.student_low"):
            out[k[: -len(".student_low")]] = v
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------
# 运行时挂载入口（S3 填充；当前为幂等 no-op，供 T8 hook 调用）
# --------------------------------------------------------------------------


def apply(*args, **kwargs) -> bool:
    """T8 后端运行时注入入口。

    S2 阶段只落地配置 / 校验 / LoRA 映射，模型类与前向在 S3 接入。重复调用幂等。
    """
    if getattr(apply, MARKER, False):
        return True
    setattr(apply, MARKER, True)
    return True


# --------------------------------------------------------------------------
# 离线自检入口：python bsai_t8_refiner.py <ckpt> [lora] ...
# --------------------------------------------------------------------------


def _report_one(path: str) -> Dict[str, object]:
    if "lora" in os.path.basename(path).lower():
        return inspect_lora(path)
    return inspect_checkpoint(path)


if __name__ == "__main__":
    import sys

    targets = sys.argv[1:]
    if not targets:
        print("usage: bsai_t8_refiner.py <refiner.safetensors> [lora.safetensors ...]")
        sys.exit(2)
    all_ok = True
    for t in targets:
        rep = _report_one(t)
        all_ok &= bool(rep.get("ok"))
        print(f"\n=== {os.path.basename(t)}")
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    sys.exit(0 if all_ok else 1)
