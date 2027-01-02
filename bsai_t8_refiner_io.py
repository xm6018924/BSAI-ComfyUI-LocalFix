"""BSAI LocalFix: MAGI-2 原生 refiner 单文件装载 / 反量化（S3-b）。

与 ``bsai_t8_refiner.py``（配置/校验）、``bsai_t8_refiner_model.py``（模型骨架）配套，
属 ``_BSAI_LocalFix`` 自愈层，不改 T8 上游源码。

本阶段只做"把 checkpoint 张量反量化成 plain 权重、形状对齐模型槽位"，前向数学仍在 S3-b/S4。
反量化复用 comfy_kitchen eager 后端（纯 Python/CPU 可跑，不依赖 CUDA 内核）：
  - simple int8：``out = q.float() * scale``（逐行 scale 广播）；
  - convrot int8：先 simple 反量化，再按 Hadamard 分组旋转回原基（groupsize 来自元数据）。

三套格式口径（与 S2 校验器一致）：
  - ``bf16``：全明文 plain，直接复制。
  - ``comfy_quant``（std int8）：线性 I8 + ``*.weight_scale`` F32(rows,1) + ``*.comfy_quant`` U8(72)；
    down_proj 保留 BF16 plain。元数据 JSON 含 ``convrot`` / ``convrot_groupsize``。
  - ``convrot``（pro int8）：线性 I8 + ``*.weight.convrot_scale`` F16(rows,64) 块 scale；
    down 输入维垫到 11008，按配置切片回 10920。反量化 = 64 列块逐块 scale + 256 组 Hadamard
    旋转回原基（``dequant_pro_convrot``）；实测对 bf16 明文 corr=1.0000、MSE≈1e-9。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import torch

from bsai_t8_refiner import (
    RefinerArchConfig,
    classify_format,
    _open_header,
    map_lora_state_dict,
)
from bsai_t8_refiner_model import model_state_shapes

# comfy_kitchen eager 反量化（纯 Python 实现，CPU 可用）
from comfy_kitchen.backends.eager.quantization import (  # type: ignore
    dequantize_int8_simple,
    dequantize_int8_convrot_weight,
)
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight  # type: ignore

# pro convrot 口径（实测与 bf16 明文 corr=1.0 / MSE≈1e-9）：
# 先按 64 列块逐块 scale，再按 256 列组 Hadamard 旋转回原基。
_PRO_BLOCK = 64
_PRO_ROT = 256

# 线性算子（参与 scale 配对的权重）
_LINEAR_OPS = ("linear_qkv", "linear_g", "linear_proj", "up_gate_proj", "down_proj")


def _is_linear_weight(key: str) -> bool:
    return key.endswith(".weight") and key.startswith("block.layers.") and any(
        f".{op}." in key for op in _LINEAR_OPS
    )


def _read_cq_meta(f, prefix: str) -> Dict[str, object]:
    """读取 comfy_quant 72 字节元数据 JSON；缺失返回空 dict。"""
    cq = prefix + ".comfy_quant"
    try:
        t = f.get_tensor(cq)
        return json.loads(bytes(t.tolist()).decode("utf-8", errors="replace"))
    except Exception:
        return {}


def dequant_linear(
    q: torch.Tensor,
    scale: Optional[torch.Tensor],
    convrot: bool,
    groupsize: int,
) -> torch.Tensor:
    """把单张 I8 线性权重反量化成 plain 浮点权重（std comfy_quant 路径）。"""
    if scale is None:
        return q.float()
    if convrot:
        return dequantize_int8_convrot_weight(q, scale, int(groupsize))
    return dequantize_int8_simple(q, scale)


def dequant_pro_convrot(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """pro int8 convrot 反量化（块宽 64 逐块 scale + 256 组 Hadamard 旋转回原基）。

    实测对 bf16 明文 corr=1.0000、MSE≈1e-9（仅 bf16 舍入误差）。
    """
    rows, cols = q.shape
    qf = q.float()
    sf = scale.float()
    nb = cols // _PRO_BLOCK
    simple = (qf.reshape(rows, nb, _PRO_BLOCK) * sf[:, :, None]).reshape(rows, cols)
    h = _build_hadamard(_PRO_ROT, device=q.device, dtype=torch.float32)
    return _rotate_weight(simple, h, _PRO_ROT)


def _source_kind(info: Dict[str, Tuple[str, Tuple[int, ...]]], key: str, fmt: str) -> str:
    """判定模型槽位 key 在 checkpoint 里的来源类型：plain / comfy_int8 / pro_int8。"""
    if not _is_linear_weight(key):
        return "plain"
    base = key[: -len(".weight")]
    if fmt == "comfy_quant":
        if key.endswith("down_proj.weight"):
            return "plain"
        if base + ".weight_scale" in info:
            return "comfy_int8"
        return "plain"
    if fmt == "convrot":
        if key + ".convrot_scale" in info:
            return "pro_int8"
        return "plain"
    return "plain"


def coverage_report(path: str, cfg: Optional[RefinerArchConfig] = None) -> Dict[str, object]:
    """离线覆盖率核对：模型槽位 ↔ checkpoint 键 / 形状（不整包加载张量）。

    返回 ``{ok, format, n_model_keys, missing, extra, shape_mismatch, pro_int8_keys}``。
    """
    cfg = cfg or RefinerArchConfig()
    info = _open_header(path)
    fmt = classify_format(info)
    expected = model_state_shapes(cfg)

    missing = [k for k in expected if k not in info]
    extra = [k for k in info if k not in expected and not (
        k.endswith(".weight_scale") or k.endswith(".convrot_scale") or k.endswith(".comfy_quant")
    )]
    shape_mismatch: List[Dict[str, object]] = []
    for k in expected:
        if k not in info:
            continue
        want = tuple(expected[k])
        got = tuple(info[k][1])
        if fmt == "convrot" and k.endswith("down_proj.weight"):
            # pro 打包垫零：checkpoint 第二维 11008，模型槽位 10920，装载时切片
            if got[0] != want[0] or got[1] != cfg.down_in_padded:
                shape_mismatch.append({"key": k, "expected": list(want), "actual": list(got)})
        elif want != got:
            shape_mismatch.append({"key": k, "expected": list(want), "actual": list(got)})

    pro_int8 = [k for k in expected if _source_kind(info, k, fmt) == "pro_int8"]
    return {
        "ok": not (missing or shape_mismatch),
        "format": fmt,
        "n_model_keys": len(expected),
        "missing": missing,
        "extra": extra,
        "shape_mismatch": shape_mismatch,
        "pro_int8_keys": len(pro_int8),
    }


def load_into_model(
    model: torch.nn.Module,
    path: str,
    cfg: Optional[RefinerArchConfig] = None,
    device: str = "cpu",
    on_pro_int8: str = "load",
) -> Dict[str, object]:
    """把 checkpoint 反量化后载入模型槽位（原地 copy）。

    参数:
      model: ``RefinerModel`` 实例。
      path: 单文件 safetensors。
      on_pro_int8: pro convrot 策略，默认 ``load``（反量化装载）；``skip`` 跳过该槽位
        保留初始化值并记到报告（排障用）。

    返回报告 ``{loaded, missing, skipped, pro_int8, dtype_mismatch}``。
    """
    cfg = cfg or RefinerArchConfig()
    info = _open_header(path)
    fmt = classify_format(info)

    # 推理装载：参数不需要梯度，避免 leaf requires-grad 上 in-place copy 报错
    for p in model.parameters():
        p.requires_grad_(False)

    import safetensors.torch as st  # noqa: F401  (确保后端可用)
    from safetensors import safe_open

    report: Dict[str, object] = {
        "loaded": 0, "missing": [], "skipped": [], "pro_int8": [], "dtype_mismatch": []
    }

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    slots = {**params, **buffers}

    with safe_open(path, framework="pt", device=device) as f:
        for key, slot in slots.items():
            kind = _source_kind(info, key, fmt)
            if key not in f.keys():
                report["missing"].append(key)
                continue

            raw = f.get_tensor(key).to(device)

            if kind == "pro_int8":
                report["pro_int8"].append(key)
                if on_pro_int8 == "skip":
                    report["skipped"].append(key)
                    continue
                scale = f.get_tensor(key + ".convrot_scale").to(device)
                plain = dequant_pro_convrot(raw, scale)
            elif kind == "comfy_int8":
                base = key[: -len(".weight")]
                scale = f.get_tensor(base + ".weight_scale").to(device)
                meta = _read_cq_meta(f, base)
                convrot = bool(meta.get("convrot", False))
                groupsize = int(meta.get("convrot_groupsize", 256))
                plain = dequant_linear(raw, scale, convrot, groupsize)
            else:
                plain = raw.float() if raw.dtype not in (torch.float32,) else raw

            # pro convrot down 切片到原始 intermediate（plain/bf16/comfy 不垫零，无需切）
            if fmt == "convrot" and key.endswith("down_proj.weight"):
                plain = plain[:, : cfg.intermediate]

            target = slot.dtype
            if plain.dtype != target:
                plain = plain.to(target)
            if plain.shape != tuple(slot.shape):
                report["dtype_mismatch"].append({"key": key, "shape": list(plain.shape),
                                                 "want": list(slot.shape)})
                continue
            with torch.no_grad():
                slot.copy_(plain)
            report["loaded"] += 1

    return report


def _resolve_linear(model: torch.nn.Module, path: str):
    """按 ``block.layers.N.<group>.<op>`` 导航到对应 ``RefinerLinear``。"""
    if not path.startswith("block.layers."):
        return None
    parts = path[len("block.layers."):].split(".")
    if len(parts) < 3:
        return None
    layer_idx, group, op = parts[0], parts[1], parts[2]
    try:
        layer = model.block.layers[int(layer_idx)]
        return getattr(getattr(layer, group), op)
    except (AttributeError, IndexError, ValueError):
        return None


def load_lora_into_model(
    model: torch.nn.Module,
    lora_path: str,
    cfg: Optional[RefinerArchConfig] = None,
    device: str = "cpu",
    lora_scale: float = 1.0,
) -> Dict[str, object]:
    """把蒸馏 LoRA 侧车绑到模型各线性层的旁路槽位（不并入基权重）。

    形状口径：A ``(m, rank, in)``，B ``(m, out, rank)``，m=专家/模态数；
    `lora_scale`（α/rank）侧车无 alpha 元数据，默认 1.0，渲染验收期对照官方复核。

    返回 ``{loaded, missing, shape_mismatch, lora_scale}``。
    """
    cfg = cfg or RefinerArchConfig()
    report: Dict[str, object] = {"loaded": 0, "missing": [], "shape_mismatch": [], "lora_scale": lora_scale}

    from safetensors import safe_open
    with safe_open(lora_path, framework="pt", device=device) as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    mapped = map_lora_state_dict(state, cfg)

    for key, val in mapped.items():
        if key.endswith(".lora_A"):
            lin_path, attr = key[: -len(".lora_A")], "lora_A"
        elif key.endswith(".lora_B"):
            lin_path, attr = key[: -len(".lora_B")], "lora_B"
        else:
            report["missing"].append(key)
            continue

        lin = _resolve_linear(model, lin_path)
        if lin is None:
            report["missing"].append(key)
            continue

        m = lin.num_experts
        val = val.to(device).float()
        if attr == "lora_A":
            want = (m, val.shape[1], lin.in_features)
            if tuple(val.shape) != want:
                report["shape_mismatch"].append({"key": key, "actual": list(val.shape), "want": list(want)})
                continue
            lin.lora_A = val
        else:
            want = (m, lin.out_features, val.shape[2])
            if tuple(val.shape) != want:
                report["shape_mismatch"].append({"key": key, "actual": list(val.shape), "want": list(want)})
                continue
            lin.lora_B = val
        lin.lora_scale = lora_scale
        report["loaded"] += 1

    return report
