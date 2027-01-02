"""BSAI LocalFix: MAGI-2 原生 refiner DiT 模型（S3-b 前向阶段，单设备移植）。

本文件与 ``bsai_t8_refiner.py``（配置/校验）、``bsai_t8_refiner_io.py``（装载/反量化）
配套，属 ``_BSAI_LocalFix`` 自愈层，**不改 T8 上游源码**。

前向结构严格对齐官方 ``inference/model/magi2_refiner.py``，但剥离掉官方依赖的分布式/
编译器内核：
  - 无 ulysses/CP/all-to-all：单 batch、单设备，token 顺序保持原始顺序；
  - 无 flash_attn：注意力走 ``torch.nn.functional.scaled_dot_product_attention``；
  - 无 magi_compiler / PSM：纯 eager 前向；
  - 纯残差结构（无 mHC 残差流），全 dense SwiGLU7（无 MoE）。

模块树 / 参数名 / 形状与 checkpoint 实测一致（见 ``model_state_shapes``）。模型
``down_proj`` 参数维恒为原始 intermediate 10920；convrot checkpoint 垫到 11008 属
打包对齐，由装载器切片，不进模型参数。

阶段口径：
  - S3-a：模块树 / 参数形状离线对齐（``compare_model_to_spec``）。
  - S3-b：Linear / RMSNorm / Attention / MLP / Adapter / PostAdapter 前向数学落地；
    LoRA 侧车旁路槽位预留（A/B 由 io 装载，``lora_scale`` 取值待渲染期对照官方复核）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from bsai_t8_refiner import RefinerArchConfig

VIDEO, AUDIO, TEXT = 0, 1, 2


# --------------------------------------------------------------------------
# 前向小工具
# --------------------------------------------------------------------------


def _modality_groups(
    modality_ids: Optional[torch.Tensor], num_modality: int
) -> List[Tuple[int, torch.Tensor]]:
    """把 token 按模态 id 分组，返回 ``[(mod_id, idx_tensor), ...]``。

    单模态层（num_modality==1）直接返回全体 token，对应官方 ``BaseLinear`` 单专家路径。
    """
    if num_modality == 1 or modality_ids is None:
        n = modality_ids.shape[0] if modality_ids is not None else 0
        return [(0, torch.arange(n, device=modality_ids.device if modality_ids is not None else None))]
    groups: List[Tuple[int, torch.Tensor]] = []
    for mod in (VIDEO, AUDIO, TEXT):
        idx = torch.nonzero(modality_ids == mod, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            groups.append((mod, idx))
    return groups


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """标准 RoPE（非 interleaved），x ``(N, heads, hd)``，cos/sin ``(N, ro//2)``。

    只作用前 ``ro_dim`` 维，其余维保持不变（对齐官方 ``apply_rotary_emb_torch``）。
    cos/sin 先重复到 ro_dim 再与 x_pre 相乘；rope 维小于 head_dim 时尾部留空。
    """
    ro_dim = min(cos.shape[-1] * 2, x.shape[-1])
    cos_h = cos[:, None, : ro_dim // 2].repeat_interleave(2, dim=-1)
    sin_h = sin[:, None, : ro_dim // 2].repeat_interleave(2, dim=-1)
    x_pre = x[..., :ro_dim]
    return torch.cat([x_pre * cos_h + _rotate_half(x_pre) * sin_h, x[..., ro_dim:]], dim=-1)


def swiglu7(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """官方 swiglu7：交错拆 glu / linear，clamp 后 sigmoid 门控，linear 额外 +1。"""
    orig = x.dtype
    t = x.float()
    x_glu, x_linear = t[..., ::2], t[..., 1::2]
    x_glu = x_glu.clamp(max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return (out_glu * (x_linear + 1)).to(orig)


# --------------------------------------------------------------------------
# RMSNorm（多模态权重沿 dim0 拼接）
# --------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """多模态 RMSNorm：权重 ``(dim * num_modality,)``，前向 ``x * rsqrt(mean(x²)+eps) * (w+1)``。"""

    def __init__(self, dim: int, num_modality: int = 1, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.zeros(dim * num_modality, dtype=torch.float32))

    def forward(self, x: torch.Tensor, modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig = x.dtype
        t = x.float()
        t = t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.num_modality == 1:
            t = t * (self.weight + 1)
        else:
            chunks = list(self.weight.chunk(self.num_modality, dim=0))
            out = torch.empty_like(t)
            for mod, idx in _modality_groups(modality_ids, self.num_modality):
                out[idx] = t[idx] * (chunks[mod] + 1)
            t = out
        return t.to(orig)


# --------------------------------------------------------------------------
# 线性（BaseLinear / NativeMoELinear 的单设备移植）
# --------------------------------------------------------------------------


class RefinerLinear(nn.Module):
    """纯 bf16 线性；mm 层把 ``num_experts`` 份权重沿 dim0 拼接，按模态分组前向。

    无 bias（官方 refiner 线性 bias=False）。LoRA 旁路槽位预留：``lora_A/lora_B``
    由 io 装载时创建；未装载时基权重前向，delta=0。
    """

    def __init__(self, in_features: int, out_features: int, num_experts: int = 1, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.weight = nn.Parameter(
            torch.empty((out_features * num_experts, in_features), dtype=torch.bfloat16)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features * num_experts, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)
        # LoRA 侧车（惰性绑定，plain tensor，不进主 checkpoint state_dict 规格）
        # lora_A 形状 (m, rank, in)，lora_B 形状 (m, out, rank)，m=模态/专家数。
        self.lora_A: Optional[torch.Tensor] = None
        self.lora_B: Optional[torch.Tensor] = None
        self.lora_scale: float = 1.0

    def _lora_delta(self, x: torch.Tensor, groups: List[Tuple[int, torch.Tensor]]) -> Optional[torch.Tensor]:
        if self.lora_A is None or self.lora_B is None:
            return None
        if self.num_experts == 1:
            a = self.lora_A[0]
            b = self.lora_B[0]
            return (x.to(a.dtype) @ a.t()) * self.lora_scale @ b.t()
        delta = torch.empty(x.shape[0], self.out_features, dtype=self.lora_A.dtype, device=x.device)
        for gi, (_mod, idx) in enumerate(groups):
            xi = x[idx].to(self.lora_A.dtype)
            delta[idx] = (xi @ self.lora_A[gi].t()) * self.lora_scale @ self.lora_B[gi].t()
        return delta

    def forward(self, x: torch.Tensor, modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        groups = _modality_groups(modality_ids, self.num_experts)
        xb = x.to(torch.bfloat16)
        if self.num_experts == 1:
            out = F.linear(xb, self.weight, self.bias)
        else:
            chunks_w = list(self.weight.chunk(self.num_experts, dim=0))
            chunks_b = list(self.bias.chunk(self.num_experts, dim=0)) if self.bias is not None else None
            out = torch.empty(x.shape[0], self.out_features, dtype=torch.bfloat16, device=x.device)
            for mod, idx in groups:
                out[idx] = F.linear(xb[idx], chunks_w[mod], chunks_b[mod] if chunks_b else None)
        delta = self._lora_delta(xb, groups)
        if delta is not None:
            out = out + delta.to(out.dtype)
        return out.to(x.dtype if x.dtype != torch.bfloat16 else torch.bfloat16)


# --------------------------------------------------------------------------
# 注意力
# --------------------------------------------------------------------------


class RefinerAttention(nn.Module):
    def __init__(self, cfg: RefinerArchConfig, num_modality: int):
        super().__init__()
        m = num_modality
        H = cfg.hidden_size
        self.cfg = cfg
        self.pre_norm = RMSNorm(H, num_modality=m)
        self.linear_qkv = RefinerLinear(H, cfg.qkv_out, num_experts=m)
        self.linear_g = RefinerLinear(H, cfg.num_heads_q, num_experts=m)
        self.linear_proj = RefinerLinear(cfg.num_heads_q * cfg.head_dim, H, num_experts=m)
        self.q_norm = RMSNorm(cfg.head_dim, num_modality=m)
        self.k_norm = RMSNorm(cfg.head_dim, num_modality=m)
        self.q_size = cfg.num_heads_q * cfg.head_dim
        self.kv_size = cfg.num_heads_kv * cfg.head_dim

    def forward(self, x: torch.Tensor, rope: torch.Tensor,
                modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        cfg = self.cfg
        h = self.pre_norm(x, modality_ids).to(torch.bfloat16)
        qkv = self.linear_qkv(h, modality_ids).to(torch.float32)

        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
        q = q.view(-1, cfg.num_heads_q, cfg.head_dim)
        k = k.view(-1, cfg.num_heads_kv, cfg.head_dim)
        v = v.view(-1, cfg.num_heads_kv, cfg.head_dim)

        g = self.linear_g(h, modality_ids).view(-1, cfg.num_heads_q)

        q = self.q_norm(q, modality_ids)
        k = self.k_norm(k, modality_ids)

        sin_emb, cos_emb = rope.tensor_split(2, -1)
        q = _apply_rope(q, cos_emb, sin_emb)
        k = _apply_rope(k, cos_emb, sin_emb)

        rep = cfg.num_heads_q // cfg.num_heads_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        ).squeeze(0)
        out = out * torch.sigmoid(g).unsqueeze(-1)
        out = out.reshape(-1, cfg.num_heads_q * cfg.head_dim).to(torch.bfloat16)
        return self.linear_proj(out, modality_ids)


class RefinerMLP(nn.Module):
    def __init__(self, cfg: RefinerArchConfig, num_modality: int):
        super().__init__()
        m = num_modality
        H = cfg.hidden_size
        self.pre_norm = RMSNorm(H, num_modality=m)
        self.up_gate_proj = RefinerLinear(H, 2 * cfg.intermediate, num_experts=m)
        self.down_proj = RefinerLinear(cfg.intermediate, H, num_experts=m)

    def forward(self, x: torch.Tensor, modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.pre_norm(x, modality_ids).to(torch.bfloat16)
        u = self.up_gate_proj(h, modality_ids).to(torch.float32)
        a = swiglu7(u).to(torch.bfloat16)
        return self.down_proj(a, modality_ids).to(torch.float32)


class RefinerLayer(nn.Module):
    def __init__(self, cfg: RefinerArchConfig, layer_idx: int):
        super().__init__()
        m = cfg.modality(layer_idx)
        self.attention = RefinerAttention(cfg, num_modality=m)
        self.mlp = RefinerMLP(cfg, num_modality=m)

    def forward(self, x: torch.Tensor, rope: torch.Tensor,
                modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attention(x, rope, modality_ids)
        x = x + self.mlp(x, modality_ids)
        return x


class RefinerBlock(nn.Module):
    def __init__(self, cfg: RefinerArchConfig):
        super().__init__()
        self.layers = nn.ModuleList([RefinerLayer(cfg, i) for i in range(cfg.num_layers)])

    def forward(self, x: torch.Tensor, rope: torch.Tensor,
                modality_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, rope, modality_ids)
        return x


# --------------------------------------------------------------------------
# 输入嵌入 / 位置 Fourier / 输出回投
# --------------------------------------------------------------------------


class RopeEmbed(nn.Module):
    """ElementWiseFourierEmbed：bands 缓冲与 checkpoint ``rope.bands`` 对齐。"""

    def __init__(self, bands: int = 16, temperature: float = 10000.0):
        super().__init__()
        self.temperature = temperature
        self.register_buffer("bands", torch.zeros(bands, dtype=torch.float32))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords_xyz = coords[:, :3]
        sizes = coords[:, 3:6]
        refs = coords[:, 6:9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1.0
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        coords_xyz = coords_xyz - centers
        proj = coords_xyz.unsqueeze(-1) * scales.unsqueeze(-1) * self.bands
        sin_proj = proj.sin()
        cos_proj = proj.cos()
        return torch.cat((sin_proj, cos_proj), dim=1).flatten(1)


class Adapter(nn.Module):
    """输入嵌入：video/audio/text 各一个 Linear，外加 Fourier RoPE 子模块。"""

    def __init__(self, cfg: RefinerArchConfig):
        super().__init__()
        H = cfg.hidden_size
        self.video_embedder = nn.Linear(cfg.video_in, H, bias=True, dtype=torch.float32)
        self.audio_embedder = nn.Linear(cfg.audio_in, H, bias=True, dtype=torch.float32)
        self.text_embedder = nn.Linear(cfg.text_in, H, bias=True, dtype=torch.float32)
        self.rope = RopeEmbed(16)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, video_mask: torch.Tensor,
                audio_mask: torch.Tensor, text_mask: torch.Tensor):
        rope = self.rope(coords)
        out = torch.zeros(x.shape[0], self.video_embedder.out_features, device=x.device, dtype=x.dtype)
        out[text_mask] = self.text_embedder(x[text_mask, : self.text_embedder.in_features])
        out[audio_mask] = self.audio_embedder(x[audio_mask, : self.audio_embedder.in_features])
        out[video_mask] = self.video_embedder(x[video_mask, : self.video_embedder.in_features])
        return out, rope


class PostAdapter(nn.Module):
    def __init__(self, cfg: RefinerArchConfig):
        super().__init__()
        H = cfg.hidden_size
        self.final_norm_video = RMSNorm(H, num_modality=1)
        self.final_norm_audio = RMSNorm(H, num_modality=1)
        self.final_linear_video = nn.Linear(H, cfg.video_in, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(H, cfg.audio_in, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, video_mask: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
        x_video = self.final_norm_video(x[video_mask].to(self.final_norm_video.weight.dtype))
        x_video = self.final_linear_video(x_video)
        x_audio = self.final_norm_audio(x[audio_mask].to(self.final_norm_audio.weight.dtype))
        x_audio = self.final_linear_audio(x_audio)
        max_c = max(self.final_linear_video.out_features, self.final_linear_audio.out_features)
        out = torch.zeros(x.shape[0], max_c, device=x.device, dtype=x.dtype)
        out[video_mask, : self.final_linear_video.out_features] = x_video
        out[audio_mask, : self.final_linear_audio.out_features] = x_audio
        return out


class RefinerModel(nn.Module):
    """官方 Top-level：``pre_adapter`` + ``block`` + ``post_adapter``。"""

    def __init__(self, cfg: RefinerArchConfig | None = None):
        super().__init__()
        self.cfg = cfg or RefinerArchConfig()
        self.pre_adapter = Adapter(self.cfg)
        self.block = RefinerBlock(self.cfg)
        self.post_adapter = PostAdapter(self.cfg)

    def forward(self, x: torch.Tensor, coords: torch.Tensor,
                modality_mapping: torch.Tensor) -> torch.Tensor:
        video_mask = modality_mapping == VIDEO
        audio_mask = modality_mapping == AUDIO
        text_mask = modality_mapping == TEXT

        x, rope = self.pre_adapter(x, coords, video_mask, audio_mask, text_mask)
        x = x.to(torch.bfloat16)
        x = self.block(x, rope, modality_mapping)
        return self.post_adapter(x, video_mask, audio_mask)


# --------------------------------------------------------------------------
# 离线形状对齐：模型 state_dict 键/形状 ↔ S2 规格
# --------------------------------------------------------------------------


def model_state_shapes(cfg: RefinerArchConfig | None = None) -> Dict[str, Tuple[int, ...]]:
    """返回模型参数/缓冲的 ``key -> shape``（供离线对齐，不实例化权重张量）。"""
    cfg = cfg or RefinerArchConfig()
    H = cfg.hidden_size
    spec: Dict[str, Tuple[int, ...]] = {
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
    for i in range(cfg.num_layers):
        m = cfg.modality(i)
        qkv_rows = m * cfg.qkv_out
        g_rows = m * cfg.num_heads_q
        proj_rows = m * cfg.num_heads_q * cfg.head_dim
        ug_rows = m * 2 * cfg.intermediate
        down_rows = m * H
        pre = f"block.layers.{i}."
        spec.update({
            pre + "attention.pre_norm.weight": (m * H,),
            pre + "attention.linear_qkv.weight": (qkv_rows, H),
            pre + "attention.linear_g.weight": (g_rows, H),
            pre + "attention.linear_proj.weight": (proj_rows, H),
            pre + "attention.q_norm.weight": (m * cfg.head_dim,),
            pre + "attention.k_norm.weight": (m * cfg.head_dim,),
            pre + "mlp.pre_norm.weight": (m * H,),
            pre + "mlp.up_gate_proj.weight": (ug_rows, H),
            pre + "mlp.down_proj.weight": (down_rows, cfg.intermediate),
        })
    return spec


def compare_model_to_spec(cfg: RefinerArchConfig | None = None) -> Dict[str, object]:
    """实例化模型，比对 ``state_dict`` 键/形状与规格；返回对齐报告（离线，不加载权重）。"""
    cfg = cfg or RefinerArchConfig()
    model = RefinerModel(cfg)
    actual = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    expected = model_state_shapes(cfg)
    missing = [k for k in expected if k not in actual]
    extra = [k for k in actual if k not in expected]
    mismatch = [
        {"key": k, "expected": list(expected[k]), "actual": list(actual[k])}
        for k in expected if k in actual and tuple(actual[k]) != tuple(expected[k])
    ]
    return {
        "ok": not (missing or extra or mismatch),
        "n_params": len(actual),
        "expected": len(expected),
        "missing": missing,
        "extra": extra,
        "shape_mismatch": mismatch,
    }
