"""BSAI LocalFix: T8 MAGI-2 扁平 INT8 ConvRot 文本编码器支持（运行时注入）。

本模块属于 `_BSAI_LocalFix` 自愈层，**不修改 T8 上游插件的任何文件**。所有新增逻辑
都放在这里；T8 插件被 Manager 更新 / `git reset --hard` 冲掉注入的 hook 后，
LocalFix 引导层会在下次启动时重新写入 hook，再由 hook 调用本模块 `apply()` 重新生效。

支持的权重：与上游 BF16 目录 / GGUF / FP8 / AWQ / GPTQ 并列的扁平单文件
``*_int8_convrot.safetensors``（Qwen3.5-27B，行级 I8 + 逐行 ``weight_scale``）。

甄别口径（避免误收库里其它尺寸同名 convrot）：
  - 权重键必须含裸 ``embed_tokens.weight``（不带 ``model.`` / ``model.language_model.`` 前缀）；
  - 至少有一个 ``*.weight_scale``；
  - 同级目录 config.json 为 64 层 / 5120 宽，或某个投影的第二维为 5120。
"""

from contextlib import ExitStack
from pathlib import Path

MARKER = "_bsai_t8_encoder_patched"


def _sibling_config_27b(path):
    """读取扁平文件同级目录的 config.json，确认是 27B（64 层 / 5120 宽）。"""
    cfg = path.parent / "config.json"
    if not cfg.is_file():
        return False
    try:
        import json
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        text = raw.get("text_config", raw)
        return (text.get("num_hidden_layers") == 64 and text.get("hidden_size") == 5120)
    except Exception:
        return False


def _is_t8_27b_flat(path):
    """判断是否为 T8 可用的 27B 扁平 INT8 ConvRot safetensors。"""
    p = Path(path)
    if not (p.is_file() and p.suffix.lower() == ".safetensors"):
        return False
    if not p.stem.lower().endswith("_int8_convrot"):
        return False
    try:
        from safetensors import safe_open
    except Exception:
        return False
    try:
        with safe_open(p, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            shapes = {k: f.get_slice(k).get_shape() for k in keys}
    except Exception:
        return False
    if "embed_tokens.weight" not in keys:
        return False
    if not any(k.endswith(".weight_scale") for k in keys):
        return False
    if _sibling_config_27b(p):
        return True
    # 兜底：任一投影第二维 = 5120（27B 宽度）
    for k, shp in shapes.items():
        if k.endswith(".weight") and len(shp) == 2 and shp[1] == 5120:
            return True
    return False


def _validate_flat(path):
    """校验扁平文件内 I8 投影都带逐行 scale；embedding/norm/卷积为浮点张量不强制。"""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        dtypes = {k: f.get_slice(k).get_dtype() for k in keys}
    i8 = [k for k in keys if dtypes[k] == "I8"]
    if not i8:
        raise ValueError(f"{path.name} 没有 INT8 编码权重")
    missing = [k for k in i8 if k + "_scale" not in keys]
    if missing:
        raise ValueError(f"{path.name} 缺少 {missing[0]}_scale")


def _decode_int8(weight, scale, name, device):
    """行级对称反量化：out = I8 * weight_scale（FP32 相乘后转 BF16）。"""
    import torch

    if weight.ndim != 2:
        raise ValueError(f"{name} 必须是二维矩阵")
    if scale.ndim != 2 or scale.shape[0] != weight.shape[0] or scale.shape[1] != 1:
        raise ValueError(f"{name}_scale 形状非法，期望 ({weight.shape[0]}, 1)")
    out = weight.to(device=device, dtype=torch.float32)
    out.mul_(scale.to(device=device, dtype=torch.float32))
    return out.to(dtype=torch.bfloat16)


def _build_packed_class(text_mod):
    """动态构造 ConvRotPackedWeights，继承 T8 的 _Weights 基类。"""
    base = getattr(text_mod, "_Weights")

    class ConvRotPackedWeights(base):
        """扁平单文件 INT8 ConvRot：逐层流式解码，embedding 用裸键。"""

        def __init__(self, path, config):
            from safetensors import safe_open

            p = Path(path)
            # 基类 file() 按「目录 / 文件名」拼路径，故 self.path 存父目录，文件名进 files。
            self.path = p.parent
            with safe_open(p, framework="pt", device="cpu") as f:
                self.files = {key: p.name for key in f.keys()}

        def embeddings(self, token_ids, device):
            import torch
            from safetensors import safe_open

            key = "embed_tokens.weight"
            with safe_open(self.file(key), framework="pt", device="cpu") as f:
                table = f.get_tensor(key)
                rows = table.index_select(0, token_ids.flatten())
            return rows.unsqueeze(0).to(device=device, dtype=torch.bfloat16)

        def layer(self, i, module, device):
            import torch
            from safetensors import safe_open

            prefix = f"layers.{i}."
            state = {}
            with ExitStack() as stack:
                opened = {}

                def read(name):
                    fp = self.file(name)
                    if fp not in opened:
                        opened[fp] = stack.enter_context(
                            safe_open(fp, framework="pt", device="cpu"))
                    return opened[fp].get_tensor(name)

                for key, param in module.state_dict().items():
                    name = prefix + key
                    weight = read(name)
                    if weight.shape != param.shape:
                        raise ValueError(
                            f"{name} 形状 {tuple(weight.shape)}，期望 {tuple(param.shape)}")
                    if weight.dtype == torch.int8:
                        scale = read(name + "_scale")
                        state[key] = _decode_int8(weight, scale, name, device)
                    elif weight.dtype in (torch.float32, torch.bfloat16, torch.float16):
                        state[key] = weight.to(device=device, dtype=torch.bfloat16)
                    else:
                        raise ValueError(f"{name} 出现意外张量类型 {weight.dtype}")
            module.load_state_dict(state, strict=True, assign=True)

    return ConvRotPackedWeights


def _patch_discover(encoders_mod):
    if getattr(encoders_mod.discover, MARKER, False):
        return
    orig = encoders_mod.discover

    def patched(roots):
        result = orig(roots)
        seen = {p.resolve() for p in result.values()}
        for root in roots:
            if not root.is_dir():
                continue

            def add(file):
                if file.resolve() in seen:
                    return
                seen.add(file.resolve())
                name = file.relative_to(root).as_posix()
                if name in result:
                    name = f"{root.name}/{name}"
                result.setdefault(name, file)

            for child in sorted(root.iterdir()):
                if child.name.startswith("."):
                    continue
                if _is_t8_27b_flat(child):
                    add(child)
                elif child.is_dir():
                    for nested in sorted(child.iterdir()):
                        if _is_t8_27b_flat(nested):
                            add(nested)
        return result

    patched.MARKER = MARKER
    patched._bsai_patched = True
    encoders_mod.discover = patched


def _patch_check_files(encoders_mod):
    if getattr(encoders_mod.check_files, MARKER, False):
        return
    orig = encoders_mod.check_files

    def patched(path):
        if _is_t8_27b_flat(path):
            _validate_flat(path)
            return
        return orig(path)

    patched._bsai_patched = True
    encoders_mod.check_files = patched


def _patch_tokenizer_directory(encoders_mod):
    if getattr(encoders_mod.tokenizer_directory, MARKER, False):
        return
    orig = encoders_mod.tokenizer_directory
    tokenizer_files = getattr(encoders_mod, "TOKENIZER_FILES", [])
    vision_folder = getattr(encoders_mod, "VISION_FOLDER", "qwen35-vision")

    def fallback(path, roots):
        parent = Path(path).parent
        search = [parent, *roots, parent.parent]
        for root in search:
            for cand in (root, root / "text_encoder", root / "qwen35-tokenizer",
                         root / vision_folder):
                if all((cand / f).is_file() for f in tokenizer_files):
                    try:
                        encoders_mod.config_for(cand)
                        return cand
                    except Exception:
                        continue
        raise RuntimeError(
            "Missing Qwen3.5-27B tokenizer. Place config.json, tokenizer.json, "
            "tokenizer_config.json and chat_template.jinja beside the encoder.")

    def patched(path, roots=()):
        try:
            return orig(path, roots)
        except Exception:
            if not _is_t8_27b_flat(path):
                raise
            return fallback(path, roots)

    patched._bsai_patched = True
    encoders_mod.tokenizer_directory = patched


def _patch_reader(text_mod, encoders_mod):
    if getattr(text_mod._reader, MARKER, False):
        return
    orig = text_mod._reader
    packed_cls = _build_packed_class(text_mod)

    def patched(path, config):
        if _is_t8_27b_flat(path):
            return packed_cls(path, config)
        return orig(path, config)

    patched._bsai_patched = True
    text_mod._reader = patched


def apply(encoders_mod, text_mod):
    """运行时把扁平 INT8 ConvRot 支持接到 T8 backend 模块上（幂等）。"""
    if getattr(apply, MARKER, False):
        return
    _patch_discover(encoders_mod)
    _patch_check_files(encoders_mod)
    _patch_tokenizer_directory(encoders_mod)
    _patch_reader(text_mod, encoders_mod)
    apply._bsai_patched = True
    print("[BSAI LocalFix] 已为 T8 MAGI-2 接入扁平 INT8 ConvRot 文本编码器支持")
