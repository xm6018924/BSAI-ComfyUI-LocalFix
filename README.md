# BSAI LocalFix

百声 AI 整合包的 ComfyUI 启动自愈层。每次 ComfyUI 启动时执行，幂等；任何一步失败只打印一行，绝不影响启动。

Boot-time self-healing layer for the BSAI ComfyUI integration pack. Idempotent, fail-safe: any failure prints one line and never blocks startup.

## 为什么独立成仓库 / Why its own repo

本模块刻意放在各 BSAI 插件目录之外——插件被更新或执行 `git reset --hard origin/main` 时不会把它冲掉。独立成仓库后，C 盘（v43）与 G 盘（Intel XPU 包）共用同一远端，同步与回滚都走 git。

Deliberately kept outside each BSAI plugin repo so plugin updates / hard resets cannot wipe it. With its own repo, the C-drive (v43) and G-drive (Intel XPU pack) installs share one remote; sync and rollback go through git.

## 自愈项 / Self-heal entries

| 函数 | 作用 |
|---|---|
| `_ensure_strata_port_guard` | 启动 BSAI-LLM-Strata 引擎前先释放端口，避免 `port ... already in use` |
| `_ensure_ptd_search_dirs` | 注册 PTD 适配器搜索目录（`models/ptd`、`models/loras/H3/H3加速/PTD`） |
| `_ensure_pinned_hostbuf_headroom` | 接管 `pinned_hostbuf_size`：预留 = 2×模型 + 2GB，避免 aimdo hostbuf 溢出 |
| `_ensure_convert_old_quants_dedup` | 剥离前缀后不再重复注入带前缀的 `comfy_quant` |
| `_ensure_pin_memory_mmap_guard` | `pin_memory` 失败静默 + 负缓存（只读 mmap 权重 `cudaHostRegister` 必失败），消除 `Pin error` 刷屏 |
| `_ensure_custom_node_upstreams` | 给缺 upstream 的自定义节点仓库补 `branch.<X>.remote/merge`，消除 Manager 的 `CUSTOM NODE CHECK: Error` |
| `_ensure_manager_gitcheck_result` | 给 ComfyUI-Manager 的 `git_helper.py` 补缺失的 else 分支（本地领先远端时也输出结果），消除 `Fetch error` 刷屏 |
| `_ensure_manager_pip_blacklist` | 把会卡死启动的 VCS 依赖（`git+…/facebookresearch/sam2`）写进 Manager 的 `pip_blacklist.list` |
| `_ensure_t8_encoder_hook` | 给 Comfyui-Magi2-Lightning-T8 补一行 hook，接入扁平 `*_int8_convrot.safetensors` 文本编码器（逻辑在 `bsai_t8_encoder.py`，运行时挂载，不改上游源码） |

## 部署 / Install

放到 `<ComfyUI>/custom_nodes/_BSAI_LocalFix/`。目录名以 `_` 开头，ComfyUI 不作为节点加载，只执行模块级引导代码。

Drop into `<ComfyUI>/custom_nodes/_BSAI_LocalFix/`. The leading underscore keeps ComfyUI from loading it as a node pack; only the module-level bootstrap runs.

## T8 扁平 INT8 ConvRot 编码器（升级自愈说明）

`Comfyui-Magi2-Lightning-T8` 上游只认 GGUF / BF16 目录 / FP8 / AWQ / GPTQ。扁平单文件
`*_int8_convrot.safetensors`（Qwen3.5-27B，行级 I8 + 逐行 `weight_scale`）的接入逻辑全部放在
本仓库 `bsai_t8_encoder.py`，启动时由 hook 调 `apply()` 运行时挂载到 T8 的 `backend.encoders` /
`backend.text`，**不改动上游源码**。

- 上游被 Manager 更新或 `git reset --hard` 冲掉 hook 后，下次启动 `_ensure_t8_encoder_hook()`
  幂等补回 `__init__.py` 末尾的 hook；hook 再重新 `apply()`。
- 甄别口径：裸 `embed_tokens.weight` 键 + `weight_scale` + 27B 宽度（64 层 / 5120），
  避免误收库里 9B / 32B / 4B / 8B 等同名 convrot 文件。
