# BSAI 冷启动提速补丁（自愈层）

上游 `custom_nodes` 包一旦更新，我改过的那几个片段会被覆盖，启动又慢回去。这里把改动存成**可重打的补丁**，
并在 ComfyUI 主进程启动前自动套一遍，所以「上游更新 → 下次启动自动恢复」，不需要记着手工改。

## 目录

```
bsai-patches/
  manifest.json            # 补丁清单（id / kind / 目标 / marker / 为什么）
  bsai_patch_runner.py     # 重打器（纯标准库）
  apply-patches.ps1        # 手工入口：-Check 只看，缺省 -Apply
  perf/                    # 8 个 unified diff + 2 个 sitecustomize 片段
  last-run.json            # 最近一次运行结果（自动生成）
  _bak/                    # 片段类补丁追加前的文件备份（自动生成）
```

清单里 10 条（都能用 `apply-patches.ps1 -Check` 看状态）：

| id | 目标 | 收益 |
| --- | --- | --- |
| `sitecustomize-pd-cache` | `python\Lib\site-packages\sitecustomize.py`（末尾追加） | `packages_distributions()` 冷调用 15s → 0.006s |
| `sitecustomize-pip-probe-cache` | `python\Lib\site-packages\sitecustomize.py`（末尾追加第二段） | `pip list/freeze/show` 按 site-packages 指纹缓存，ComfyUI-Manager 的 prestartup 8.5s → 1.5s |
| `qwenvl-gguf-scan-memo` | `ComfyUI-QwenVL-Mod\AILab_QwenVL_GGUF.py` | 每次 INPUT_TYPES 的 `rglob` 走 60s 扫描缓存；日志不再刷屏 |
| `qwenvl-enhancer-scan-memo` | `ComfyUI-QwenVL-Mod\AILab_QwenVL_GGUF_PromptEnhancer.py` | 同上 + 模型清单 30s memo |
| `yue2-service-negative-cache` | `Comfyui-YuE2-T8\nodes.py` | 探 8189 失败不再每次吃 2s；/object_info 24s → 9s |
| `h3-readable-diagnostics-lazy-audio` | `comfyui-minimax-h3-audio-T8\h3_t8\readable_diagnostics.py` | import 时全量 sha256（~5s）改惰性 |
| `h3-readable-diagnostics-lazy-solh3` | `BSAI-ComfyUI-Sol-H3\h3_t8\readable_diagnostics.py` | 同上（第二份副本） |
| `alekpet-lazy-argos` | `ComfyUI_Custom_Nodes_AlekPet\ArgosTranslateNode\argos_translate_node.py` | `argostranslate`→stanza→spacy 顶层导入移进函数；该包净增量 6.05s → 2.09s（-5.7s 摊薄前） |
| `qwentts-lazy-qwen-tts` | `ComfyUI-Qwen-TTS\nodes.py` | 顶层 `import qwen_tts` 改 `_ensure_qwen_tts()` 惰性；净增量 2.50s → 0.09s |
| `layerstyle-lazy-timm` | `comfyui_layerstyle\py\ben_ultra.py` | `timm.models.layers` 三个符号改 4 处方法内导入；layerstyle 净增量 5.04s → 4.32s（BiRefNet 的 `@register_model` 装饰器仍需 timm） |

## pip 探测缓存要注意的两件事

- 缓存键 = `site-packages` 里 `*.dist-info` 的名字集合 + mtime 指纹；**装包/卸包后自动失效**，
  所以不会出现"装完包还读到旧清单"。
- 包没装时 `pip show X` 会抛 `CalledProcessError`：缓存记 `failed: true`，下次直接抛同一个异常，
  不重复 spawn 子进程。想整块关掉：`set BSAI_NO_PIP_CACHE=1`。
- 缓存目录 `python\Lib\site-packages\.bsai_cache\`（和 `packages_distributions.json` 放一起，可随时删）。


## 怎么判"已经打过了"

看目标文件里有没有该条的 `marker` 字符串（补丁存在时必然出现）。**所以日常启动只有几次文件读取，不会 spawn git。**

## 三种状态

| 状态 | 含义 |
| --- | --- |
| `applied` | 已生效，跳过 |
| `patched-now` | 这次刚重新打上（上游覆盖过） |
| `conflict` | 上游上下文改了，**不动文件**，报出来等人工移植（`git apply --check` 失败才会出现） |

实测：`git checkout -- nodes.py` 模拟上游覆盖 → `patched-now`，重打后 `git diff` 与 `perf/*.patch` 逐字一致；
把补丁依赖的一行改名制造冲突 → `conflict`，文件未写、仍可编译。

## 谁在什么时候跑它

`python\Lib\site-packages\sitecustomize.py` 末尾挂了 `_bsai_auto_apply_local_fix()`：

- 只在 `argv` 同时含 `comfyui` 和 `main.py` 时执行（pip、探针、其它 python 进程不触发，已实测）；
- 执行时机在任何 `custom_nodes` 被 import 之前，所以上游覆盖的那次启动就已经恢复；
- 整段 try/except 包住，失败绝不影响启动

## 手工操作

```powershell
# 只看状态（0=全部已生效，2=有需要人工处理的）
powershell -NoProfile -File ComfyUI\custom_nodes\_BSAI_LocalFix\bsai-patches\apply-patches.ps1 -Check

# 缺什么补什么
powershell -NoProfile -File ...\apply-patches.ps1

# 想撤掉某一条：在对应包里 git checkout -- <file>（diff 类），
# 或从 _bak\ 里拿回追加前的 sitecustomize.py（片段类）
```

## 加新补丁

1. 在目标包里改好、`git -C <pack> diff -- <file> > perf\<id>.patch`；
2. 在 `manifest.json` 加一条 `{id, kind:"git", pack, file, patch, marker, why}`（`marker` 取一个补丁存在才有的字符串）；
3. `apply-patches.ps1 -Check` 应显示 `applied`。

只登记**不影响运行语义**的提速类改动；功能改写别混进来。
