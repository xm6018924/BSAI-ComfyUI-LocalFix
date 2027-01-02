# ---------------------------------------------------------------------------
# BSAI startup-speed patch: cache importlib.metadata.packages_distributions()
# 现象：ComfyUI 每次冷启动固定多花 ~11s，卡在 transformers 的
#       is_flash_attn_2_available()（diffusers -> transformers 必经）。
# 根因：该函数内部调用 importlib.metadata.packages_distributions()，会为 site-packages
#       里 660 个分发逐个读 RECORD（torch 的 RECORD 上万行）推导顶层包名；
#       这是他库里唯一的大头，且每个进程只算一次、结果稳定。
# 处理：按「site-packages 分发指纹（dist-info 数量 + 目录 mtime）」做磁盘缓存，
#       指纹变化（装/卸包）即自动失效重算，不改任何第三方源码。
# ---------------------------------------------------------------------------
def _bsai_install_packages_distributions_cache():
    import importlib.metadata as _md
    import json as _json
    import os as _os

    if getattr(_md, "_bsai_pd_cache_installed", False):
        return
    _orig = _md.packages_distributions
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _cache_file = _os.path.join(_here, ".bsai_cache", "packages_distributions.json")
    # 先建好缓存目录：否则首次写缓存会改 site-packages 的 mtime，让指纹在下一轮失效一次。
    try:
        _os.makedirs(_os.path.dirname(_cache_file), exist_ok=True)
    except OSError:
        pass

    def _fingerprint():
        try:
            count = sum(1 for n in _os.listdir(_here) if n.endswith(".dist-info"))
            return {"n": count, "mtime": int(_os.stat(_here).st_mtime_ns)}
        except OSError:
            return None

    def _packages_distributions():
        stamp = _fingerprint()
        if stamp is not None:
            try:
                with open(_cache_file, "r", encoding="utf-8") as fh:
                    cached = _json.load(fh)
                if cached.get("stamp") == stamp and isinstance(cached.get("mapping"), dict):
                    return cached["mapping"]
            except (OSError, ValueError):
                pass
        mapping = _orig()
        if stamp is not None:
            try:
                _os.makedirs(_os.path.dirname(_cache_file), exist_ok=True)
                tmp = _cache_file + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    _json.dump({"stamp": stamp, "mapping": mapping}, fh)
                _os.replace(tmp, _cache_file)
            except OSError:
                pass
        return mapping

    _packages_distributions.__name__ = getattr(_orig, "__name__", "packages_distributions")
    _md.packages_distributions = _packages_distributions
    _md._bsai_pd_cache_installed = True


try:
    _bsai_install_packages_distributions_cache()
except Exception:
    pass

# ---------------------------------------------------------------------------
# BSAI 自愈：ComfyUI 主进程启动前，把 _BSAI_LocalFix\bsai-patches 的提速补丁重打一遍
# 为什么放在这里：sitecustomize 在任何 custom_nodes 被 import 之前执行，
#   所以上游 pod 更新覆盖了补丁文件时，本次启动就已经恢复，不必等下一次。
# 只在 argv 指向 ComfyUI\main.py 时跑，pip/探针/其它 python 进程不受影响。
# ---------------------------------------------------------------------------
def _bsai_auto_apply_local_fix():
    import os as _os
    import sys as _sys

    if getattr(_sys, '_bsai_local_fix_done', False):
        return
    _sys._bsai_local_fix_done = True

    try:
        argv = ' '.join(getattr(_sys, 'argv', []) or []).replace('\\', '/').lower()
    except Exception:
        return
    if 'comfyui' not in argv or 'main.py' not in argv:
        return

    # __file__ = <kano>\python\Lib\site-packages\sitecustomize.py -> 上溯 4 层 = kano 根
    kano = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__)))))
    runner = _os.path.join(kano, 'ComfyUI', 'custom_nodes', '_BSAI_LocalFix',
                           'bsai-patches', 'bsai_patch_runner.py')
    if not _os.path.isfile(runner):
        return
    try:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location('_bsai_patch_runner', runner)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _mod.run(check_only=False, quiet=True)
    except Exception:
        pass


try:
    _bsai_auto_apply_local_fix()
except Exception:
    pass