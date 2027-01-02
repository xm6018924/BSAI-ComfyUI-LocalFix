"""BSAI 修复脚本：把被「非 contrib 版 opencv」覆盖的 cv2 恢复成完整 contrib。

现象（2027-01-02 启动日志）：
    # dzNodes: LayerStyle -> Cannot import name 'guidedFilter' from 'cv2.ximgproc'
    % python -c "import cv2;print(cv2.__version__, hasattr(cv2.ximgproc,'guidedFilter'))"
    5.1.0 False        # cv2.ximgproc 只剩 7 个符号

根因：pip 里同时存在三个同名 `cv2` 发行包，谁后装谁覆盖 `site-packages/cv2/`：
    opencv-contrib-python 5.0.0.93   ← 真正带 ximgproc（guidedFilter 在这）
    opencv-python          5.1.0.95  ← 非 contrib，被 ComfyUI-Manager 自动装依赖时拉进来
    opencv-python-headless 5.1.0.95  ← 同上
结果 `cv2/ximgproc` 是残缺混合体，只有 7 个符号，guidedFilter / createGuidedFilter 全丢。

修法（**必须先关掉 ComfyUI**，cv2 的 dll/pyd 在进程里是锁着的，热修会 Access denied）：
    .\\python\\python.exe -s ComfyUI\\custom_nodes\\_BSAI_LocalFix\\bsai_fix_opencv.py
    （可带版本号覆盖：... bsai_fix_opencv.py 5.0.0.93）

脚本幂等：cv2.ximgproc 已经完整就直接退出，不做任何 pip 操作。
"""

import os
import subprocess
import sys
from importlib import metadata

PKGS_BAD = ("opencv-python", "opencv-python-headless")
PKG_GOOD = "opencv-contrib-python"
DEFAULT_CONTRIB = "5.1.0.95"


def cv2_state():
    """返回 (是否完整, 说明)。"""
    try:
        import cv2
    except Exception as e:
        return False, f"import cv2 失败: {e}"
    ver = getattr(cv2, "__version__", "?")
    mod = getattr(cv2, "ximgproc", None)
    if mod is None:
        return False, f"cv2 {ver}: 没有 ximgproc 子模块（装的是非 contrib 版）"
    n = len([a for a in dir(mod) if not a.startswith("_")])
    if not hasattr(mod, "guidedFilter"):
        return False, f"cv2 {ver}: ximgproc 缺 guidedFilter（只有 {n} 个符号，属于被覆盖的残缺态）"
    return True, f"cv2 {ver}: ximgproc 完整（{n} 个符号，guidedFilter 在）"


def installed_versions():
    out = []
    for name in PKGS_BAD + (PKG_GOOD,):
        try:
            out.append(f"{name}=={metadata.version(name)}")
        except Exception:
            out.append(f"{name}=未安装")
    return out


def pip(*args):
    cmd = [sys.executable, "-s", "-m", "pip", *args]
    print("  $ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def recheck_in_subprocess():
    """在新进程里复核：本进程的 sys.modules 里 cv2 是旧的（甚至已残缺），直接 import 会拿到缓存。"""
    code = ("import cv2;"
            "m=getattr(cv2,'ximgproc',None);"
            "print(cv2.__version__,"
            " bool(m is not None and hasattr(m,'guidedFilter')),"
            " len([a for a in dir(m) if not a.startswith('_')]) if m is not None else -1)")
    out = subprocess.run([sys.executable, "-s", "-c", code],
                         capture_output=True, text=True).stdout.strip()
    print(f"[opencv 修复] 新进程复核: {out}")
    return out.split()[-2:] == ["True"] or out.split()[1:2] == ["True"]


def main():
    target = sys.argv[1].strip() if len(sys.argv) > 1 else DEFAULT_CONTRIB
    ok, info = cv2_state()
    print(f"[opencv 修复] 现状: {info}")
    print("[opencv 修复] 已装: " + "; ".join(installed_versions()))
    if ok:
        print("[opencv 修复] 已经完整，无需处理。")
        return 0

    print(f"[opencv 修复] 卸载三个同名 cv2 发行包，只保留下面的 contrib {target} …")
    pip("uninstall", "-y", "opencv-python", "opencv-python-headless", PKG_GOOD)
    print(f"[opencv 修复] 安装 {PKG_GOOD}=={target}（--no-deps，避免再牵扯 numpy 等）…")
    rc = pip("install", "--no-deps", "--force-reinstall", f"{PKG_GOOD}=={target}")
    if rc != 0:
        print(f"[opencv 修复] 安装失败 rc={rc}，先确认 ComfyUI 已关闭、网络可用。")
        return rc

    ok2 = recheck_in_subprocess()
    ok3, info3 = cv2_state()
    print(f"[opencv 修复] 本进程(旧缓存): {info3}")
    if not ok2:
        print("[opencv 修复] 新进程里仍不完整 —— 可能是别的插件又装回了 opencv-python，"
              "或同一进程里还残留旧 cv2；关掉所有 python 再跑一次本脚本。")
        return 1
    print("[opencv 修复] 完成：LayerStyle / dzNodes 的 guidedFilter 应该不再报错了。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
