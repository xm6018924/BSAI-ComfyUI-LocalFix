

# ==== BSAI 冷启动提速：pip 只读探测缓存（自愈层 _BSAI_LocalFix 维护）====
def _bsai_install_pip_probe_cache():
    """把 `python -m pip list|freeze|show` 这类只读探测的结果缓存到磁盘。

    这台机器上每次 pip 子进程要 1.7~2.4s，ComfyUI-Manager 的 prestartup 每次启动要跑
    freeze + list×2 + show（合计 6s 以上）。指纹按 site-packages 的 *.dist-info 数量 +
    目录 mtime，装包/卸包后自动失效，不会出现"装完包还读到旧清单"。
    设 BSAI_NO_PIP_CACHE=1 可整块关掉。
    """
    import glob
    import json
    import os
    import subprocess
    import sysconfig

    if os.environ.get('BSAI_NO_PIP_CACHE'):
        return
    real = subprocess.check_output
    if getattr(real, '_bsai_pip_probe', False):
        return

    try:
        paths = sysconfig.get_paths()
        base = paths.get('purelib') or paths.get('platlib')
    except Exception:
        return
    if not base or not os.path.isdir(base):
        return
    cache_dir = os.path.join(base, '.bsai_cache')
    mem = {}

    def _fingerprint():
        try:
            n = len(glob.glob(os.path.join(base, '*.dist-info')))
            return '%d|%d' % (n, os.stat(base).st_mtime_ns)
        except OSError:
            return None

    def _key(parts):
        try:
            i = parts.index('-m')
        except ValueError:
            return None
        if i + 2 >= len(parts) or parts[i + 1].lower() != 'pip':
            return None
        sub = parts[i + 2].lower()
        if sub not in ('list', 'freeze', 'show'):
            return None
        return '|'.join(parts[i + 2:])

    def patched(cmd, *args, **kwargs):
        try:
            parts = cmd.split() if isinstance(cmd, str) else [str(x) for x in cmd]
        except Exception:
            return real(cmd, *args, **kwargs)
        key = _key(parts) if parts else None
        fp = _fingerprint() if key else None
        if key is None or fp is None:
            return real(cmd, *args, **kwargs)

        want_bytes = not (kwargs.get('text') or kwargs.get('universal_newlines')
                          or kwargs.get('encoding'))
        hit = mem.get(key)
        if not hit or hit[0] != fp:
            fname = 'pip_%s.json' % key.replace('|', '_').replace('/', '_').replace(':', '_')
            path = os.path.join(cache_dir, fname)
            text, failed = None, False
            if os.path.isfile(path):
                try:
                    with open(path, 'r', encoding='utf-8') as fh:
                        disk = json.load(fh)
                    if disk.get('fp') == fp:
                        text = disk.get('text')
                        failed = bool(disk.get('failed'))
                except Exception:
                    text = None
            if text is None:
                try:
                    out = real(cmd, *args, **kwargs)
                    text = out.decode('utf-8', 'replace') if isinstance(out, bytes) else out
                except subprocess.CalledProcessError:
                    text, failed = '', True
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    tmp = path + '.tmp'
                    with open(tmp, 'w', encoding='utf-8') as fh:
                        json.dump({'fp': fp, 'text': text, 'failed': failed}, fh)
                    os.replace(tmp, path)
                except Exception:
                    pass
            hit = (fp, text, failed)
            mem[key] = hit

        text, failed = hit[1], hit[2]
        if failed:
            raise subprocess.CalledProcessError(1, cmd, output='')
        return text.encode('utf-8') if want_bytes else text

    patched._bsai_pip_probe = True
    subprocess.check_output = patched


try:
    _bsai_install_pip_probe_cache()
except Exception:
    pass
