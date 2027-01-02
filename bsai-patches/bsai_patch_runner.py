"""BSAI 冷启动提速补丁：自愈重打器（纯标准库，无第三方依赖）。

用法：
    python bsai_patch_runner.py --check     # 只报告状态，不写文件
    python bsai_patch_runner.py --apply     # 缺的补上（默认动作）
    python bsai_patch_runner.py --quiet     # 静默：只打印问题（启动时自动调用走这个）

两类补丁（见 manifest.json）：
  * kind="git"     —— 目标包是 git 仓库时用的 unified diff。只改我改的片段，上游其它更新保留。
                      先 `git apply --check`，不行再 `git apply --3way --check`（上游挪了行还能吸收）；
                      都失败就报"需人工移植"，绝不硬写坏文件。
  * kind="snippet" —— 往目标文件末尾追加整块代码（如 sitecustomize.py），追加前后做 compile 校验，
                      失败自动回滚备份。

判定已经打过：目标文件里能搜到该补丁的 marker 字符串。所以日常运行只有几次文件读取，
不会 spawn git —— 只有上游把文件覆盖回去了才会真正执行 git apply。

路径一律由本文件位置推导（bsai-patches <- _BSAI_LocalFix <- custom_nodes <- ComfyUI <- kano 根），
不写死盘符、不依赖 cwd。
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOCALFIX = os.path.dirname(HERE)
CUSTOM_NODES = os.path.dirname(LOCALFIX)
KANO = os.path.dirname(os.path.dirname(CUSTOM_NODES))     # 上溯 4 层 = kano 整合包根
MANIFEST = os.path.join(HERE, 'manifest.json')
STATE = os.path.join(HERE, 'last-run.json')
BAKDIR = os.path.join(HERE, '_bak')

STATUS_APPLIED = 'applied'
STATUS_APPLICABLE = 'applicable'
STATUS_PATCHED = 'patched-now'
STATUS_CONFLICT = 'conflict'
STATUS_MISSING = 'missing-target'
STATUS_SKIP = 'skipped'


def _read(path):
    with open(path, 'rb') as fh:
        return fh.read().decode('utf-8', 'replace')


def _load_manifest():
    with open(MANIFEST, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def _git(pack_dir, *args):
    """在包目录里跑 git，返回 (ok, output)"""
    try:
        p = subprocess.run(['git', '-C', pack_dir] + list(args),
                           capture_output=True, text=True, timeout=120)
        out = (p.stdout or '') + (p.stderr or '')
        return p.returncode == 0, out.strip()
    except Exception as exc:
        return False, str(exc)


def _target_path(item):
    if item['kind'] == 'git':
        return os.path.join(CUSTOM_NODES, item['pack'], item['file'])
    return os.path.join(KANO, item['target'].replace('/', os.sep))


def _is_applied(item, target):
    if not os.path.isfile(target):
        return None
    try:
        return item['marker'] in _read(target)
    except Exception:
        return None


def _apply_git(item, target, verbose):
    pack_dir = os.path.join(CUSTOM_NODES, item['pack'])
    patch = os.path.join(HERE, item['patch'].replace('/', os.sep))
    if not os.path.isfile(patch):
        return STATUS_MISSING, '补丁文件不存在：%s' % item['patch']
    if not os.path.isdir(os.path.join(pack_dir, '.git')):
        return STATUS_CONFLICT, '%s 不是 git 仓库，无法用 diff 补丁；请手工比对 perf/%s' % (
            item['pack'], os.path.basename(patch))

    ok, out = _git(pack_dir, 'apply', '--check', '--whitespace=nowarn', patch)
    if not ok:
        ok3, out3 = _git(pack_dir, 'apply', '--3way', '--check', '--whitespace=nowarn', patch)
        if ok3:
            ok, out = _git(pack_dir, 'apply', '--3way', '--whitespace=nowarn', patch)
        else:
            return STATUS_CONFLICT, '上下文已变、无法安全套用（--check 失败：%s）' % (out3 or out)[:300]
    else:
        ok, out = _git(pack_dir, 'apply', '--whitespace=nowarn', patch)

    if not ok:
        return STATUS_CONFLICT, 'git apply 失败：%s' % out[:300]

    if item['marker'] not in _read(target):
        return STATUS_CONFLICT, 'git apply 报成功，但 marker 没出现（可能补丁是空改动）'
    return STATUS_PATCHED, '已套用 %s' % item['patch']


def _apply_snippet(item, target, verbose):
    snippet_path = os.path.join(HERE, item['snippet'].replace('/', os.sep))
    if not os.path.isfile(snippet_path):
        return STATUS_MISSING, '片段文件不存在：%s' % item['snippet']
    if not os.path.isfile(target):
        return STATUS_MISSING, '目标不存在：%s' % item['target']

    orig = _read(target)
    snippet = _read(snippet_path)
    new = orig
    if not new.endswith('\n'):
        new += '\n'
    new += '\n' + snippet
    try:
        compile(new, target, 'exec')
    except SyntaxError as exc:
        return STATUS_CONFLICT, '追加后语法校验失败，已放弃：%s' % exc

    os.makedirs(BAKDIR, exist_ok=True)
    bak = os.path.join(BAKDIR, '%s.%s.bak' % (os.path.basename(target), time.strftime('%Y%m%d-%H%M%S')))
    shutil.copy2(target, bak)
    with open(target, 'wb') as fh:
        fh.write(new.encode('utf-8'))
    return STATUS_PATCHED, '已追加片段（备份 %s）' % os.path.relpath(bak, KANO)


def run(check_only=False, quiet=False):
    items = _load_manifest().get('items', [])
    results = []
    changed = 0
    problems = 0

    for item in items:
        target = _target_path(item)
        applied = _is_applied(item, target)
        rec = {'id': item['id'], 'kind': item['kind'], 'target': os.path.relpath(target, KANO),
               'marker': item['marker']}

        if applied is None:
            rec['status'] = STATUS_MISSING
            rec['detail'] = '目标文件不存在'
            problems += 1
        elif applied:
            rec['status'] = STATUS_APPLIED
            rec['detail'] = '已生效'
        elif check_only:
            rec['status'] = STATUS_APPLICABLE
            rec['detail'] = '未生效，可套用（补丁文件在）'
        else:
            try:
                if item['kind'] == 'git':
                    st, detail = _apply_git(item, target, not quiet)
                else:
                    st, detail = _apply_snippet(item, target, not quiet)
            except Exception as exc:
                st, detail = STATUS_CONFLICT, '异常：%s' % exc
            rec['status'] = st
            rec['detail'] = detail
            if st == STATUS_PATCHED:
                changed += 1
            elif st == STATUS_CONFLICT:
                problems += 1
        results.append(rec)

    if not quiet or problems or changed:
        print('[BSAI 补丁] 清单 %d 条，本次新套用 %d 条，问题 %d 条' % (len(items), changed, problems))
        for rec in results:
            if quiet and rec['status'] == STATUS_APPLIED:
                continue
            print('  %-13s %-52s %s' % (rec['status'], rec['target'], rec.get('detail', '')))
        if problems:
            print('[BSAI 补丁] 有 %d 条需要人工处理：上游结构可能已改，按 perf/*.patch 手工移植后重跑。' % problems)

    try:
        with open(STATE, 'w', encoding='utf-8') as fh:
            json.dump({'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'results': results}, fh,
                      ensure_ascii=False, indent=1)
    except Exception:
        pass

    return {'changed': changed, 'problems': problems, 'results': results}


def main(argv):
    check_only = '--check' in argv or '-check' in argv
    quiet = '--quiet' in argv or '-quiet' in argv
    res = run(check_only=check_only, quiet=quiet)
    return 0 if not res['problems'] else 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
