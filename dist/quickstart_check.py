"""quickstart_check.py QUICKSTART.md PACKAGE_DIR (DESIGN C46; used by dist/test-package-windows.sh): run every
`./build/neuromz ...` command of QUICKSTART's code blocks with PACKAGE_DIR's neuromz.exe, in PACKAGE_DIR, and compare
its output (stdout and stderr) with the guide's, line by line; only the timings (`0.0s`, `0.1s`) are normalized, and a
guide line `…` ends the comparison of that block. `$ cat lesson.txt` writes the file the guide shows; `< lesson.txt` feeds it. The caller sets the environment
(NEUROMZ_CLIENT_CONFIG isolated, the PATH without CUDA). Exit 0 when every command matches."""
import os
import re
import subprocess
import sys

guide, pkg = sys.argv[1], sys.argv[2]
exe = os.path.join(pkg, 'neuromz.exe')
lines = open(guide, encoding='utf-8').read().split('\n')

# commands and their expected output, from the ``` blocks
cmds = []  # (command line, expected lines, file to write or None)
inblock = False
cur = None
for ln in lines:
    if ln.startswith('```'):
        if inblock and cur:
            cmds.append(cur)
            cur = None
        inblock = not inblock
        continue
    if not inblock:
        continue
    if ln.startswith('$ '):
        if cur:
            cmds.append(cur)
        cur = [ln[2:], []]
    elif cur is not None:
        cur[1].append(ln)

timing = re.compile(r'\b\d+\.\d+s\b')
def norm(s):
    return timing.sub('T', s.rstrip())

ok = bad = 0
for cmd, expect in cmds:
    while expect and not expect[-1].strip():
        expect.pop()
    if cmd.startswith('cat lesson.txt'):
        with open(os.path.join(pkg, 'lesson.txt'), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(expect) + '\n')
        print('wrote lesson.txt (%d lines)' % len(expect))
        continue
    if not cmd.startswith('./build/neuromz'):
        print('skipped (not the program): %s' % cmd)
        continue
    args = cmd[len('./build/neuromz'):].split()
    stdin = None
    if '<' in args:
        i = args.index('<')
        stdin = open(os.path.join(pkg, args[i + 1]), 'rb').read()
        args = args[:i] + args[i + 2:]
    r = subprocess.run([exe] + args, cwd=pkg, input=stdin, capture_output=True)
    got = (r.stdout + r.stderr).decode('utf-8', 'replace').replace('\r', '').split('\n')
    while got and not got[-1].strip():
        got.pop()
    diffs = []
    for k, e in enumerate(expect):
        if e.strip() == '…':
            break
        g = got[k] if k < len(got) else '<missing>'
        if norm(e) != norm(g):
            diffs.append((k + 1, e, g))
    if '…' not in [e.strip() for e in expect] and len(got) > len(expect):
        diffs.append((len(expect) + 1, '<end>', got[len(expect)]))
    if diffs:
        bad += 1
        print('DIFFERS (exit %d): neuromz%s' % (r.returncode, cmd[len('./build/neuromz'):]))
        for k, e, g in diffs[:6]:
            print('  line %d\n    guide: %s\n    got:   %s' % (k, e, g))
    else:
        ok += 1
        print('same (exit %d, %d lines): neuromz%s' % (r.returncode, len(expect), cmd[len('./build/neuromz'):]))
print('%d commands the same as QUICKSTART, %d differ' % (ok, bad))
sys.exit(1 if bad else 0)
