"""quickstart_check.py QUICKSTART.md PACKAGE_DIR [--program CMD...]: run every `./build/neuromz ...`
command of QUICKSTART's plain ``` blocks with the package's program, in PACKAGE_DIR, and compare its output (stdout
and stderr) with the guide's, line by line. Used by dist/test-package-windows.sh, and by tests/quickstart_check_test.sh
on Linux (the same checks as dist/test-package.sh's).

What is not compared, because it differs on every correct build:
  - timings (`0.0s`, `0.1s`);
  - the build ids and dates of `--version` (`build 0a5828b 2026-12-01`: the guide says "yours will differ"); the
    versions (neuromz-cli 2.0.0, library 2.0.0, protocol 1.0.0) and the line's shape are compared.
A new model starts from random weights unless --seed is given, and the guide's commands give none (a reader's numbers
differ): the guide's outputs are those of seed 42, which this check adds to every `new` command that has no --seed.
A guide line `…` ends the comparison of that block; otherwise extra output is a difference. `$ cat lesson.txt` writes
the file the guide shows; `< lesson.txt` feeds it. Commands that are not the program (`head`) are skipped.

--program CMD...: the program to run instead of PACKAGE_DIR's neuromz(.exe), as a command and its first arguments
(the isolation guard's wrapper, say). The caller sets the environment (NEUROMZ_CLIENT_CONFIG isolated). Exit 0 when
every command matches and at least 8 commands were compared; 1 otherwise; 2 on a usage error."""
import os
import re
import subprocess
import sys

MIN_COMMANDS = 8

if len(sys.argv) < 3:
    sys.stderr.write(__doc__)
    sys.exit(2)
guide, pkg = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    if sys.argv[3] != '--program' or len(sys.argv) < 5:
        sys.stderr.write('usage: quickstart_check.py QUICKSTART.md PACKAGE_DIR [--program CMD...]\n')
        sys.exit(2)
    program = sys.argv[4:]
else:
    exe = os.path.join(pkg, 'neuromz.exe')
    program = [exe if os.path.exists(exe) else os.path.join(pkg, 'neuromz')]
lines = open(guide, encoding='utf-8').read().split('\n')

# commands and their expected output, from the plain ``` blocks (not ```sh or ```powershell: build steps)
cmds = []  # [command line, expected lines]
infence = plain = False
cur = None
for ln in lines:
    if ln.startswith('```'):
        if infence:
            if cur:
                cmds.append(cur)
                cur = None
            infence = plain = False
        else:
            infence, plain = True, ln.strip() == '```'
        continue
    if not plain:
        continue
    if ln.startswith('$ '):
        if cur:
            cmds.append(cur)
        cur = [ln[2:], []]
    elif cur is not None:
        cur[1].append(ln)

timing = re.compile(r'\b\d+\.\d+s\b')
# a build id and its date: a git short SHA (with -dirty for a modified tree) or "unknown", and YYYY-MM-DD
build = re.compile(r'\bbuild (?:[0-9a-f]{7,40}(?:-dirty)?|unknown) \d{4}-\d{2}-\d{2}\b')


def norm(s):
    return build.sub('build B', timing.sub('T', s.rstrip()))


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
    if args and args[0] == 'new' and '--seed' not in args:
        args += ['--seed', '42']  # the seed of the guide's outputs
    stdin = None
    if '<' in args:
        i = args.index('<')
        stdin = open(os.path.join(pkg, args[i + 1]), 'rb').read()
        args = args[:i] + args[i + 2:]
    r = subprocess.run(program + args, cwd=pkg, input=stdin, capture_output=True)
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
if ok + bad < MIN_COMMANDS:
    print('only %d commands found in %s (at least %d expected): the guide was not read' % (ok + bad, guide, MIN_COMMANDS))
    sys.exit(1)
sys.exit(1 if bad else 0)
