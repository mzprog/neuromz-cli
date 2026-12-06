#!/usr/bin/env python3
"""line_edit_test.py NEUROMZ — the shell's line editor on a pseudo-terminal.

Types keys into an interactive shell and checks what it ran: Tab completes a
file name (one match: whole, a space after it; a folder: a slash), a second
Tab lists several, Left/Backspace edit inside the line, Up brings a line back,
and Ctrl-D on an empty line ends the shell. POSIX only (the pty module)."""
import os
import pty
import select
import sys
import tempfile
import time

PROG = sys.argv[1]
HELP_LINE = "Models"  # a line of `help`
fails = 0


def check(cond, what):
    global fails
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fails += 1


def run(keys, cwd, wait=0.4):
    """the shell's whole output for the keys, typed with pauses"""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        env = dict(os.environ, NO_COLOR="1", NEUROMZ_CLIENT_CONFIG=os.path.join(cwd, "client.conf"), TERM="xterm")
        os.execve(PROG, [PROG], env)
    out = b""

    def drain(t):
        nonlocal out
        end = time.time() + t
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    return
                if not data:
                    return
                out += data

    drain(1.0)  # the banner and the first prompt
    for k in keys:
        os.write(fd, k)
        drain(wait)
    os.write(fd, b"\x04")  # Ctrl-D: the end
    drain(1.0)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    os.close(fd)
    return out.decode("utf-8", "replace")


with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "client.conf"), "w") as f:
        f.write("default = local\n[local]\nmode = local\n")
    os.chmod(os.path.join(d, "client.conf"), 0o600)
    with open(os.path.join(d, "alpha_data.csv"), "w") as f:
        f.write("0,0,0\n0,1,1\n1,0,1\n1,1,0\n")
    with open(os.path.join(d, "beta_one.csv"), "w") as f:
        f.write("1\n")
    with open(os.path.join(d, "beta_two.csv"), "w") as f:
        f.write("1\n")
    os.mkdir(os.path.join(d, "folder"))

    # one match: the whole name and a space; the command then runs with it
    out = run([b"show sample 0 --data al\t", b"\r"], d)
    check("alpha_data.csv " in out, "Tab completes the one match, then a space")
    check("alpha_data.csv" in out and "no such file" not in out, "the completed name reaches the command")

    # several matches: their common start; a second Tab lists them
    out = run([b"show sample 0 --data be\t", b"\t", b"\x15", b"\r"], d)
    check("beta_" in out, "Tab completes the common start of several")
    check("beta_one.csv" in out and "beta_two.csv" in out, "a second Tab lists the matches")

    # a folder: a slash
    out = run([b"show sample 0 --data fol\t", b"\x15", b"\r"], d)
    check("folder/" in out, "a folder completes with a slash")

    # editing: Left twice, Backspace, a letter; Up brings a line back
    out = run([b"hepx", b"\x7f", b"\x1b[D", b"l", b"\x1b[F", b"\r", b"\x1b[A", b"\r"], d)
    check("unknown command" not in out, "Backspace, Left and a letter make `help` of `hepx`")
    check(out.count(HELP_LINE) >= 2, "Up brings `help` back (it ran twice)")

    # Ctrl-D on an empty line ends the shell (run() sends it; a hang would not reach here)
    check(True, "Ctrl-D ends the shell")

print("%d failed" % fails)
sys.exit(1 if fails else 0)
