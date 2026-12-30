#!/usr/bin/env python3
"""pty_answer.py ANSWER PROG ARGS... — PROG on a pseudo-terminal: when it asks a question that ends in "[y/N] ", the
ANSWER and Enter are typed (ANSWER "-": the input ends instead, Ctrl-D). Everything it wrote is printed, the question
on a line of its own, and the exit status is PROG's (1 more than the most when it never asked). POSIX only (the pty
module): cli_smoke's checks of a delete's y/n."""
import os
import pty
import select
import sys
import time

answer, argv = sys.argv[1], sys.argv[2:]
pid, fd = pty.fork()
if pid == 0:
    os.execvp(argv[0], argv)
out, asked, end = b"", False, time.time() + 60
while time.time() < end:
    r, _, _ = select.select([fd], [], [], 0.1)
    if r:
        try:
            data = os.read(fd, 65536)
        except OSError:
            break
        if not data:
            break
        out += data
    if not asked and out.rstrip(b" ").endswith(b"[y/N]"):
        asked = True
        os.write(fd, b"\x04" if answer == "-" else answer.encode() + b"\n")
_, status = os.waitpid(pid, 0)
os.close(fd)
sys.stdout.write(out.decode("utf-8", "replace").replace("\r\n", "\n") + "\n")
sys.stdout.write("(asked)\n" if asked else "(not asked)\n")
sys.exit(os.waitstatus_to_exitcode(status) if asked else 255)
