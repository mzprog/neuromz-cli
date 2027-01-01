#!/usr/bin/env python3
"""line_edit_test.py NEUROMZ — the shell's line editor on a pseudo-terminal.

Types keys into an interactive shell and checks what it ran: Tab completes a
file name (one match: whole, a space after it; a folder: a slash), a second
Tab lists several, Left/Backspace edit inside the line, Up brings a line back,
and Ctrl-D on an empty line ends the shell. Then what the screen shows, through
a small terminal (class Screen) that wraps, reflows on a resize, and gives East
Asian wide characters two columns: a line longer than the terminal's width,
editing in its middle, the history, a resize while typing, CJK and ASCII mixed,
and a coloured prompt. POSIX only (the pty module)."""
import fcntl
import os
import pty
import select
import struct
import sys
import tempfile
import termios
import time
import unicodedata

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
        env = dict(os.environ, NO_COLOR="1", NEUROMZ_CLIENT_CONFIG=os.path.join(cwd, "client.conf"), HOME=cwd,
                   TERM="xterm")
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


def cwidth(ch):
    """a character's columns, from Python's Unicode data (independent of the program's table)"""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Screen:
    """a terminal as xterm and VTE behave: the last column waits for the next character before wrapping, a wide
    character that does not fit starts the next row, ESC[nA / ESC[nC / ESC[J move and clear, colours are
    ignored, and a resize reflows the rows a long line wrapped over (as VTE, Windows Terminal and the Windows
    console do). Rows are kept from the start (no scrolling away); the top `height` of them are the screen."""

    def __init__(self, width, height=24):
        self.w, self.h = width, height
        self.rows, self.wrapped = [[None] * width], [False]
        self.r = self.c = 0
        self.pending = False
        self.esc = None  # the escape sequence being read

    def top(self):
        return max(0, len(self.rows) - self.h)

    def newline(self):
        self.r += 1
        if self.r == len(self.rows):
            self.rows.append([None] * self.w)
            self.wrapped.append(False)

    def put(self, ch):
        w = cwidth(ch)
        if w == 0:
            return
        if self.pending or self.c + w > self.w:
            self.wrapped[self.r] = True
            self.newline()
            self.c = 0
        self.pending = False
        self.rows[self.r][self.c] = ch
        if w == 2:
            self.rows[self.r][self.c + 1] = ""  # the second half of a wide character
        self.c += w
        if self.c >= self.w:
            self.c, self.pending = self.w - 1, True

    def feed(self, data):
        for ch in data:
            if self.esc is not None:
                self.esc += ch
                if self.esc == "[" or (self.esc.startswith("[") and not ("@" <= ch <= "~")):
                    continue
                self.control(self.esc)
                self.esc = None
            elif ch == "\x1b":
                self.esc = ""
            elif ch == "\r":
                self.c, self.pending = 0, False
            elif ch == "\n":
                self.newline()
                self.pending = False
            elif ch == "\b":
                self.c, self.pending = max(0, self.c - 1), False
            elif ch >= " ":
                self.put(ch)

    def control(self, seq):
        if not seq.startswith("["):
            return
        n = int(seq[1:-1]) if seq[1:-1].isdigit() else 1
        if seq[-1] == "A":
            self.r, self.pending = max(self.top(), self.r - n), False
        elif seq[-1] == "C":
            self.c, self.pending = min(self.w - 1, self.c + n), False
        elif seq[-1] == "J":
            for k in range(self.c, self.w):
                self.rows[self.r][k] = None
            del self.rows[self.r + 1:]
            del self.wrapped[self.r + 1:]
            self.wrapped[self.r] = False

    def resize(self, width):
        """the rows of each wrapped line joined and wrapped again at the new width; the cursor stays on its
        character"""
        rows, wrapped, r, c = [], [], 0, 0
        i = 0
        while i < len(self.rows):
            cells, cur = [], None
            while True:
                if i == self.r:
                    cur = len(cells) + self.c + (1 if self.pending else 0)
                cells += self.rows[i]
                i += 1
                if not self.wrapped[i - 1] or i == len(self.rows):
                    break
            while cells and cells[-1] is None:
                cells.pop()
            rows.append([None] * width)
            wrapped.append(False)
            col = 0
            for k, ch in enumerate(cells + [None] * max(0, (cur or 0) - len(cells) + 1)):
                if cur == k:
                    r, c = len(rows) - 1, col
                    if col >= width:
                        r, c = r + 1, 0
                if ch == "":
                    continue
                w = 2 if ch is not None and cwidth(ch) == 2 else 1
                if col + w > width:
                    wrapped[-1] = True
                    rows.append([None] * width)
                    wrapped.append(False)
                    col = 0
                    if cur == k:
                        r, c = len(rows) - 1, 0
                if ch is not None:
                    rows[-1][col] = ch
                    if w == 2:
                        rows[-1][col + 1] = ""
                col += w
            if r >= len(rows):
                rows.append([None] * width)
                wrapped.append(False)
        self.rows, self.wrapped, self.w = rows, wrapped, width
        self.r, self.c, self.pending = r, min(c, width - 1), False

    def text(self, i):
        return "".join(" " if ch is None else ch for ch in self.rows[i]).rstrip()

    def lines(self):
        """the visible rows, as text"""
        return [self.text(i) for i in range(self.top(), len(self.rows))]

    def under_cursor(self):
        ch = self.rows[self.r][self.c]
        return None if ch is None or self.pending else ch


def screen_run(steps, cwd, width, colour=False):
    """types the steps (bytes: keys; ("size", W): the terminal resized to W columns; ("snap", NAME): the screen
    as it is, kept under NAME) and returns the snapshots and the shell's whole output"""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        env = dict(os.environ, NEUROMZ_CLIENT_CONFIG=os.path.join(cwd, "client.conf"), HOME=cwd, TERM="xterm")
        env.pop("NO_COLOR", None)
        if not colour:
            env["NO_COLOR"] = "1"
        os.execve(PROG, [PROG], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, width, 0, 0))
    scr, snaps, raw = Screen(width), {}, b""
    dec = __import__("codecs").getincrementaldecoder("utf-8")("replace")

    def drain(t):
        nonlocal raw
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
                raw += data
                scr.feed(dec.decode(data))

    drain(1.0)
    for st in steps:
        if isinstance(st, bytes):
            os.write(fd, st)
            drain(0.3)
        elif st[0] == "size":
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, st[1], 0, 0))
            scr.resize(st[1])
            drain(0.3)
        else:
            snaps[st[1]] = (scr.lines(), scr.under_cursor(), scr.r - scr.top(), scr.c)
    os.write(fd, b"\x15\x04")  # Ctrl-U, Ctrl-D: the end
    drain(1.0)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    os.close(fd)
    return snaps, raw.decode("utf-8", "replace")


def the_line(lines, prompt="neuromz> "):
    """the last prompt's line on the screen: its rows joined (the rows below the prompt's that are not empty)"""
    at = max(i for i, l in enumerate(lines) if l.startswith(prompt))
    rows = lines[at:]
    while rows and not rows[-1]:
        rows.pop()
    return rows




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

    # ---------------------------------------------------------------- the screen
    P = "neuromz> "
    name = "".join(chr(ord("a") + k % 26) for k in range(70)) + ".nmz"

    # a line of three rows at 30 columns: drawn once, the rows above it untouched
    snaps, out = screen_run([("load " + name).encode(), ("snap", "long"), b"\r", ("snap", "after")], d, 30)
    lines = snaps["long"][0]
    rows = the_line(lines)
    check(sum(l.count(P.strip()) for l in lines) == 1, "a line past the width: the prompt once on the screen")
    check(len(rows) == 3 and "".join(rows) == P + "load " + name, "a line past the width: wrapped over three rows")
    check("no file" in out and name in out, "a line past the width: the command gets all of it")
    check(snaps["long"][2] == len(lines) - 1 and snaps["long"][3] == len(P + "load " + name) - 60,
          "a line past the width: the cursor at its end")

    # editing in the middle of the second row: Left 30 times, two letters, then Home and End
    steps = [("load " + name).encode(), b"\x1b[D" * 30, b"XY", ("snap", "mid"), b"\x01", ("snap", "home"),
             b"\x05", ("snap", "end"), b"\r"]
    snaps, out = screen_run(steps, d, 30)
    edited = name[:-30] + "XY" + name[-30:]
    rows = the_line(snaps["mid"][0])
    check("".join(rows) == P + "load " + edited and sum(l.count(P.strip()) for l in snaps["mid"][0]) == 1,
          "editing in the middle: the line redrawn in place")
    check(snaps["mid"][1] == name[-30], "editing in the middle: the cursor on the character after the insertion")
    check(snaps["home"][1] == "l", "Home: the cursor at the line's start, rows up")
    check(snaps["end"][1] is None and snaps["end"][2] == len(snaps["end"][0]) - 1, "End: the cursor at the end")
    check(edited in out, "editing in the middle: the command gets the edited line")

    # the history: Up brings back a line of three rows; Down a short one, the rows below cleared
    steps = [("load " + name).encode(), b"\r", b"x", b"\x1b[A", ("snap", "up"), b"\x1b[B", ("snap", "down"),
             b"\x1b[A", b"\x1b[A", ("snap", "first")]
    snaps, out = screen_run(steps, d, 30)
    check("".join(the_line(snaps["up"][0])) == P + "load " + name, "Up: the long line again, wrapped")
    check(the_line(snaps["down"][0]) == [P + "x"], "Down: the short line, nothing of the long one under it")
    check("".join(the_line(snaps["first"][0])) == P + "load " + name, "Up at the oldest line: it stays")

    # a resize while typing: 40 columns, narrower, then wider; the line stays whole and once
    half = ("load " + name)[:40]
    steps = [half.encode(), ("size", 25), ("load " + name)[40:].encode(), ("snap", "narrow"), ("size", 60),
             b"\x1b[D", b"\x1b[C", ("snap", "wide"), b"\r"]
    snaps, out = screen_run(steps, d, 40)
    for k, wd in (("narrow", 25), ("wide", 60)):
        lines = snaps[k][0]
        rows = the_line(lines)
        check("".join(rows) == P + "load " + name and all(len(r) <= wd for r in rows) and
              sum(l.count(P.strip()) for l in lines) == 1, "a resize to %d columns: the line whole, once" % wd)
    check(name in out and "no file" in out, "a resize: the command gets the whole line")

    # CJK and ASCII: wide characters take two columns and never split over two rows
    cjk = "汉字テスト漢字" * 3 + "abc"
    steps = [("load " + cjk).encode(), ("snap", "cjk"), b"\x1b[D" * 6, ("snap", "left"), b"Q", ("snap", "ins"),
             b"\r"]
    snaps, out = screen_run(steps, d, 21)
    rows = the_line(snaps["cjk"][0])
    widths = [sum(cwidth(ch) for ch in r) for r in rows]
    check("".join(rows) == P + "load " + cjk, "CJK: the line whole on the screen")
    check(all(w <= 21 for w in widths) and widths[0] == 20 and len(rows) == 3, "CJK: two columns each, no row past the width")
    check(snaps["left"][1] == cjk[-6], "CJK: Left moves a character, the cursor on it")
    check("".join(the_line(snaps["ins"][0])) == P + "load " + cjk[:-6] + "Q" + cjk[-6:] and snaps["ins"][1] == cjk[-6],
          "CJK: a letter inserted among wide characters")
    check(cjk[:-6] + "Q" + cjk[-6:] in out, "CJK: the command gets the line")

    # the next line starts on a row of its own: below a command's output that does not end in a newline (not drawn
    # over it), and right after one that does (no empty row)
    for cmd, what in ((b"! printf kept\r", "without a newline"), (b"! echo kept\r", "with a newline")):
        snaps, out = screen_run([cmd, ("snap", "kept")], d, 30)
        lines = snaps["kept"][0]
        at = max(i for i, l in enumerate(lines) if l.startswith(P.strip()))
        check(at > 0 and lines[at - 1] == "kept" and lines[at] == P.strip() and snaps["kept"][2:] == (at, len(P)),
              "a command's output %s: the next prompt on the row below it" % what)

    # a coloured prompt: its colour codes take no columns
    snaps, out = screen_run([("load " + name).encode(), ("snap", "c"), b"\x1b[D" * 10, ("snap", "cl")], d, 30,
                            colour=True)
    rows = the_line(snaps["c"][0])
    check("".join(rows) == P + "load " + name and sum(l.count(P.strip()) for l in snaps["c"][0]) == 1,
          "a coloured prompt: the line wrapped as without colours")
    check(snaps["cl"][1] == name[-10], "a coloured prompt: the cursor where it belongs")

    # keys typed while generate writes are not echoed into its text, and the echo is back after it: when it ends,
    # and when a second Ctrl-C ends the program
    with open(os.path.join(d, "run.txt"), "w") as f:
        f.write("the quick brown fox jumps over the lazy dog. " * 40 + "\n")
    env = dict(os.environ, NO_COLOR="1", NEUROMZ_CLIENT_CONFIG=os.path.join(d, "client.conf"), HOME=d, TERM="xterm")
    import subprocess
    subprocess.run([PROG, "new", "text", "16", "16:embed", "16", "29:out", "--vocab", os.path.join(d, "run.txt"),
                    "--seed", "1", "-o", os.path.join(d, "run.nmz")], env=env, stdout=subprocess.DEVNULL, check=True)

    def generate(length, sigints):
        """a generate on a pty, keys typed into it after 0.3 s and SIGINT sent `sigints` times: its output, the
        pty's echo flag after it, its exit status"""
        pid, fd = pty.fork()
        if pid == 0:
            os.execve(PROG, [PROG, "-m", os.path.join(d, "run.nmz"), "generate", "the", "--length", str(length),
                             "--seed", "1"], env)
        out, t0, typed, sent = b"", time.time(), False, 0
        while True:
            r, _, _ = select.select([fd], [], [], 0.05)
            # (after the generation has begun to write, not after a fixed time: a loaded machine, or a sanitizer
            # build, may take longer than that to start, and a Ctrl-C before it would end the program)
            if not typed and len(out) > 200 and time.time() - t0 > 0.3:
                os.write(fd, b"QZQZ")
                typed = True
            if typed and not sent and sigints and len(out) > 2000:
                for _ in range(sigints):  # one after the other
                    os.kill(pid, 2)
                sent = sigints
            if r:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                out += data
        _, status = os.waitpid(pid, 0)
        echo = bool(termios.tcgetattr(fd)[3] & termios.ECHO)
        os.close(fd)
        return out, echo, status

    out, echo, status = generate(60000, 0)
    check(b"QZQZ" not in out and len(out) > 60000, "keys typed during generate stay out of its text")
    check(echo and status == 0, "the echo is back when generate ends")
    out, echo, status = generate(1000000, 1)
    check(b"QZQZ" not in out and b"Stopped (Ctrl-C)" in out and echo and status == 0,
          "Ctrl-C stops generate, the echo back (status %d)" % status)
    out, echo, status = generate(1000000, 2)
    check(b"QZQZ" not in out and echo and (status == 0 or os.WIFSIGNALED(status)),
          "a second Ctrl-C ends the program, the echo back (status %d)" % status)

    # (round 6b) generate TEXT --top N in the shell: a number a line (a wrong one asked again), Ctrl-C ends the
    # choosing with the text so far and the shell goes on; 0 ends it; Ctrl-D ends it and the shell still reads
    out = run([b"load run.nmz\r", b"generate the --top 3\r", b"1\r", b"x\r", b"2\r", b"\x03", b"help\r",
               b"generate the --top 2\r", b"0\r", b"generate qu --top 2\r", b"\x04", b"help\r"], d, wait=0.8)
    check(out.count("Next (1-3, or 0 to end): ") >= 3 and "     1. " in out, "generate --top: the numbered list, asked")
    check("'x' is not one of the numbers" in out, "generate --top: a wrong number refused, asked again")
    check("Stopped (Ctrl-C)" in out and "The text (2 characters chosen):" in out,
          "generate --top: Ctrl-C ends it with the text so far")
    check(out.count(HELP_LINE) >= 2, "generate --top: the shell goes on after Ctrl-C and after Ctrl-D")
    check("The text (0 characters chosen):\r\nthe" in out, "generate --top: 0 ends it, the text printed")
    check("The text (0 characters chosen):\r\nqu" in out, "generate --top: Ctrl-D ends it, the text printed")

    # ... and a one-shot command reading the terminal: Ctrl-C ends the choosing, prints the text, exits 0
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(PROG, [PROG, "-m", os.path.join(d, "run.nmz"), "generate", "the", "--top", "2"], env)
    out, t0, step = b"", time.time(), 0
    while time.time() - t0 < 60:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:
                break
            out += data
        if step == 0 and out.count(b"Next (1-2, or 0 to end): ") == 1:
            os.write(fd, b"2\r")
            step = 1
        elif step == 1 and out.count(b"Next (1-2, or 0 to end): ") == 2:
            os.write(fd, b"\x03")
            step = 2
    for _ in range(50):  # (it ends at once; still running after 5 s more: a failure, and it is stopped)
        done_pid, status = os.waitpid(pid, os.WNOHANG)
        if done_pid:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        _, status = os.waitpid(pid, 0)
        status = -1
    os.close(fd)
    check(step == 2 and b"Stopped (Ctrl-C)" in out and b"The text (1 character chosen):" in out and status == 0,
          "generate --top in one command on a terminal: Ctrl-C ends it with the text, status 0 (step %d, status %d: %r)"
          % (step, status, out[-300:]))

print("%d failed" % fails)
sys.exit(1 if fails else 0)
