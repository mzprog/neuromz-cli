/* edit.c — the shell's line editor on a terminal: no library of
 * anyone's, a few keys done well.
 *
 *   Tab            completes the word before the cursor as a file name
 *                  (one match: all of it, then "/" for a folder or a space;
 *                  several: their common start, and a second Tab lists them)
 *   Left, Right    move; Home / End (and Ctrl-A / Ctrl-E) to the ends
 *   Backspace, Delete, Ctrl-U (clear the line), Ctrl-K (cut to the end)
 *   Up, Down       the lines typed before (the last 200 of this session)
 *   Enter          the line; Ctrl-D on an empty line: end of input
 *   Ctrl-C         stays what it was: it ends the program
 *
 * POSIX: the terminal in raw mode (no echo, byte by byte) while a line is
 * read, then put back. Windows: the console's key events (ReadConsoleInputW),
 * characters as UTF-16, turned into UTF-8. Anything else (a pipe, a file, a
 * terminal the program cannot switch) reads a plain line (cli_read_line).
 * The line is redrawn whole after each key: "\r", the prompt, the text,
 * spaces over a longer line's rest, and backspaces back to the cursor. */
#if !defined(_WIN32)
#define _XOPEN_SOURCE 700 /* termios, read */
#endif
#include "cli.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <termios.h>
#include <unistd.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIST_MAX 200

static char *g_hist[HIST_MAX];
static int g_n_hist;

typedef struct {
    char *s;
    size_t len, cap, cur; /* bytes; cur is a byte offset at a character's start */
} buf;

static int grow(buf *b, size_t need) {
    char *p;
    size_t c = b->cap ? b->cap : 64;
    if (need + 1 <= b->cap) return 0;
    while (c < need + 1) c *= 2;
    if (!(p = realloc(b->s, c))) return -1;
    b->s = p;
    b->cap = c;
    return 0;
}

static int insert(buf *b, const char *t, size_t n) {
    if (grow(b, b->len + n)) return -1;
    memmove(b->s + b->cur + n, b->s + b->cur, b->len - b->cur + 1);
    memcpy(b->s + b->cur, t, n);
    b->len += n;
    b->cur += n;
    return 0;
}

static int cont(unsigned char c) { return (c & 0xC0) == 0x80; } /* a UTF-8 continuation byte */

static size_t prev_char(const buf *b, size_t i) {
    if (i == 0) return 0;
    i--;
    while (i > 0 && cont((unsigned char)b->s[i])) i--;
    return i;
}

static size_t next_char(const buf *b, size_t i) {
    if (i >= b->len) return b->len;
    i++;
    while (i < b->len && cont((unsigned char)b->s[i])) i++;
    return i;
}

static size_t chars(const char *s, size_t n) { /* columns, one per character */
    size_t k, c = 0;
    for (k = 0; k < n; k++) c += !cont((unsigned char)s[k]);
    return c;
}

static size_t g_drawn; /* characters of the line on the screen now */

/* the line again: "\r", the prompt, the text, spaces over what a longer line left, and backspaces to the
 * cursor (no escape sequences: NO_COLOR and plain terminals get none) */
static void redraw(const char *prompt, const buf *b) {
    size_t now = chars(b->s, b->len), back = chars(b->s + b->cur, b->len - b->cur), pad = g_drawn > now ? g_drawn - now : 0,
           k;
    fputs("\r", stdout);
    fputs(prompt, stdout);
    fwrite(b->s, 1, b->len, stdout);
    for (k = 0; k < pad; k++) fputc(' ', stdout);
    for (k = 0; k < pad + back; k++) fputc('\b', stdout);
    g_drawn = now;
    fflush(stdout);
}

static void set_line(buf *b, const char *s) {
    size_t n = strlen(s);
    if (grow(b, n)) return;
    memcpy(b->s, s, n + 1);
    b->len = b->cur = n;
}

/* ------------------------------------------------------------ completion */

/* the word the cursor ends: from the last unquoted space before it (a quote opens a word) */
static size_t word_start(const buf *b, int *quoted) {
    size_t i, start = 0;
    char q = 0;
    for (i = 0; i < b->cur; i++) {
        char c = b->s[i];
        if (q) {
            if (c == q) q = 0;
        } else if (c == '"' || c == '\'') {
            q = c;
            start = i + 1;
        } else if (c == ' ' || c == '\t') {
            start = i + 1;
        }
    }
    *quoted = q != 0;
    return start;
}

static int is_dir(const char *path) { return cli_is_dir(path); }

/* a path separator: '/', and on Windows '\\' too */
static int is_sep(char c) {
#if defined(_WIN32)
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

/* Tab: complete; *listed tells a second Tab to print the matches */
static void complete(const char *prompt, buf *b, int second) {
    int quoted, n = 0, i, home = 0;
    size_t ws = word_start(b, &quoted), wl = b->cur - ws, common;
    char *word = malloc(wl + 1), pat[2048], **m = NULL, hbuf[1024], sep = '/';
    const char *h = cli_home_dir(hbuf, sizeof hbuf) == 0 ? hbuf : NULL; /* HOME; on Windows USERPROFILE */
    if (!word) return;
    memcpy(word, b->s + ws, wl);
    word[wl] = '\0';
#if defined(_WIN32)
    if (strchr(word, '\\') && !strchr(word, '/')) sep = '\\'; /* a folder completed the way the word writes them */
#endif
    if (word[0] == '~' && (is_sep(word[1]) || !word[1]) && h) { /* ~/x: the shell's own (cli_expand_home) */
        snprintf(pat, sizeof pat, "%s%s*", h, word + 1);
        home = 1;
    } else {
        snprintf(pat, sizeof pat, "%s*", word);
    }
    if (strpbrk(word, "*?[") || cli_glob_all(pat, &m, &n) || n == 0) {
        fputs("\a", stdout); /* nothing to add */
        fflush(stdout);
        free(word);
        return;
    }
    common = strlen(m[0]); /* the matches' common start */
    for (i = 1; i < n; i++) {
        size_t k = 0;
        while (k < common && m[i][k] == m[0][k]) k++;
        common = k;
    }
    {
        size_t have = home ? strlen(h) + wl - 1 : wl; /* what the word already says, in the matches' terms */
        if (common > have) {
            insert(b, m[0] + have, common - have);
            if (n == 1) {
                if (is_dir(m[0])) insert(b, &sep, 1);
                else if (!quoted) insert(b, " ", 1);
            }
        } else if (n == 1) {
            if (is_dir(m[0]) && (!wl || !is_sep(word[wl - 1]))) insert(b, &sep, 1);
            else if (!quoted && !is_dir(m[0])) insert(b, " ", 1);
        } else if (second) { /* the choices, under the line, then the line again */
            fputs("\r\n", stdout);
            g_drawn = 0; /* a new line: nothing of the old one under the cursor */
            for (i = 0; i < n && i < 100; i++) {
                const char *base = NULL, *c;
                for (c = m[i]; *c; c++)
                    if (is_sep(*c) && c[1]) base = c;
                printf("%s%s", i ? "  " : "", base ? base + 1 : m[i]);
            }
            if (n > 100) printf("  ... (%d in all)", n);
            fputs("\r\n", stdout);
        } else {
            fputs("\a", stdout);
        }
    }
    for (i = 0; i < n; i++) free(m[i]);
    free(m);
    free(word);
    redraw(prompt, b);
}

static void remember(const char *line) {
    if (!line[0] || (g_n_hist && !strcmp(g_hist[g_n_hist - 1], line))) return;
    if (g_n_hist == HIST_MAX) {
        free(g_hist[0]);
        memmove(g_hist, g_hist + 1, (HIST_MAX - 1) * sizeof *g_hist);
        g_n_hist--;
    }
    g_hist[g_n_hist++] = cli_strdup(line);
}

/* ------------------------------------------------------------- the keys */

enum { K_NONE, K_CHAR, K_ENTER, K_EOF, K_TAB, K_BS, K_DEL, K_LEFT, K_RIGHT, K_HOME, K_END, K_UP, K_DOWN, K_KILL, K_CUT };

typedef struct {
    int k;
    char ch[8]; /* K_CHAR: one character, UTF-8 */
    size_t n;
} key;

#if defined(_WIN32)

static HANDLE g_in;
static DWORD g_old_mode;

static int raw_on(void) {
    g_in = GetStdHandle(STD_INPUT_HANDLE);
    if (g_in == INVALID_HANDLE_VALUE || !GetConsoleMode(g_in, &g_old_mode)) return -1;
    if (!SetConsoleMode(g_in, (g_old_mode & ~(DWORD)(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)) | ENABLE_PROCESSED_INPUT))
        return -1;
    return 0;
}

static void raw_off(void) { SetConsoleMode(g_in, g_old_mode); }

static int read_key(key *out) {
    static WCHAR high; /* the first half of a surrogate pair */
    for (;;) {
        INPUT_RECORD rec;
        DWORD got = 0;
        KEY_EVENT_RECORD *ke;
        if (!ReadConsoleInputW(g_in, &rec, 1, &got) || !got) return -1;
        if (rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) continue;
        ke = &rec.Event.KeyEvent;
        out->k = K_NONE;
        switch (ke->wVirtualKeyCode) {
        case VK_LEFT: out->k = K_LEFT; return 0;
        case VK_RIGHT: out->k = K_RIGHT; return 0;
        case VK_UP: out->k = K_UP; return 0;
        case VK_DOWN: out->k = K_DOWN; return 0;
        case VK_HOME: out->k = K_HOME; return 0;
        case VK_END: out->k = K_END; return 0;
        case VK_DELETE: out->k = K_DEL; return 0;
        default: break;
        }
        {
            WCHAR c = ke->uChar.UnicodeChar;
            unsigned long cp;
            if (!c) continue;
            if (c == L'\r' || c == L'\n') { out->k = K_ENTER; return 0; }
            if (c == L'\t') { out->k = K_TAB; return 0; }
            if (c == 8) { out->k = K_BS; return 0; }
            if (c == 4 || c == 26) { out->k = K_EOF; return 0; } /* Ctrl-D, Ctrl-Z */
            if (c == 1) { out->k = K_HOME; return 0; }
            if (c == 5) { out->k = K_END; return 0; }
            if (c == 21) { out->k = K_KILL; return 0; }
            if (c == 11) { out->k = K_CUT; return 0; }
            if (c < 32) continue;
            if (c >= 0xD800 && c < 0xDC00) { high = c; continue; }
            if (c >= 0xDC00 && c < 0xE000) {
                if (!high) continue;
                cp = 0x10000 + (((unsigned long)high - 0xD800) << 10) + (c - 0xDC00);
                high = 0;
            } else {
                cp = c;
            }
            out->k = K_CHAR;
            if (cp < 0x80) { out->ch[0] = (char)cp; out->n = 1; }
            else if (cp < 0x800) { out->ch[0] = (char)(0xC0 | cp >> 6); out->ch[1] = (char)(0x80 | (cp & 0x3F)); out->n = 2; }
            else if (cp < 0x10000) {
                out->ch[0] = (char)(0xE0 | cp >> 12);
                out->ch[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out->ch[2] = (char)(0x80 | (cp & 0x3F));
                out->n = 3;
            } else {
                out->ch[0] = (char)(0xF0 | cp >> 18);
                out->ch[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
                out->ch[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out->ch[3] = (char)(0x80 | (cp & 0x3F));
                out->n = 4;
            }
            return 0;
        }
    }
}

#else

static struct termios g_old;

static int raw_on(void) {
    struct termios t;
    if (tcgetattr(STDIN_FILENO, &g_old)) return -1;
    t = g_old;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO); /* ISIG stays: Ctrl-C ends the program as before */
    t.c_iflag &= ~(tcflag_t)(ICRNL | IXON);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    return tcsetattr(STDIN_FILENO, TCSAFLUSH, &t) ? -1 : 0;
}

static void raw_off(void) { tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_old); }

static int byte(void) {
    unsigned char c;
    ssize_t r = read(STDIN_FILENO, &c, 1);
    return r == 1 ? c : -1;
}

static int read_key(key *out) {
    int c = byte();
    out->k = K_NONE;
    out->n = 0;
    if (c < 0) return -1;
    if (c == '\r' || c == '\n') out->k = K_ENTER;
    else if (c == '\t') out->k = K_TAB;
    else if (c == 127 || c == 8) out->k = K_BS;
    else if (c == 4) out->k = K_EOF;
    else if (c == 1) out->k = K_HOME;
    else if (c == 5) out->k = K_END;
    else if (c == 21) out->k = K_KILL;
    else if (c == 11) out->k = K_CUT;
    else if (c == 2) out->k = K_LEFT; /* Ctrl-B, Ctrl-F, Ctrl-P, Ctrl-N */
    else if (c == 6) out->k = K_RIGHT;
    else if (c == 16) out->k = K_UP;
    else if (c == 14) out->k = K_DOWN;
    else if (c == 27) { /* ESC [ X, ESC [ N ~, ESC O X */
        int a = byte(), b2;
        if (a != '[' && a != 'O') return 0;
        b2 = byte();
        if (b2 >= '0' && b2 <= '9') {
            int t = byte();
            if (t != '~') return 0;
            if (b2 == '1' || b2 == '7') out->k = K_HOME;
            else if (b2 == '4' || b2 == '8') out->k = K_END;
            else if (b2 == '3') out->k = K_DEL;
            return 0;
        }
        if (b2 == 'A') out->k = K_UP;
        else if (b2 == 'B') out->k = K_DOWN;
        else if (b2 == 'C') out->k = K_RIGHT;
        else if (b2 == 'D') out->k = K_LEFT;
        else if (b2 == 'H') out->k = K_HOME;
        else if (b2 == 'F') out->k = K_END;
    } else if (c >= 32) { /* a character: its UTF-8 bytes */
        int need = c < 0x80 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0, k;
        out->ch[0] = (char)c;
        out->n = 1;
        for (k = 0; k < need; k++) {
            int d = byte();
            if (d < 0) break;
            out->ch[out->n++] = (char)d;
        }
        out->k = K_CHAR;
    }
    return 0;
}

#endif

/* a line from the terminal with the keys above; NULL at the end of input. The prompt is printed by it. */
char *cli_edit_line(const char *prompt) {
    buf b;
    key k;
    int hist = g_n_hist, tabs = 0;
    char *saved = NULL; /* the line being typed, while Up shows older ones */
    memset(&b, 0, sizeof b);
    if (raw_on()) {
        fputs(prompt, stdout);
        fflush(stdout);
        return cli_read_line(stdin);
    }
    if (grow(&b, 0)) {
        raw_off();
        return NULL;
    }
    b.s[0] = '\0';
    g_drawn = 0;
    redraw(prompt, &b);
    for (;;) {
        if (read_key(&k)) { /* the input ended */
            raw_off();
            free(b.s);
            free(saved);
            return NULL;
        }
        tabs = k.k == K_TAB ? tabs + 1 : 0;
        switch (k.k) {
        case K_ENTER:
            fputs("\r\n", stdout);
            fflush(stdout);
            raw_off();
            remember(b.s);
            free(saved);
            return b.s;
        case K_EOF:
            if (b.len == 0) {
                raw_off();
                free(b.s);
                free(saved);
                return NULL;
            }
            if (b.cur < b.len) { /* like Delete */
                size_t e = next_char(&b, b.cur);
                memmove(b.s + b.cur, b.s + e, b.len - e + 1);
                b.len -= e - b.cur;
            }
            break;
        case K_CHAR: insert(&b, k.ch, k.n); break;
        case K_TAB: complete(prompt, &b, tabs >= 2); continue;
        case K_BS:
            if (b.cur > 0) {
                size_t p = prev_char(&b, b.cur);
                memmove(b.s + p, b.s + b.cur, b.len - b.cur + 1);
                b.len -= b.cur - p;
                b.cur = p;
            }
            break;
        case K_DEL:
            if (b.cur < b.len) {
                size_t e = next_char(&b, b.cur);
                memmove(b.s + b.cur, b.s + e, b.len - e + 1);
                b.len -= e - b.cur;
            }
            break;
        case K_LEFT: b.cur = prev_char(&b, b.cur); break;
        case K_RIGHT: b.cur = next_char(&b, b.cur); break;
        case K_HOME: b.cur = 0; break;
        case K_END: b.cur = b.len; break;
        case K_KILL:
            b.len = b.cur = 0;
            b.s[0] = '\0';
            break;
        case K_CUT:
            b.len = b.cur;
            b.s[b.len] = '\0';
            break;
        case K_UP:
            if (hist > 0) {
                if (hist == g_n_hist) {
                    free(saved);
                    saved = cli_strdup(b.s);
                }
                set_line(&b, g_hist[--hist]);
            }
            break;
        case K_DOWN:
            if (hist < g_n_hist) {
                hist++;
                set_line(&b, hist == g_n_hist ? (saved ? saved : "") : g_hist[hist]);
            }
            break;
        default: continue;
        }
        redraw(prompt, &b);
    }
}
