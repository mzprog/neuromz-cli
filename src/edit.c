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
 * terminal the program cannot switch, TERM=dumb) reads a plain line
 * (cli_read_line). The line is redrawn whole after each key, from its first
 * row however many rows it takes, and again when the terminal is resized
 * (the screen section below). */
#if !defined(_WIN32)
#define _XOPEN_SOURCE 700 /* termios, read */
#define _DARWIN_C_SOURCE  /* SIGWINCH on macOS, which _XOPEN_SOURCE alone hides */
#endif
#include "cli.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <errno.h>
#include <signal.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the lines kept: client.conf's history (cli_edit_history; 200 unless it says) */
static char **g_hist;
static size_t g_n_hist, g_hist_cap, g_hist_max = 200; /* (counts: they were ints, the setting cut at 2^31 - 1) */

void cli_edit_history(int64_t max) {
    g_hist_max = max <= 0 ? 0 : (uint64_t)max >= SIZE_MAX ? SIZE_MAX : (size_t)max;
    while (g_n_hist > g_hist_max) { /* (a smaller one: the oldest go) */
        free(g_hist[0]);
        memmove(g_hist, g_hist + 1, (g_n_hist - 1) * sizeof *g_hist);
        g_n_hist--;
    }
}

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

/* ----------------------------------------------------------- the screen
 *
 * The line takes as many rows of the terminal as the prompt and the text need. A redraw goes back to the first
 * of them, clears from there down, writes the prompt and the text, and puts the cursor where it belongs. Where
 * each character lands is worked out here as the terminal wraps: a character that does not fit in what is left
 * of a row starts the next one (a wide character can leave the last column empty), and a character's columns
 * are its display width (two for CJK, none for a combining mark). A resize (SIGWINCH; on Windows the console's
 * buffer-size event) reads the width again: the terminal has wrapped the drawn line at the new width, so the
 * cursor's row is worked out at the new width too. POSIX: ANSI cursor moves (cursor moves, not colours:
 * NO_COLOR does not concern them); Windows: the console's own cursor positions. */

static int g_width = 80; /* the columns of a row */
static int g_up;         /* the cursor's row below the line's first row, as drawn */
static int g_rows = 1;   /* the rows the line took when it was drawn */

/* one UTF-8 character at s (n bytes left): its code point, *len its bytes (a stray byte is one character) */
static unsigned long decode(const char *s, size_t n, size_t *len) {
    const unsigned char *u = (const unsigned char *)s;
    unsigned long c = u[0];
    size_t k, need = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (need >= n) need = 0;
    for (k = 1; k <= need; k++)
        if (!cont(u[k])) need = 0;
    if (need) c &= 0x3F >> need;
    for (k = 1; k <= need; k++) c = c << 6 | (u[k] & 0x3F);
    *len = need + 1;
    return c;
}

static int in_ranges(unsigned long c, const unsigned long (*r)[2], size_t n) {
    size_t k;
    for (k = 0; k < n; k++)
        if (c >= r[k][0] && c <= r[k][1]) return 1;
    return 0;
}

/* the columns a character takes: none for combining marks and other zero-width characters, two for East Asian
 * wide and full-width ones (Unicode's EastAsianWidth W and F: CJK, kana, Hangul, full-width forms, emoji), else
 * one */
static int char_width(unsigned long c) {
    static const unsigned long zero[][2] = {
        {0x0300, 0x036F}, {0x0483, 0x0489}, {0x0591, 0x05BD}, {0x05BF, 0x05BF}, {0x05C1, 0x05C2}, {0x05C4, 0x05C5},
        {0x05C7, 0x05C7}, {0x0610, 0x061A}, {0x064B, 0x065F}, {0x0670, 0x0670}, {0x06D6, 0x06DC}, {0x06DF, 0x06E4},
        {0x06E7, 0x06E8}, {0x06EA, 0x06ED}, {0x0E31, 0x0E31}, {0x0E34, 0x0E3A}, {0x0E47, 0x0E4E}, {0x1160, 0x11FF},
        {0x1AB0, 0x1AFF}, {0x1DC0, 0x1DFF}, {0x200B, 0x200F}, {0x202A, 0x202E}, {0x2060, 0x2064}, {0x20D0, 0x20FF},
        {0xFE00, 0xFE0F}, {0xFE20, 0xFE2F}, {0xFEFF, 0xFEFF}, {0xE0100, 0xE01EF}};
    static const unsigned long wide[][2] = {
        {0x1100, 0x115F}, {0x231A, 0x231B}, {0x2329, 0x232A}, {0x23E9, 0x23EC}, {0x25FD, 0x25FE}, {0x2614, 0x2615},
        {0x2648, 0x2653}, {0x26AA, 0x26AB}, {0x26BD, 0x26BE}, {0x26C4, 0x26C5}, {0x2705, 0x2705}, {0x270A, 0x270B},
        {0x274C, 0x274C}, {0x2753, 0x2755}, {0x2795, 0x2797}, {0x2B1B, 0x2B1C}, {0x2B50, 0x2B50}, {0x2B55, 0x2B55},
        {0x2E80, 0x303E}, {0x3041, 0x33FF}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xA000, 0xA4CF}, {0xA960, 0xA97F},
        {0xAC00, 0xD7A3}, {0xF900, 0xFAFF}, {0xFE10, 0xFE19}, {0xFE30, 0xFE6F}, {0xFF00, 0xFF60}, {0xFFE0, 0xFFE6},
        {0x1F300, 0x1F64F}, {0x1F680, 0x1F6FF}, {0x1F900, 0x1F9FF}, {0x20000, 0x2FFFD}, {0x30000, 0x3FFFD}};
    if (in_ranges(c, zero, sizeof zero / sizeof *zero)) return 0;
    return in_ranges(c, wide, sizeof wide / sizeof *wide) ? 2 : 1;
}

/* where the text's byte `at` lands: its row below the line's first row, and its column. The prompt's colour
 * codes (ESC [ ... a letter) take no columns; a full last row puts the next character on the row after. */
static void place(const char *prompt, const buf *b, size_t at, int width, int *row, int *col) {
    int r = 0, c = 0, pass;
    for (pass = 0; pass < 2; pass++) {
        const char *s = pass ? b->s : prompt;
        size_t n = pass ? at : strlen(prompt), i = 0, len;
        while (i < n) {
            int w;
            if (!pass && s[i] == '\x1b') { /* an escape sequence of the prompt's colours */
                i++;
                if (i < n && s[i] == '[')
                    for (i++; i < n && !(s[i] >= 0x40 && s[i] <= 0x7E); i++) {
                    }
                i += i < n;
                continue;
            }
            w = char_width(decode(s + i, n - i, &len));
            i += len;
            if (!w) continue;
            if (c + w > width) { /* it does not fit: the next row */
                r++;
                c = 0;
            }
            c += w;
        }
    }
    if (c >= width) {
        r++;
        c = 0;
    }
    *row = r;
    *col = c;
}

#if defined(_WIN32)
/* the console wraps at its screen buffer's width */
static int term_width(void) {
    CONSOLE_SCREEN_BUFFER_INFO in;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &in) && in.dwSize.X >= 20) return in.dwSize.X;
    return cli_term_width();
}

/* the line starts on a row of its own: below what was printed last when it did not end its row (the output of a
   command that does not end in a newline would be drawn over) */
static void fresh_row(void) {
    CONSOLE_SCREEN_BUFFER_INFO in;
    fflush(stdout);
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &in) && in.dwCursorPosition.X != 0)
        fputs("\r\n", stdout);
}

/* to the start of the line's first row, the rows it took cleared */
static void screen_home(void) {
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    CONSOLE_SCREEN_BUFFER_INFO in;
    COORD at;
    DWORD n, done;
    int rows = g_rows + 1;
    fflush(stdout);
    if (!GetConsoleScreenBufferInfo(out, &in)) {
        fputs("\r", stdout);
        return;
    }
    at.X = 0;
    at.Y = (SHORT)(in.dwCursorPosition.Y >= g_up ? in.dwCursorPosition.Y - g_up : 0);
    if (at.Y + rows > in.dwSize.Y) rows = in.dwSize.Y - at.Y;
    n = (DWORD)in.dwSize.X * (DWORD)(rows > 0 ? rows : 1);
    FillConsoleOutputCharacterW(out, L' ', n, at, &done);
    FillConsoleOutputAttribute(out, in.wAttributes, n, at, &done);
    SetConsoleCursorPosition(out, at);
}

/* the cursor from the line's end (er, ec) to (cr, cc); the console may wait at the edge of a full last row */
static void screen_cursor(int er, int ec, int cr, int cc) {
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    CONSOLE_SCREEN_BUFFER_INFO in;
    COORD at;
    int y0;
    fflush(stdout);
    if (!GetConsoleScreenBufferInfo(out, &in)) return;
    y0 = in.dwCursorPosition.Y - er;
    if (ec == 0 && er > 0 && in.dwCursorPosition.X != 0) y0++; /* still at the edge of the full row */
    at.X = (SHORT)cc;
    at.Y = (SHORT)(y0 + cr);
    SetConsoleCursorPosition(out, at);
}
#else
static int term_width(void) { return cli_term_width(); }

/* the line starts on a row of its own (see the Windows version): a row's width of spaces, then a carriage return.
   From the start of a row they fill it, the terminal waits at its edge and the return goes back to its start; from
   anywhere else they run onto the next row, whose start the return reaches. */
static void fresh_row(void) {
    int i;
    for (i = 0; i < g_width; i++) fputc(' ', stdout);
    fputc('\r', stdout);
}

static void screen_home(void) {
    if (g_up > 0) printf("\x1b[%dA", g_up);
    fputs("\r\x1b[J", stdout);
}

static void screen_cursor(int er, int ec, int cr, int cc) {
    if (ec == 0 && er > 0) fputs("\r\n", stdout); /* a full last row: the terminal waits at its edge */
    if (er > cr) printf("\x1b[%dA", er - cr);
    fputs("\r", stdout);
    if (cc > 0) printf("\x1b[%dC", cc);
}
#endif

/* the line again, from its first row */
static void redraw(const char *prompt, const buf *b) {
    int er, ec, cr, cc;
    place(prompt, b, b->len, g_width, &er, &ec);
    place(prompt, b, b->cur, g_width, &cr, &cc);
    screen_home();
    fputs(prompt, stdout);
    fwrite(b->s, 1, b->len, stdout);
    if (cr != er || cc != ec || ec == 0) screen_cursor(er, ec, cr, cc); /* else the cursor is where it belongs */
    g_up = cr;
    g_rows = er + 1;
    fflush(stdout);
}

/* the terminal's width again: the drawn line has been wrapped at the new width, the cursor with it */
static void resized(const char *prompt, const buf *b) {
    int col, end;
    g_width = term_width();
    place(prompt, b, b->cur, g_width, &g_up, &col);
    place(prompt, b, b->len, g_width, &end, &col);
    g_rows = end + 1;
}

/* below the line: the cursor to its end, then a new row (what is printed next starts there) */
static void leave_line(const char *prompt, const buf *b) {
    int er, ec;
    buf end = *b;
    end.cur = end.len;
    redraw(prompt, &end);
    place(prompt, b, b->len, g_width, &er, &ec);
    fputs(ec == 0 && er > 0 ? "\r" : "\r\n", stdout); /* a full last row put the cursor on a new row already */
    g_up = 0;
    g_rows = 1;
    fflush(stdout);
}

static void set_line(buf *b, const char *s) {
    size_t n = strlen(s);
    if (grow(b, n)) return;
    memcpy(b->s, s, n + 1);
    b->len = b->cur = n;
}

/* ------------------------------------------------------------ completion */

/* the word the cursor ends: from the last unquoted, unescaped space before it (a quote opens a word) */
static size_t word_start(const buf *b, int *quoted) {
    size_t i, start = 0;
    char q = 0;
    for (i = 0; i < b->cur; i++) {
        char c = b->s[i];
        if (c == '\\' && q != '\'' && i + 1 < b->cur) { /* an escaped character (`help quoting`) */
            i++;
        } else if (q) {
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
    char *word = malloc(wl + 1), *pat, **m = NULL, sep = '/'; /* (whole: they were pat[2048] and hbuf[1024]) */
    char *h = cli_home_dir(); /* HOME; on Windows USERPROFILE */
    size_t pn;
    if (!word) {
        free(h);
        return;
    }
    memcpy(word, b->s + ws, wl);
    word[wl] = '\0';
#if defined(_WIN32)
    if (strchr(word, '\\') && !strchr(word, '/')) sep = '\\'; /* a folder completed the way the word writes them */
#endif
    pn = wl + (h ? strlen(h) : 0) + 2;
    if (!(pat = malloc(pn))) {
        free(word);
        free(h);
        return;
    }
    if (word[0] == '~' && (is_sep(word[1]) || !word[1]) && h) { /* ~/x: the shell's own (cli_expand_home) */
        snprintf(pat, pn, "%s%s*", h, word + 1);
        home = 1;
    } else {
        snprintf(pat, pn, "%s*", word);
    }
    if (strpbrk(word, "*?[") || cli_glob_all(pat, &m, &n) || n == 0) {
        fputs("\a", stdout); /* nothing to add */
        fflush(stdout);
        free(word);
        free(pat);
        free(h);
        return;
    }
    free(pat);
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
            leave_line(prompt, b);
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
    free(h);
    redraw(prompt, b);
}

static void remember(const char *line) {
    char *s;
    if (!line[0] || g_hist_max == 0 || (g_n_hist && !strcmp(g_hist[g_n_hist - 1], line))) return;
    if (g_n_hist >= g_hist_max) {
        free(g_hist[0]);
        memmove(g_hist, g_hist + 1, (g_n_hist - 1) * sizeof *g_hist);
        g_n_hist--;
    }
    if (g_n_hist == g_hist_cap) { /* (grown as lines come, up to g_hist_max; the memory the only bound) */
        size_t cap = g_hist_cap ? (g_hist_cap <= SIZE_MAX / 2 / sizeof *g_hist ? g_hist_cap * 2 : 0) : 16;
        char **p = cap > g_hist_cap ? realloc(g_hist, cap * sizeof *p) : NULL;
        if (!p) return;
        g_hist = p;
        g_hist_cap = cap;
    }
    if ((s = cli_strdup(line)) != NULL) g_hist[g_n_hist++] = s;
}

/* ------------------------------------------------------------- the keys */

enum {
    K_NONE, K_CHAR, K_ENTER, K_EOF, K_TAB, K_BS, K_DEL, K_LEFT, K_RIGHT, K_HOME, K_END, K_UP, K_DOWN, K_KILL, K_CUT,
    K_RESIZE /* the terminal's size changed */
};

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
    if (!SetConsoleMode(g_in, (g_old_mode & ~(DWORD)(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)) | ENABLE_PROCESSED_INPUT |
                                  ENABLE_WINDOW_INPUT)) /* a resize comes as an event */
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
        if (rec.EventType == WINDOW_BUFFER_SIZE_EVENT) {
            out->k = K_RESIZE;
            return 0;
        }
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
static struct sigaction g_old_winch;
static sigset_t g_old_mask, g_wait_mask; /* SIGWINCH is held back except while waiting for a key */
static volatile sig_atomic_t g_winch;   /* SIGWINCH came: the terminal's size changed */

static void on_winch(int sig) {
    (void)sig;
    g_winch = 1;
}

static int raw_on(void) {
    struct termios t;
    struct sigaction sa;
    sigset_t block;
    if (tcgetattr(STDIN_FILENO, &g_old)) return -1;
    t = g_old;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO); /* ISIG stays: Ctrl-C ends the program as before */
    t.c_iflag &= ~(tcflag_t)(ICRNL | IXON);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &t)) return -1;
    /* SIGWINCH: delivered only inside pselect's wait for a key, so a resize is never missed between the
     * check of g_winch and the wait */
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_winch;
    sigemptyset(&sa.sa_mask);
    g_winch = 0;
    sigemptyset(&block);
    sigaddset(&block, SIGWINCH);
    sigprocmask(SIG_BLOCK, &block, &g_old_mask);
    g_wait_mask = g_old_mask;
    sigdelset(&g_wait_mask, SIGWINCH);
    sigaction(SIGWINCH, &sa, &g_old_winch);
    return 0;
}

static void raw_off(void) {
    sigaction(SIGWINCH, &g_old_winch, NULL);
    sigprocmask(SIG_SETMASK, &g_old_mask, NULL);
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_old);
}

/* a byte of input; -1 at its end; -2 when the terminal was resized before a key began (first: a key's first
 * byte; within a key the resize waits for the next one) */
static int byte(int first) {
    unsigned char c;
    ssize_t r;
    while (first) { /* wait for input or a resize */
        fd_set in;
        if (g_winch) {
            g_winch = 0;
            return -2;
        }
        FD_ZERO(&in);
        FD_SET(STDIN_FILENO, &in);
        if (pselect(STDIN_FILENO + 1, &in, NULL, NULL, NULL, &g_wait_mask) >= 0) break;
        if (errno != EINTR) return -1;
    }
    do r = read(STDIN_FILENO, &c, 1);
    while (r < 0 && errno == EINTR);
    return r == 1 ? c : -1;
}

static int read_key(key *out) {
    int c = byte(1);
    out->k = K_NONE;
    out->n = 0;
    if (c == -2) {
        out->k = K_RESIZE;
        return 0;
    }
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
        int a = byte(0), b2;
        if (a != '[' && a != 'O') return 0;
        b2 = byte(0);
        if (b2 >= '0' && b2 <= '9') {
            int t = byte(0);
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
            int d = byte(0);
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
    size_t hist = g_n_hist;
    int tabs = 0;
    char *saved = NULL; /* the line being typed, while Up shows older ones */
    const char *term = getenv("TERM");
    memset(&b, 0, sizeof b);
    if ((term && !strcmp(term, "dumb")) || raw_on()) { /* a terminal that cannot move its cursor: a plain line */
        fputs(prompt, stdout);
        fflush(stdout);
        return cli_read_line(stdin);
    }
    if (grow(&b, 0)) {
        raw_off();
        return NULL;
    }
    b.s[0] = '\0';
    g_width = term_width();
    g_up = 0;
    g_rows = 1;
    fresh_row();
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
            leave_line(prompt, &b); /* below the whole line, however many rows it took */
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
        case K_RESIZE: resized(prompt, &b); break;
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
