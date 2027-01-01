/* term.c — what the `neuromz` program needs from the terminal and the operating system itself (the commands'
 * own needs are neuromz-client's platform.c):
 *
 *   terminal detection   isatty (POSIX)           _isatty (Windows CRT)
 *   terminal width       ioctl(TIOCGWINSZ)        GetConsoleScreenBufferInfo
 *   UTF-8 console        (the terminal's own)     SetConsoleOutputCP(CP_UTF8)
 *   UTF-8 argv           (already UTF-8)          GetCommandLineW → UTF-8
 *   a password           termios, no echo         _getwch
 *   no echo of keys      termios ~ECHO            SetConsoleMode ~ENABLE_ECHO_INPUT
 *   Ctrl-C               sigaction                signal
 *   `! CMD`              system (sh -c)           _wsystem (cmd.exe /c) on the UTF-16 line
 *
 * Anything else is the C standard library. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <shellapi.h>
#include <signal.h>
#include <sys/stat.h>
#elif defined(__unix__) || defined(__APPLE__)
#define _XOPEN_SOURCE 700 /* realpath */
#define _DARWIN_C_SOURCE /* TIOCGWINSZ on macOS */
#include <glob.h>
#include <limits.h>
#include <errno.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <signal.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#define NMZ_POSIX 1
#endif

#include "cli.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
/* UTF-8 → UTF-16 (malloc'd), NULL on failure */
static wchar_t *widen(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w;
    if (n <= 0 || !(w = malloc((size_t)n * sizeof *w))) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}

static char *narrow(const wchar_t *w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *s;
    if (n <= 0 || !(s = malloc((size_t)n))) return NULL;
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}
#endif

double cli_now(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    if (QueryPerformanceFrequency(&f) && QueryPerformanceCounter(&c)) return (double)c.QuadPart / (double)f.QuadPart;
#elif defined(NMZ_POSIX)
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) == 0) return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#endif
    return (double)clock() / CLOCKS_PER_SEC;
}

int cli_stdout_is_tty(void) {
#if defined(_WIN32)
    return _isatty(_fileno(stdout));
#elif defined(NMZ_POSIX)
    return isatty(STDOUT_FILENO);
#else
    return 0;
#endif
}

int cli_stdin_is_tty(void) {
#if defined(_WIN32)
    return _isatty(_fileno(stdin));
#elif defined(NMZ_POSIX)
    return isatty(STDIN_FILENO);
#else
    return 0;
#endif
}

int cli_term_width(void) {
    int w = 0;
#if defined(_WIN32)
    CONSOLE_SCREEN_BUFFER_INFO info;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
        w = info.srWindow.Right - info.srWindow.Left + 1;
#elif defined(NMZ_POSIX) && defined(TIOCGWINSZ)
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) w = ws.ws_col;
#endif
    if (w <= 0) {
        const char *c = getenv("COLUMNS");
        w = c ? atoi(c) : 0;
    }
    return w >= 20 ? w : 80; /* (any width a terminal has: it was at most 1000) */
}

#if defined(_WIN32)
static int g_vt; /* the console takes ANSI escape sequences (VT processing on) */
#endif

#if defined(_WIN32) && !defined(ENABLE_VIRTUAL_TERMINAL_PROCESSING)
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004 /* older SDK and MinGW headers */
#endif

/* colours on stdout: a terminal, NO_COLOR not set (no-color.org), not TERM=dumb; on Windows the console
 * must take escape sequences (Windows 10 1511 and later, turned on in cli_console_init) */
int cli_colour(void) {
    const char *nc = getenv("NO_COLOR"), *term = getenv("TERM");
    if (!cli_stdout_is_tty() || (nc && *nc)) return 0;
#if defined(_WIN32)
    (void)term;
    return g_vt;
#else
    return !(term && !strcmp(term, "dumb"));
#endif
}

/* the home folder: HOME, on Windows USERPROFILE (UTF-8), malloc'd; NULL = not set */
char *cli_home_dir(void) {
#if defined(_WIN32)
    return cli_env_utf8("USERPROFILE");
#else
    return cli_env_utf8("HOME");
#endif
}

void cli_console_init(int *argc, char ***argv) {
#if defined(_WIN32)
    /* The console shows UTF-8 bytes as characters (Arabic, Greek, box
     * drawing) and the program receives its arguments as UTF-8, like on
     * every other system. Font support for Arabic is up to the console. */
    int n = 0, i;
    LPWSTR *wargv;
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    wargv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (wargv && n == *argc) {
        char **u = calloc((size_t)n + 1, sizeof *u); /* kept for the life of the program */
        for (i = 0; u && i < n; i++)
            if (!(u[i] = narrow(wargv[i]))) u[i] = (*argv)[i];
        if (u) *argv = u;
    }
    if (wargv) LocalFree(wargv);
    { /* ANSI colours for the shell's prompt: VT processing on this console, when it has it */
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode))
            g_vt = (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) ||
                   SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
    }
#else
    (void)argc;
    (void)argv;
#endif
}

/* SIGINT's handler (NULL: the default), kept across deliveries: POSIX sigaction (ISO C's signal() may reset it
 * to the default when it fires, so a second Ctrl-C right after the first would end the program); Windows:
 * signal(), and the handler installs itself again */
void cli_on_sigint(void (*fn)(int)) {
#if defined(NMZ_POSIX)
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = fn ? fn : SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGINT, &sa, NULL);
#else
    signal(SIGINT, fn ? fn : SIG_DFL);
#endif
}


/* (round 6b) the same, and a read that waits for the terminal is broken off by Ctrl-C (POSIX: no SA_RESTART, so
 * the read returns EINTR and the line read so far, or none, comes back): while the program waits for a choice */
void cli_on_sigint_breaking(void (*fn)(int)) {
#if defined(NMZ_POSIX)
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = fn ? fn : SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
#else
    signal(SIGINT, fn ? fn : SIG_DFL);
#endif
}

/* (round 6b) wait until the terminal has a line to read, or *stop is set (Ctrl-C): 1 a line, 0 stopped. A Ctrl-C
 * just before the read began would not break it off (the signal came first): so the read waits here, looking at
 * the flag every tenth of a second. A terminal (canonical mode) gives a line per read, so stdio holds nothing of
 * the next one when a line begins. Windows: 1 (the read itself; its console ends a read at Ctrl-C) */
int cli_wait_line(volatile sig_atomic_t *stop) {
#if defined(NMZ_POSIX)
    for (;;) {
        struct pollfd p;
        int r;
        if (*stop) return 0;
        p.fd = 0;
        p.events = POLLIN;
        p.revents = 0;
        r = poll(&p, 1, 100);
        if (*stop) return 0;
        if (r > 0) return 1; /* (a line, the input's end or an error: the read tells which) */
        if (r < 0 && errno != EINTR) return 1;
    }
#else
    (void)stop;
    return 1;
#endif
}

/* the echo turned off by cli_echo(0), and the terminal's settings to put back */
static volatile sig_atomic_t g_echo_off;
#if defined(_WIN32)
static DWORD g_echo_mode;
#elif defined(NMZ_POSIX)
static struct termios g_echo_tio;
#endif

void cli_echo(int on) {
    if (!on && !g_echo_off) {
#if defined(_WIN32)
        HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
        if (_isatty(_fileno(stdin)) && GetConsoleMode(in, &g_echo_mode) &&
            SetConsoleMode(in, g_echo_mode & ~(DWORD)ENABLE_ECHO_INPUT))
            g_echo_off = 1;
#elif defined(NMZ_POSIX)
        struct termios quiet;
        if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &g_echo_tio) == 0) {
            quiet = g_echo_tio;
            quiet.c_lflag &= ~(tcflag_t)ECHO;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &quiet) == 0) g_echo_off = 1; /* (what was typed stays to be read) */
        }
#endif
    } else if (on) {
        cli_echo_back();
    }
}

void cli_echo_back(void) {
    if (!g_echo_off) return;
#if defined(_WIN32)
    SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), g_echo_mode);
#elif defined(NMZ_POSIX)
    tcsetattr(STDIN_FILENO, TCSANOW, &g_echo_tio); /* (async-signal-safe) */
#endif
    g_echo_off = 0;
}

int cli_is_dir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
#endif
}

/* a line of stdin, whole, for a secret: what it grows out of is wiped first; malloc'd, without its newline (and a CR
 * before it); NULL at EOF or without memory */
static char *secret_line(void) {
    size_t len = 0, cap = 128;
    char *s = malloc(cap);
    int c;
    if (!s) return NULL;
    while ((c = fgetc(stdin)) != EOF && c != '\n') {
        if (len + 1 >= cap) {
            char *p = cap <= ((size_t)-1) / 2 ? malloc(cap * 2) : NULL;
            if (!p) {
                memset(s, 0, cap);
                free(s);
                while (c != EOF && c != '\n') c = fgetc(stdin); /* (the rest of the line is not left for the next read) */
                return NULL;
            }
            memcpy(p, s, len);
            memset(s, 0, cap);
            free(s);
            s = p;
            cap *= 2;
        }
        s[len++] = (char)c;
    }
    if (c == EOF && len == 0) {
        free(s);
        return NULL;
    }
    while (len && (s[len - 1] == '\r')) s[--len] = '\0';
    s[len] = '\0';
    return s;
}

/* a password, whole: from the terminal without echo (prompt on stderr), else a line of stdin; malloc'd (the caller
 * wipes and frees it), NULL = none */
char *cli_read_password(const char *prompt) {
    char *out;
#if defined(_WIN32)
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    int tty = _isatty(_fileno(stdin)) && GetConsoleMode(in, &mode);
    if (tty) {
        fprintf(stderr, "%s", prompt);
        SetConsoleMode(in, mode & ~(DWORD)ENABLE_ECHO_INPUT);
    }
    out = secret_line();
    if (tty) {
        SetConsoleMode(in, mode);
        fprintf(stderr, "\n");
    }
#elif defined(NMZ_POSIX)
    struct termios old, quiet;
    int tty = isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &old) == 0;
    if (tty) {
        fprintf(stderr, "%s", prompt);
        quiet = old;
        quiet.c_lflag &= ~(tcflag_t)ECHO;
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &quiet);
    }
    out = secret_line();
    if (tty) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &old);
        fprintf(stderr, "\n");
    }
#else
    fprintf(stderr, "%s", prompt);
    out = secret_line();
#endif
    return out;
}

char *cli_env_utf8(const char *name) {
#if defined(_WIN32)
    /* getenv gives the ANSI code page's bytes (1256, 1252, ...): a password's UTF-8 is in the wide value */
    wchar_t *wn = widen(name), *wv = wn ? _wgetenv(wn) : NULL;
    int k = wv && *wv ? WideCharToMultiByte(CP_UTF8, 0, wv, -1, NULL, 0, NULL, NULL) : 0; /* (its size first) */
    char *out = k > 1 ? malloc((size_t)k) : NULL;
    if (out && WideCharToMultiByte(CP_UTF8, 0, wv, -1, out, k, NULL, NULL) != k) {
        free(out);
        out = NULL;
    }
    free(wn);
    return out;
#else
    const char *v = getenv(name);
    return v && *v ? cli_strdup(v) : NULL;
#endif
}

/* CMD through the system's shell (sh -c; on Windows cmd.exe /c), on this machine, its input and output the
 * program's (out_to_err: its standard output goes to the program's standard error, so --json keeps standard
 * output to itself). Returns its exit code (128 + N when signal N ended it), or -1 when no shell could run it. */
int cli_shell_run(const char *cmd, int out_to_err) {
    int rc, saved = -1;
    fflush(stdout);
    fflush(stderr);
#if defined(_WIN32)
    if (out_to_err && (saved = _dup(1)) >= 0) _dup2(2, 1);
    {
        /* as in cli_command_line: cmd.exe drops the first and the last quote of a line with more than two, so
         * one more pair around it keeps the command as written */
        size_t l = strlen(cmd);
        char *q = malloc(l + 3);
        wchar_t *w = NULL;
        if (q) {
            q[0] = '"';
            memcpy(q + 1, cmd, l);
            q[l + 1] = '"';
            q[l + 2] = '\0';
            w = widen(q);
        }
        rc = w ? (int)_wsystem(w) : -1;
        free(q);
        free(w);
    }
    if (saved >= 0) {
        _dup2(saved, 1);
        _close(saved);
    }
#elif defined(NMZ_POSIX)
    if (out_to_err && (saved = dup(1)) >= 0) dup2(2, 1);
    {
        int status = system(cmd);
        if (status == -1) rc = -1;
        else if (WIFEXITED(status)) rc = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) rc = 128 + WTERMSIG(status);
        else rc = -1;
    }
    if (saved >= 0) {
        dup2(saved, 1);
        close(saved);
    }
#else
    (void)cmd;
    (void)out_to_err;
    (void)saved;
    rc = -1;
#endif
    return rc;
}

/* a line of f (stdin): malloc'd, without its newline (and a CR before it); NULL at EOF */
char *cli_read_line(FILE *f) {
    size_t len = 0, cap = 128;
    char *buf = malloc(cap);
    int c;
    if (!buf) return NULL;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (len + 1 >= cap) {
            char *p = realloc(buf, cap *= 2);
            if (!p) {
                free(buf);
                return NULL;
            }
            buf = p;
        }
        buf[len++] = (char)c;
    }
    if (c == EOF && len == 0) {
        free(buf);
        return NULL;
    }
    if (len > 0 && buf[len - 1] == '\r') len--;
    buf[len] = '\0';
    return buf;
}

char *cli_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

/* the files and folders a pattern matches (the line editor's Tab), as the commands match FILE arguments */
int cli_glob_all(const char *pattern, char ***out, int *n) { return nmzc_glob(pattern, 1, out, n); }
