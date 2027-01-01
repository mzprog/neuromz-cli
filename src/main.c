/* main.c — entry point of `neuromz`: a terminal for the NeuroMZ command layer.
 *
 *   neuromz                          interactive shell (reads stdin; prompt only on a terminal)
 *   neuromz [-m FILE] CMD ARGS [-o FILE]   one command, optionally loading/saving a model
 *
 * The command line, the commands and what they print are neuromz-client's (nmzc_start, nmzc_run). This file
 * has what belongs to a terminal: the shell's loop and prompt, `! CMD`, Ctrl-C, the progress line drawn in
 * place, and the layer's output written to standard output and standard error as it comes. */
#include "cli.h"

#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <io.h>
#define cli_write_fd _write
#define cli_exit_now _exit
#else
#include <unistd.h>
#define cli_write_fd write
#define cli_exit_now _exit
#endif

/* ------------------------------------------------------------ the layer's output */

static void bytes_clear(void);

static void on_write(void *user, int stream, const char *text, size_t n) {
    (void)user;
    if (stream != NMZC_TRACE) bytes_clear(); /* (a file's line on its way: gone before the text) */
    if (fwrite(text, 1, n, stream == NMZC_OUT ? stdout : stderr) != n) { /* (a closed pipe: nothing to do) */
    }
}

static void on_flush(void *user, int stream) {
    (void)user;
    fflush(stream == NMZC_OUT ? stdout : stderr);
}

/* (round 6b) generate --top waits for a number: Ctrl-C sets this, and the read waits for a line or for it */
static volatile sig_atomic_t g_choice_on, g_choice_stop;

static char *on_read_line(void *user) {
    char *line;
    (void)user;
    if (g_choice_on && cli_stdin_is_tty() && !cli_wait_line(&g_choice_stop)) return NULL; /* (Ctrl-C) */
    line = cli_read_line(stdin);
    /* a terminal's Ctrl-D or a Ctrl-C that broke off the read (generate --top's choice) ends this input, not the
     * terminal's: the shell reads on (stdio keeps an end or an error of the stream until it is cleared) */
    if (cli_stdin_is_tty()) clearerr(stdin);
    return line;
}

static char *on_read_password(void *user, const char *prompt) { /* (whole: read_secret's buffer was 512 bytes) */
    (void)user;
    return cli_read_password(prompt);
}

/* a yes or no before a delete: asked on the terminal (the question on standard error, so a list on standard output
 * stays the list); y or yes is a yes, anything else (an empty line, the input's end) a no; -1 without a terminal */
static int on_confirm(void *user, const char *question) {
    char *a, *p;
    size_t n;
    int yes;
    (void)user;
    if (!cli_stdin_is_tty()) return -1;
    fflush(stdout);
    fputs(question, stderr);
    fflush(stderr);
    if (!(a = cli_read_line(stdin))) {
        fputc('\n', stderr);
        return 0;
    }
    for (p = a; *p == ' ' || *p == '\t'; p++) {
    }
    for (n = strlen(p); n && (p[n - 1] == ' ' || p[n - 1] == '\t' || p[n - 1] == '\r'); n--) {
    }
    yes = (n == 1 && (p[0] == 'y' || p[0] == 'Y')) ||
          (n == 3 && (p[0] == 'y' || p[0] == 'Y') && (p[1] == 'e' || p[1] == 'E') && (p[2] == 's' || p[2] == 'S'));
    free(a);
    return yes;
}

/* ------------------------------------------------------------ the progress line
 *
 * On a terminal: one line updated in place (epoch, loss, val, time; within an epoch how far it is), erased at the
 * end for the summary. It is written with \r and spaces only, never wider than the terminal: the same on a Windows
 * console as on a POSIX terminal. */

static int g_drawn; /* characters of the live line now on screen (0 = none) */
static int g_bytes_line; /* (round 6a) the line drawn is a file's on its way: cleared before any other output */
static int g_show_progress; /* the progress line is drawn (a terminal; not --json) */

/* the line in place of the one drawn, cut to the terminal's width */
static void prog_put(char *line) {
    size_t len = strlen(line);
    int n, width = cli_term_width();
    /* ASCII only, so bytes = columns; at most the terminal's width (an int, as the system gives it), so n fits */
    n = len > (size_t)(width > 1 ? width - 1 : 0) ? (width > 1 ? width - 1 : 0) : (int)len;
    line[n] = '\0';
    printf("\r%s", line);
    if (g_drawn > n) printf("%*s\r%s", g_drawn - n, "", line); /* a shorter line: blank the old tail */
    g_drawn = n;
    fflush(stdout);
}

/* the line: how much of the run is done (it never goes back), the epoch, what it is at (its phase, with its own
 * percentage), the losses, the time and the time left */
static void prog_line(const nmzc_progress *p) {
    /* (the room: the two texts whole, and 256 for the numbers and words around them, which take at most 200; it was
     * line[320], so a wide terminal saw the line cut there) */
    size_t room = strlen(p->lead) + strlen(p->phase) + 256;
    char *line = malloc(room);
    int n = 0;
    double left = p->left;
    if (!line) return;
    n += snprintf(line + n, room - (size_t)n, "  %s", p->lead);
    if (p->max_epochs > 0) n += snprintf(line + n, room - (size_t)n, "%d%%  epoch %" PRId64 "/%d", (int)(100 * p->fraction),
                                         p->epoch, p->max_epochs);
    else if (p->epoch > 0) n += snprintf(line + n, room - (size_t)n, "epoch %" PRId64, p->epoch);
    else n += snprintf(line + n, room - (size_t)n, "%d%%", (int)(100 * p->fraction)); /* (not by epochs) */
    if (p->phase[0]) n += snprintf(line + n, room - (size_t)n, "  %s", p->phase);
    if (p->lead[0] && left >= 0) { /* a plan's stage: its time left, then the plan's (before the losses, which its
                                    * stage's own line gives too, so a narrow terminal cuts those) */
        n += snprintf(line + n, room - (size_t)n, "  %s left", CLI_DUR(left));
        if (p->after >= 0) n += snprintf(line + n, room - (size_t)n, ", plan %s", CLI_DUR(left + p->after));
    }
    if (!isnan(p->loss) && n < (int)room) n += snprintf(line + n, room - (size_t)n, "  loss %.5g", p->loss);
    if (!isnan(p->val) && n < (int)room) n += snprintf(line + n, room - (size_t)n, "  val %.5g", p->val);
    if (!p->lead[0] && n < (int)room) { /* the run's time so far and left */
        n += snprintf(line + n, room - (size_t)n, "  %s", CLI_DUR(p->elapsed));
        if (left >= 0 && n < (int)room) snprintf(line + n, room - (size_t)n, ", %s left", CLI_DUR(left));
    }
    prog_put(line);
    free(line);
}

static void bytes_clear(void) {
    if (!g_bytes_line) return;
    g_bytes_line = 0;
    if (g_drawn > 0) {
        printf("\r%*s\r", g_drawn, "");
        fflush(stdout);
    }
    g_drawn = 0;
}

/* bytes for people: 858 B, 12.3 KB, 4.5 MB, 1.25 GB */
static const char *fmt_size(long long n, char *b, size_t bn) {
    if (n < 1024) snprintf(b, bn, "%lld B", n);
    else if (n < 1024LL * 1024) snprintf(b, bn, "%.1f KB", (double)n / 1024.0);
    else if (n < 1024LL * 1024 * 1024) snprintf(b, bn, "%.1f MB", (double)n / (1024.0 * 1024.0));
    else snprintf(b, bn, "%.2f GB", (double)n / (1024.0 * 1024.0 * 1024.0));
    return b;
}

/* (round 6a) a file on its way, on a terminal: what it is at, how much has gone and the time left; erased when it is
 * all there, or before the next output */
static void bytes_line(const nmzc_progress *p) {
    const char *what = p->transfer == NMZC_TRANSFER_SENDING     ? "uploading"
                       : p->transfer == NMZC_TRANSFER_RECEIVING ? "downloading"
                                                                : "reading", /* (its SHA-256: the server may have it) */
               *file = p->file ? p->file : "", *base = file;
    char a[32], b[32], *line;
    size_t room;
    int n;
    if (!g_show_progress) return;
    for (; *file; file++)
        if (*file == '/' || *file == '\\') base = file + 1;
    if (p->size > 0 && p->done >= p->size && !p->now) return;
    if (p->size > 0 && p->done >= p->size) { /* all of it: the line goes */
        g_bytes_line = 1;
        bytes_clear();
        return;
    }
    room = strlen(base) + 160;
    if (!(line = malloc(room))) return;
    n = snprintf(line, room, "  %s %s  %s", what, base, fmt_size(p->done, a, sizeof a));
    if (p->size > 0 && n > 0 && (size_t)n < room)
        n += snprintf(line + n, room - (size_t)n, " of %s (%d%%)", fmt_size(p->size, b, sizeof b),
                      (int)(100.0 * (double)p->done / (double)p->size));
    if (p->left >= 0 && n > 0 && (size_t)n < room) snprintf(line + n, room - (size_t)n, "  %s left", CLI_DUR(p->left));
    else if (n > 0 && (size_t)n < room) snprintf(line + n, room - (size_t)n, "  %s", CLI_DUR(p->elapsed));
    prog_put(line);
    g_bytes_line = 1;
    free(line);
}

static void on_progress(const nmzc_progress *p) {
    char *line;
    size_t n;
    if (p->what != NMZC_PROGRESS_BYTES) g_bytes_line = 0; /* (the line is the run's now) */
    switch (p->what) {
    case NMZC_PROGRESS_BYTES: bytes_line(p); break;
    case NMZC_PROGRESS_LINE: prog_line(p); break;
    case NMZC_PROGRESS_TEXT: /* (as long as the text is, then cut to the terminal's width: it was line[320]) */
        n = strlen(p->lead) + strlen(p->text) + 64;
        if (!(line = malloc(n))) break;
        if (p->timed) snprintf(line, n, "  %s%s  %s", p->lead, p->text, CLI_DUR(p->elapsed));
        else snprintf(line, n, "  %s%s", p->lead, p->text);
        prog_put(line);
        free(line);
        break;
    case NMZC_PROGRESS_CLEAR:
        if (g_drawn > 0) {
            printf("\r%*s\r", g_drawn, "");
            fflush(stdout); /* before a warning on stderr */
        }
        g_drawn = 0;
        break;
    default: break;
    }
}

/* ------------------------------------------------------------ Ctrl-C
 *
 * While the layer runs work that can stop, the first Ctrl-C asks it to (nmzc_request_stop): training stops after
 * its batch and keeps the model, a generation ends with what it made (both put the default handler back, so a
 * second Ctrl-C ends the program at once), importance keeps the groups it finished (it stays caught). While a
 * server's job is followed, Ctrl-C says how to follow it again and ends the program: the job goes on there (only
 * write(2) and _exit are safe in a signal handler). Otherwise Ctrl-C ends the program.
 * --json and --jsonl: where Ctrl-C ends the program, it writes first an object that says the run was stopped
 * (nmzc_stopped_json, made beforehand), and ends it as without them (130 when a job was followed). */

static nmzc_ctx *g_ctx;
/* what Ctrl-C writes while a job is followed (whole: it was 300 bytes); the one before is kept until the next, so a
 * handler that read the pointer just before a new one came still has it */
static char *volatile g_detach_msg;
static char *g_detach_before;
static int *g_kinds; /* the stoppable work begun and not ended, the innermost last */
static size_t g_n_kinds, g_kinds_cap;
static int g_json;                /* 1: --json, 2: --jsonl (as nmzc_start takes them) */
static int g_int_ignored;         /* SIGINT was ignored when the program started (a script's background job) */
/* what Ctrl-C writes under them: --jsonl its line; --json the run's object with "steps": [] (cut where its steps
 * go) and the steps so far, kept as they end (the whole object again after each step would cost the square of a
 * long run's steps). A handler may read them at any time: a step is linked in only once it is whole, and the
 * object before is kept */
typedef struct stop_obj {
    char *s;
    size_t cut; /* after "steps": [ */
} stop_obj;
typedef struct stop_step {
    char *s;
    struct stop_step *volatile next;
} stop_step;
static stop_obj *volatile g_stop_json;
static stop_obj *g_stop_before;
static stop_step *volatile g_steps;
static stop_step *g_steps_last;

static void stop_obj_free(stop_obj *o) {
    if (o) free(o->s);
    free(o);
}

static void stop_json_make(const char *message) {
    stop_obj *now, *was;
    char *at;
    if (!g_json || !(now = calloc(1, sizeof *now))) return;
    now->s = nmzc_stopped_json(g_ctx, g_json == 2 ? 1 : 2, message ? message : "Stopped (Ctrl-C)");
    at = now->s && g_json == 1 ? strstr(now->s, "\"steps\": [") : NULL;
    now->cut = at ? (size_t)(at - now->s) + strlen("\"steps\": [") : 0;
    if (!now->s || (g_json == 1 && !at)) {
        stop_obj_free(now);
        return;
    }
    was = g_stop_json;
    g_stop_json = now;
    stop_obj_free(g_stop_before);
    g_stop_before = was;
}

static void stop_json_step(const char *step) { /* --json: a step that ended, kept for the object */
    stop_step *n;
    size_t len = step ? strlen(step) : 0;
    if (g_json != 1 || !len || !(n = calloc(1, sizeof *n))) return;
    if (!(n->s = malloc(len + 1))) {
        free(n);
        return;
    }
    memcpy(n->s, step, len + 1);
    if (g_steps_last) g_steps_last->next = n;
    else g_steps = n;
    g_steps_last = n;
}

static void put_fd1(const char *s, size_t n) {
    if (n && cli_write_fd(1, s, (unsigned)n) < 0) { /* nothing more to do */
    }
}

static void stop_json_write(void) {
    const stop_obj *o = g_stop_json;
    const stop_step *k;
    if (!o || !o->s) return;
    if (!o->cut) { /* --jsonl: the line */
        put_fd1(o->s, strlen(o->s));
        return;
    }
    put_fd1(o->s, o->cut);
    for (k = g_steps; k; k = k->next) {
        if (k != g_steps) put_fd1(", ", 2);
        put_fd1(k->s, strlen(k->s));
    }
    put_fd1(o->s + o->cut, strlen(o->s + o->cut));
}

/* Ctrl-C that ends the program: the terminal's echo back (cli_echo), --json's object, then the end Ctrl-C gives
 * without a handler */
static void on_end(int sig) {
    cli_echo_back();
    if (g_json) stop_json_write();
#if defined(_WIN32)
    (void)sig;
    cli_exit_now((int)0xC000013A); /* STATUS_CONTROL_C_EXIT, as the console's own Ctrl-C */
#else
    signal(sig, SIG_DFL);
    raise(sig); /* (delivered when the handler returns) */
#endif
}

static void on_stop_once(int sig) {
    nmzc_request_stop(g_ctx);
    signal(sig, on_end); /* async-signal-safe; the next Ctrl-C ends the program */
}

static void on_stop_repeat(int sig) {
#if defined(_WIN32)
    signal(sig, on_stop_repeat); /* Windows resets it to the default on delivery */
#else
    (void)sig;
#endif
    nmzc_request_stop(g_ctx);
}

/* (round 6b) Ctrl-C while the user is asked to choose (generate --top): the choosing ends with the text so far; the
 * handler stays for the next one, and the read it broke off returns */
static void on_stop_choice(int sig) {
#if defined(_WIN32)
    signal(sig, on_stop_choice); /* Windows resets it to the default on delivery */
#else
    (void)sig;
#endif
    g_choice_stop = 1;
    nmzc_request_stop(g_ctx);
}

static void on_detach(int sig) {
    (void)sig;
    cli_echo_back();
    if (g_json) stop_json_write();
    else {
        const char *m = g_detach_msg;
        if (m && cli_write_fd(2, m, (unsigned)strlen(m)) < 0) { /* nothing more to do */
        }
    }
    cli_exit_now(130);
}

static void catch_kind(int kind) {
    if (kind == NMZC_STOP_CHOICE && !g_choice_on) g_choice_stop = 0; /* (a choosing begins) */
    g_choice_on = kind == NMZC_STOP_CHOICE;
    if (kind == NMZC_STOP_TRAIN || kind == NMZC_STOP_GENERATE) cli_on_sigint(on_stop_once);
    else if (kind == NMZC_STOP_REPEATS) cli_on_sigint(on_stop_repeat);
    else if (kind == NMZC_STOP_DETACH) signal(SIGINT, on_detach);
    else if (kind == NMZC_STOP_CHOICE) cli_on_sigint_breaking(on_stop_choice);
    else cli_on_sigint(g_json && !g_int_ignored ? on_end : NULL);
}

static void on_stoppable(const nmzc_event *ev) {
    if (ev->on) {
        if (ev->stop == NMZC_STOP_DETACH) {
            nmzc_session s;
            nmzc_session_get(g_ctx, &s);
            /* --json: the message in the object Ctrl-C writes (its blank lines and brackets left out) */
            char *now = cli_strdup(ev->message && !s.json ? ev->message : "");
            if (now) {
                free(g_detach_before);
                g_detach_before = g_detach_msg;
                g_detach_msg = now;
            }
            if (s.json) {
                const char *at = ev->message ? ev->message : "";
                char *m;
                size_t n;
                while (*at == '\n' || *at == '(') at++;
                if ((m = cli_strdup(at)) != NULL) { /* (whole: it was m[300]) */
                    n = strlen(m);
                    while (n > 0 && (m[n - 1] == '\n' || m[n - 1] == ')')) m[--n] = '\0';
                    stop_json_make(m);
                    free(m);
                }
            }
            nmzc_session_free(&s);
        }
        if (ev->stop == NMZC_STOP_GENERATE) cli_echo(0); /* keys typed while it writes stay out of the text */
        if (g_n_kinds == g_kinds_cap) { /* (as deep as the work goes: it was 8, the rest dropped) */
            size_t cap = g_kinds_cap ? g_kinds_cap * 2 : 8;
            int *k = realloc(g_kinds, cap * sizeof *k);
            if (k) {
                g_kinds = k;
                g_kinds_cap = cap;
            }
        }
        if (g_n_kinds < g_kinds_cap) g_kinds[g_n_kinds++] = ev->stop;
        catch_kind(ev->stop);
    } else {
        if (g_n_kinds > 0) g_n_kinds--;
        if (ev->stop == NMZC_STOP_DETACH) stop_json_make(NULL);
        if (ev->stop == NMZC_STOP_GENERATE) cli_echo(1);
        catch_kind(g_n_kinds > 0 ? g_kinds[g_n_kinds - 1] : 0); /* the work around it, or the default */
    }
}

static void on_event(void *user, const nmzc_event *ev) {
    (void)user;
    if (ev->kind == NMZC_EVENT_PROGRESS) on_progress(ev->progress);
    else if (ev->kind == NMZC_EVENT_STOPPABLE) on_stoppable(ev);
    else if (ev->kind == NMZC_EVENT_STEP) { /* the step for the object, and its server and model as they are now */
        stop_json_step(ev->step_json);
        stop_json_make(NULL);
    }
}

/* ------------------------------------------------------------ the shell */

/* the prompt: coloured on a terminal unless NO_COLOR is set (Windows: VT processing, term.c). On a server (since
 * round 6a) the user's name as the server knows it and the server's host, never its port (nor a token): USER@HOST>,
 * USER@HOST[MODEL]> with a model; "neuromz@HOST" while the name is not known (no connection yet). Here as before:
 * neuromz>, neuromz[FILE]> */
static char *prompt_text(const nmzc_session *s) { /* malloc'd (whole: it was p[1400], a long file name cut) */
    int colour = cli_colour();
    const char *on = colour ? "\x1b[1;36m" : "", *model_on = colour ? "\x1b[33m" : "", *off = colour ? "\x1b[0m" : "";
    const char *user = s->user && s->user[0] ? s->user : "neuromz";
    size_t n = (s->host ? strlen(s->host) : 0) + (s->model ? strlen(s->model) : 0) + (s->file ? strlen(s->file) : 0) +
               strlen(user) + 64;
    char *out = malloc(n);
    if (!out) return NULL;
    if (s->remote) /* the user, the server and the current model on it */
        snprintf(out, n, "%s%s@%s%s%s%s%s%s%s> ", on, user, s->host, off, s->model[0] ? "[" : "", model_on, s->model, off,
                 s->model[0] ? "]" : "");
    else
        snprintf(out, n, "%sneuromz%s%s%s%s%s%s> ", on, off, s->file ? "[" : "", model_on, s->file ? s->file : "", off,
                 s->file ? "]" : "");
    return out;
}

/* a line of the shell: on a terminal the line editor (Tab completes file names), else a plain line */
static char *shell_line(const nmzc_session *s) {
    char *p, *line;
    if (!s->interactive) return cli_read_line(stdin);
    p = prompt_text(s);
    cli_edit_history(s->history);
    if (cli_stdout_is_tty()) {
        line = cli_edit_line(p ? p : "neuromz> ");
        free(p);
        return line;
    }
    fputs(p ? p : "neuromz> ", stdout);
    fflush(stdout);
    free(p);
    return cli_read_line(stdin);
}

/* `! CMD`: CMD through the system's shell on this machine (with a server too: never there), its output as it
 * comes (--json: on standard error), then its exit code when it is not 0. Returns 0, or 1 when it failed. */
static int shell_command(const char *cmd, int json) {
    int code;
    while (*cmd == ' ' || *cmd == '\t') cmd++;
    if (!*cmd) {
        fputs("error: ", stderr);
        fputs("`! COMMAND` runs COMMAND through the system's shell", stderr);
        fputc('\n', stderr);
        return 1;
    }
    code = cli_shell_run(cmd, json);
    if (code < 0) {
        fputs("error: ", stderr);
        fprintf(stderr, "the system's shell could not run: %s", cmd);
        fputc('\n', stderr);
        return 1;
    }
    if (code) fprintf(stderr, "(exit code %d)\n", code);
    return code != 0;
}

static int repl(nmzc_ctx *ctx) {
    int errors = 0, first = 1;
    nmzc_session s;
    nmzc_session_get(ctx, &s);
    if (s.interactive) {
        printf("NeuroMZ %s. `help` lists the commands; Ctrl-D quits.\n", NMZ_CLI_VERSION);
        if (s.remote) printf("=> %s\n", s.server_line);
        /* (round 6a) a token's user is known once the server greets: connected now, so the first prompt has the name
         * (a password login knows it already; a server that cannot be reached is said by the first command) */
        if (s.remote && !(s.user && s.user[0])) (void)nmzc_has(ctx, "large-messages");
    }
    nmzc_session_free(&s); /* (the caller's copy: round 5d) */
    for (;;) {
        char *line, **tok = NULL;
        const char *err = NULL;
        int n, bang;
        nmzc_session_get(ctx, &s);
        if (s.quit) {
            nmzc_session_free(&s);
            break;
        }
        line = shell_line(&s);
        if (!line) { /* EOF (Ctrl-D or end of a piped script) */
            if (s.interactive) printf("\n");
            nmzc_session_free(&s);
            break;
        }
        if (first && !strncmp(line, "\xEF\xBB\xBF", 3)) /* a UTF-8 BOM: Windows PowerShell 5.1 writes one into */
            memmove(line, line + 3, strlen(line + 3) + 1); /* files (Set-Content -Encoding utf8) and pipes */
        first = 0;
        bang = line[strspn(line, " \t")] == '!';
        n = bang ? 0 : nmzc_split_line(ctx, line, &tok, &err);
        if (bang) { /* ! CMD: the rest of the line, as typed, for the shell */
            if (!s.interactive && s.echo && !s.json) printf("> %s\n", line);
            if (shell_command(line + strspn(line, " \t") + 1, s.json)) errors++;
            if (!s.interactive && s.marker) {
                fflush(stderr);
                printf("%s\n", s.marker);
            }
            fflush(stdout);
        } else if (n < 0) {
            fprintf(stderr, "error: %s\n", err);
            errors++;
        } else if (n > 0) {
            if (!s.interactive && s.echo && !s.json) /* --echo: the script's lines, like a session */
                printf("> %s\n", line);
            if (nmzc_run(ctx, n, tok) != 0) errors++;
            bytes_clear();
            if (!s.interactive && s.marker) { /* a program driving the shell knows the command ended */
                fflush(stderr);
                printf("%s\n", s.marker);
            }
            fflush(stdout);
        }
        nmzc_free_words(tok, n > 0 ? n : 0);
        free(line);
        nmzc_session_free(&s);
    }
    nmzc_session_get(ctx, &s);
    if (s.has_model && s.unsaved && s.interactive) printf("(unsaved changes)\n");
    nmzc_session_free(&s);
    return errors ? 1 : 0;
}

int main(int argc, char **argv) {
    nmzc_callbacks cb;
    nmzc_options o;
    int rc, shell = 0;
    memset(&cb, 0, sizeof cb);
    cb.write = on_write;
    cb.flush = on_flush;
    cb.event = on_event;
    cb.read_line = on_read_line;
    cb.read_password = on_read_password;
    cb.confirm = on_confirm;
    memset(&o, 0, sizeof o);
    o.program = "neuromz-cli";
    o.program_version = NMZ_CLI_VERSION;
    o.program_build = cli_build_id();
    o.stdout_terminal = cli_stdout_is_tty();
    o.stdin_terminal = cli_stdin_is_tty();
    o.progress = o.stdout_terminal; /* the line in place, on a terminal */
    if (!(g_ctx = nmzc_create(&cb, &o))) return 2;
    /* (round 6a) a file's line on its way too: those events come whatever o.progress says; never under --json */
    g_show_progress = o.progress && !nmzc_args_json(argc, argv);
    cli_console_init(&argc, &argv);
    {
        void (*was)(int) = signal(SIGINT, SIG_IGN); /* (how it came: an ignored Ctrl-C stays ignored) */
        g_int_ignored = was == SIG_IGN;
        signal(SIGINT, was);
    }
    if ((g_json = nmzc_args_json(argc, argv)) != 0) { /* --json or --jsonl: Ctrl-C writes its object */
        stop_json_make(NULL);
        if (!g_int_ignored) cli_on_sigint(on_end);
    }
    rc = nmzc_start(g_ctx, argc, argv, &shell);
    bytes_clear();
    if (shell) rc = repl(g_ctx);
    rc = nmzc_finish(g_ctx, rc);
    cli_on_sigint(NULL);
    cli_echo(1);
    nmzc_destroy(g_ctx);
    g_ctx = NULL;
    stop_obj_free(g_stop_json);
    stop_obj_free(g_stop_before);
    g_stop_json = g_stop_before = NULL;
    while (g_steps) {
        stop_step *n = g_steps->next;
        free(g_steps->s);
        free(g_steps);
        g_steps = n;
    }
    g_steps_last = NULL;
    return rc;
}
