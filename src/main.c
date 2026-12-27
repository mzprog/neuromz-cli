/* main.c — entry point of `neuromz`: a terminal for the NeuroMZ command layer.
 *
 *   neuromz                          interactive shell (reads stdin; prompt only on a terminal)
 *   neuromz [-m FILE] CMD ARGS [-o FILE]   one command, optionally loading/saving a model
 *
 * The command line, the commands and what they print are neuromz-client's (nmzc_start, nmzc_run). This file
 * has what belongs to a terminal: the shell's loop and prompt, `! CMD`, Ctrl-C, the progress line drawn in
 * place, and the layer's output written to standard output and standard error as it comes. */
#include "cli.h"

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

static void on_write(void *user, int stream, const char *text, size_t n) {
    (void)user;
    if (fwrite(text, 1, n, stream == NMZC_OUT ? stdout : stderr) != n) { /* (a closed pipe: nothing to do) */
    }
}

static void on_flush(void *user, int stream) {
    (void)user;
    fflush(stream == NMZC_OUT ? stdout : stderr);
}

static char *on_read_line(void *user) {
    (void)user;
    return cli_read_line(stdin);
}

static int on_read_secret(void *user, const char *prompt, char *out, size_t n) {
    (void)user;
    return cli_read_password(prompt, out, n);
}

/* ------------------------------------------------------------ the progress line
 *
 * On a terminal: one line updated in place (epoch, loss, val, time; within an epoch how far it is), erased at the
 * end for the summary. It is written with \r and spaces only, never wider than the terminal: the same on a Windows
 * console as on a POSIX terminal. */

static int g_drawn; /* characters of the live line now on screen (0 = none) */

/* the line in place of the one drawn, cut to the terminal's width */
static void prog_put(char *line) {
    int n = (int)strlen(line), width = cli_term_width();
    if (n > width - 1) n = width - 1; /* ASCII only, so bytes = columns */
    line[n] = '\0';
    printf("\r%s", line);
    if (g_drawn > n) printf("%*s\r%s", g_drawn - n, "", line); /* a shorter line: blank the old tail */
    g_drawn = n;
    fflush(stdout);
}

/* the line: how much of the run is done (it never goes back), the epoch, what it is at (its phase, with its own
 * percentage), the losses, the time and the time left */
static void prog_line(const nmzc_progress *p) {
    char line[320];
    int n = 0;
    double left = p->left;
    n += snprintf(line + n, sizeof line - (size_t)n, "  %s", p->lead);
    if (p->max_epochs > 0) n += snprintf(line + n, sizeof line - (size_t)n, "%d%%  epoch %ld/%d", (int)(100 * p->fraction),
                                         p->epoch, p->max_epochs);
    else if (p->epoch > 0) n += snprintf(line + n, sizeof line - (size_t)n, "epoch %ld", p->epoch);
    else n += snprintf(line + n, sizeof line - (size_t)n, "%d%%", (int)(100 * p->fraction)); /* (not by epochs) */
    if (p->phase[0]) n += snprintf(line + n, sizeof line - (size_t)n, "  %s", p->phase);
    if (p->lead[0] && left >= 0) { /* a plan's stage: its time left, then the plan's (before the losses, which its
                                    * stage's own line gives too, so a narrow terminal cuts those) */
        n += snprintf(line + n, sizeof line - (size_t)n, "  %s left", CLI_DUR(left));
        if (p->after >= 0) n += snprintf(line + n, sizeof line - (size_t)n, ", plan %s", CLI_DUR(left + p->after));
    }
    if (!isnan(p->loss) && n < (int)sizeof line) n += snprintf(line + n, sizeof line - (size_t)n, "  loss %.5g", p->loss);
    if (!isnan(p->val) && n < (int)sizeof line) n += snprintf(line + n, sizeof line - (size_t)n, "  val %.5g", p->val);
    if (!p->lead[0] && n < (int)sizeof line) { /* the run's time so far and left */
        n += snprintf(line + n, sizeof line - (size_t)n, "  %s", CLI_DUR(p->elapsed));
        if (left >= 0 && n < (int)sizeof line) snprintf(line + n, sizeof line - (size_t)n, ", %s left", CLI_DUR(left));
    }
    prog_put(line);
}

static void on_progress(const nmzc_progress *p) {
    char line[320];
    switch (p->what) {
    case NMZC_PROGRESS_LINE: prog_line(p); break;
    case NMZC_PROGRESS_TEXT:
        if (p->timed) snprintf(line, sizeof line, "  %s%s  %s", p->lead, p->text, CLI_DUR(p->elapsed));
        else snprintf(line, sizeof line, "  %s%s", p->lead, p->text);
        prog_put(line);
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
 * write(2) and _exit are safe in a signal handler). Otherwise Ctrl-C ends the program. */

static nmzc_ctx *g_ctx;
static char g_detach_msg[300];
static int g_kinds[8], g_n_kinds; /* the stoppable work begun and not ended, the innermost last */

static void on_stop_once(int sig) {
    nmzc_request_stop(g_ctx);
    signal(sig, SIG_DFL); /* async-signal-safe; Windows puts the default back itself */
}

static void on_stop_repeat(int sig) {
#if defined(_WIN32)
    signal(sig, on_stop_repeat); /* Windows resets it to the default on delivery */
#else
    (void)sig;
#endif
    nmzc_request_stop(g_ctx);
}

static void on_detach(int sig) {
    (void)sig;
    if (cli_write_fd(2, g_detach_msg, (unsigned)strlen(g_detach_msg)) < 0) { /* nothing more to do */
    }
    cli_exit_now(130);
}

static void catch_kind(int kind) {
    if (kind == NMZC_STOP_TRAIN || kind == NMZC_STOP_GENERATE) cli_on_sigint(on_stop_once);
    else if (kind == NMZC_STOP_REPEATS) cli_on_sigint(on_stop_repeat);
    else if (kind == NMZC_STOP_DETACH) signal(SIGINT, on_detach);
    else cli_on_sigint(NULL);
}

static void on_stoppable(const nmzc_event *ev) {
    if (ev->on) {
        if (ev->stop == NMZC_STOP_DETACH) {
            nmzc_session s;
            nmzc_session_get(g_ctx, &s);
            /* --json: no message, as before the command layer (a known gap: the stop says nothing then) */
            snprintf(g_detach_msg, sizeof g_detach_msg, "%s", ev->message && !s.json ? ev->message : "");
        }
        if (g_n_kinds < (int)(sizeof g_kinds / sizeof g_kinds[0])) g_kinds[g_n_kinds++] = ev->stop;
        catch_kind(ev->stop);
    } else {
        if (g_n_kinds > 0) g_n_kinds--;
        catch_kind(g_n_kinds > 0 ? g_kinds[g_n_kinds - 1] : 0); /* the work around it, or the default */
    }
}

static void on_event(void *user, const nmzc_event *ev) {
    (void)user;
    if (ev->kind == NMZC_EVENT_PROGRESS) on_progress(ev->progress);
    else if (ev->kind == NMZC_EVENT_STOPPABLE) on_stoppable(ev);
}

/* ------------------------------------------------------------ the shell */

/* the prompt: coloured on a terminal unless NO_COLOR is set (Windows: VT processing, term.c) */
static void prompt_text(const nmzc_session *s, char *out, size_t n) {
    int colour = cli_colour();
    const char *on = colour ? "\x1b[1;36m" : "", *model_on = colour ? "\x1b[33m" : "", *off = colour ? "\x1b[0m" : "";
    if (s->remote) /* the server and the current model on it */
        snprintf(out, n, "%sneuromz@%s:%d%s%s%s%s%s%s> ", on, s->host, s->port, off, s->model[0] ? "[" : "", model_on,
                 s->model, off, s->model[0] ? "]" : "");
    else
        snprintf(out, n, "%sneuromz%s%s%s%s%s%s> ", on, off, s->file ? "[" : "", model_on, s->file ? s->file : "", off,
                 s->file ? "]" : "");
}

/* a line of the shell: on a terminal the line editor (Tab completes file names), else a plain line */
static char *shell_line(const nmzc_session *s) {
    char p[1400];
    if (!s->interactive) return cli_read_line(stdin);
    prompt_text(s, p, sizeof p);
    if (cli_stdout_is_tty()) return cli_edit_line(p);
    fputs(p, stdout);
    fflush(stdout);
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
    }
    while (nmzc_session_get(ctx, &s), !s.quit) {
        char *line, **tok = NULL;
        const char *err = NULL;
        int n, bang;
        line = shell_line(&s);
        if (!line) { /* EOF (Ctrl-D or end of a piped script) */
            if (s.interactive) printf("\n");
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
            if (!s.interactive && s.marker) { /* a program driving the shell knows the command ended */
                fflush(stderr);
                printf("%s\n", s.marker);
            }
            fflush(stdout);
        }
        nmzc_free_words(tok, n > 0 ? n : 0);
        free(line);
    }
    nmzc_session_get(ctx, &s);
    if (s.has_model && s.unsaved && s.interactive) printf("(unsaved changes)\n");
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
    cb.read_secret = on_read_secret;
    memset(&o, 0, sizeof o);
    o.program = "neuromz-cli";
    o.program_version = NMZ_CLI_VERSION;
    o.program_build = cli_build_id();
    o.stdout_terminal = cli_stdout_is_tty();
    o.stdin_terminal = cli_stdin_is_tty();
    o.progress = o.stdout_terminal; /* the line in place, on a terminal */
    if (!(g_ctx = nmzc_create(&cb, &o))) return 2;
    cli_console_init(&argc, &argv);
    rc = nmzc_start(g_ctx, argc, argv, &shell);
    if (shell) rc = repl(g_ctx);
    rc = nmzc_finish(g_ctx, rc);
    nmzc_destroy(g_ctx);
    g_ctx = NULL;
    return rc;
}
