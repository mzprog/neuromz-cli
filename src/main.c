/* main.c — entry point of `neuromz`.
 *
 *   neuromz                          interactive shell (reads stdin; prompt only on a terminal)
 *   neuromz [-m FILE] CMD ARGS [-o FILE]   one command, optionally loading/saving a model
 *
 * Global options go anywhere on the command line (options.c);
 * `--` ends them. Operating-system calls live in platform.c; the library
 * stays plain C11. */
#include "cli.h"
#include "nmzp.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

/* the prompt: coloured on a terminal unless NO_COLOR is set (Windows: VT processing, platform.c) */
static void prompt_text(const cli_state *st, char *out, size_t n) {
    int colour = cli_colour();
    const char *on = colour ? "\x1b[1;36m" : "", *model_on = colour ? "\x1b[33m" : "", *off = colour ? "\x1b[0m" : "";
    if (st->remote.active) /* the server and the current model on it */
        snprintf(out, n, "%sneuromz@%s:%d%s%s%s%s%s%s> ", on, st->remote.host, st->remote.port, off,
                 st->remote.model[0] ? "[" : "", model_on, st->remote.model, off, st->remote.model[0] ? "]" : "");
    else
        snprintf(out, n, "%sneuromz%s%s%s%s%s%s> ", on, off, st->path ? "[" : "", model_on, st->path ? st->path : "", off,
                 st->path ? "]" : "");
}

/* a line of the shell: on a terminal the line editor (Tab completes file names), else a plain line */
static char *shell_line(const cli_state *st) {
    char p[1400];
    if (!st->interactive) return cli_read_line(stdin);
    prompt_text(st, p, sizeof p);
    if (cli_stdout_is_tty()) return cli_edit_line(p);
    fputs(p, stdout);
    fflush(stdout);
    return cli_read_line(stdin);
}

static int repl(cli_state *st) {
    int errors = 0, first = 1;
    if (st->interactive) {
        printf("NeuroMZ %s. `help` lists the commands; Ctrl-D quits.\n", NMZ_CLI_VERSION);
        if (st->remote.active) printf("=> %s\n", cli_remote_server(st));
    }
    while (!st->quit) {
        char *line, **tok = NULL;
        const char *err = NULL;
        int n;
        line = shell_line(st);
        if (!line) { /* EOF (Ctrl-D or end of a piped script) */
            if (st->interactive) printf("\n");
            break;
        }
        if (first && !strncmp(line, "\xEF\xBB\xBF", 3)) /* a UTF-8 BOM: Windows PowerShell 5.1 writes one into */
            memmove(line, line + 3, strlen(line + 3) + 1); /* files (Set-Content -Encoding utf8) and pipes */
        first = 0;
        n = cli_tokenize(line, &tok, &err);
        if (n < 0) {
            fprintf(stderr, "error: %s\n", err);
            errors++;
        } else if (n > 0) {
            cli_expand_home(n, tok); /* ~/data.csv */
            if (!st->interactive && st->echo && !cli_json_enabled()) /* --echo: the script's lines, like a session */
                printf("> %s\n", line);
            if (cli_run(st, n, tok) != 0) errors++;
            if (!st->interactive && st->marker) { /* a program driving the shell knows the command ended */
                fflush(stderr);
                printf("%s\n", st->marker);
            }
            fflush(stdout);
        }
        cli_free_tokens(tok, n > 0 ? n : 0);
        free(line);
    }
    if (st->net && st->dirty && st->interactive) printf("(unsaved changes)\n");
    return errors ? 1 : 0;
}

/* an error before any command ran: on stderr, and with --json the run's error */
static int early_fail(const char *fmt, ...) {
    char msg[600];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    if (cli_json_enabled()) cli_json_run_error(msg, NULL);
    else fprintf(stderr, "error: %s\n", msg);
    return 2;
}

/* an argument as a shell would need it typed again */
static void put_arg(char *out, size_t n, const char *a) {
    size_t len = strlen(out);
    int quote = !*a || strpbrk(a, " \t\"'$`\\*?;&|<>()") != NULL;
    if (len >= n) return;
    if (quote) {
        size_t k;
        char *q = out + len, *end = out + n - 1;
        if (len) *q++ = ' ';
        if (q < end) *q++ = '\'';
        for (k = 0; a[k] && q < end; k++) {
            if (a[k] == '\'' && q + 4 < end) {
                memcpy(q, "'\\''", 4);
                q += 4;
            } else {
                *q++ = a[k];
            }
        }
        if (q < end) *q++ = '\'';
        *q = '\0';
    } else {
        snprintf(out + len, n - len, "%s%s", len ? " " : "", a);
    }
}

/* a command that runs only locally, asked of a server, is refused before anything is uploaded, with the
 * command to run instead, built from the user's own arguments */
static int refuse_local_only(int argc, char **argv, const char *model, const char *name) {
    char cmd[2048] = "", hint[2400] = "";
    int i, file = model && cli_file_exists(model);
    put_arg(cmd, sizeof cmd, "neuromz");
    put_arg(cmd, sizeof cmd, "--profile");
    put_arg(cmd, sizeof cmd, "local");
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--")) { /* the rest as it is */
            for (; i < argc; i++) put_arg(cmd, sizeof cmd, argv[i]);
            break;
        }
        if (!strcmp(a, "--profile") || !strcmp(a, "--host") || !strcmp(a, "--token") || !strcmp(a, "--user") ||
            !strcmp(a, "--keep-alive") || !strcmp(a, "--project")) {
            i++; /* the server's options: not for a local run */
            continue;
        }
        if (!strcmp(a, "--no-compress")) continue;
        if ((!strcmp(a, "-m") || !strcmp(a, "--model")) && i + 1 < argc && !file) {
            char local[120];
            snprintf(local, sizeof local, "%s.nmz", argv[i + 1]);
            put_arg(cmd, sizeof cmd, a);
            put_arg(cmd, sizeof cmd, local);
            i++;
            continue;
        }
        put_arg(cmd, sizeof cmd, a);
    }
    if (!model || file) {
        early_fail("%s runs locally: %s", name, cmd);
        return 1;
    }
    snprintf(hint, sizeof hint, "the model is on the server: neuromz -m %s save %s.nmz, then %s", model, model, cmd);
    {
        char msg[200];
        snprintf(msg, sizeof msg, "%s runs locally", name);
        if (cli_json_enabled()) {
            cli_json_run_error(msg, hint);
        } else {
            fprintf(stderr, "error: %s\nhint: %s\n", msg, hint);
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    cli_state st;
    const char *model = NULL;
    char **rest;
    const char *profile = NULL, *host = NULL, *token = NULL, *user = NULL, *project = NULL, *keep_alive = NULL;
    const char *kernels = NULL, *gpu_driver = NULL, *device = NULL;
    int n_rest = 0, i, rc = 0, quiet = 0, ended = 0, verbose = 0, full = 0, explain = 0, version = 0, help = 0;
    int no_compress = 0;
    memset(&st, 0, sizeof st);
    cli_timing_init(); /* NEUROMZ_TIMING=1 */
    cli_timing("main");
    cli_console_init(&argc, &argv);
    rest = calloc((size_t)argc + 2, sizeof *rest);
    if (!rest) return 2;
    for (i = 1; i < argc && strcmp(argv[i], "--"); i++) { /* first --json/--jsonl: every error after is in it */
        if (!strcmp(argv[i], "--json")) cli_json_enable(CLI_JSON_ONE);
        if (!strcmp(argv[i], "--jsonl")) cli_json_enable(CLI_JSON_LINES);
        if (cli_global_kind(argv[i]) == 2) i++;
    }
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *cmd = n_rest ? rest[0] : NULL;
        int kind = ended ? 0 : cli_global_kind(a);
        if (!ended && !strcmp(a, "--")) { /* the end of the global options: the rest is the command's */
            ended = 1;
            if (n_rest) rest[n_rest++] = argv[i]; /* kept: the command's own flags end there too (cli_take_flags) */
            continue;
        }
        if (kind && cmd && cli_command_owns(cmd, a)) kind = 0;
        if (!strcmp(a, "-v") || (!strcmp(a, "--version") && !ended)) {
            if (n_rest == 0) {
                version = 1;
                continue;
            }
        }
        if (kind == 0) {
            rest[n_rest++] = argv[i];
            continue;
        }
        if (kind == 2 && i + 1 >= argc) {
            const char *what = !strcmp(a, "-m") || !strcmp(a, "--model") || !strcmp(a, "-o") || !strcmp(a, "--output")
                                   ? "a file name"
                               : !strcmp(a, "--device")      ? "auto, cpu or cuda"
                               : !strcmp(a, "--cpu-kernels") ? "fast or reference"
                               : !strcmp(a, "--gpu-driver")  ? "native or cudnn"
                               : !strcmp(a, "--keep-alive")  ? "a duration (30s, 10m, 2h; -1 = the most allowed)"
                                                             : "a value";
            rc = early_fail("%s needs %s", a, what);
            goto done;
        }
        if (!strcmp(a, "-m") || !strcmp(a, "--model")) model = argv[++i];
        else if (!strcmp(a, "-o") || !strcmp(a, "--output")) st.output = argv[++i];
        else if (!strcmp(a, "--profile")) profile = argv[++i];
        else if (!strcmp(a, "--host")) host = argv[++i];
        else if (!strcmp(a, "--token")) token = argv[++i];
        else if (!strcmp(a, "--user")) user = argv[++i];
        else if (!strcmp(a, "--project")) project = argv[++i];
        else if (!strcmp(a, "--keep-alive")) keep_alive = argv[++i];
        else if (!strcmp(a, "--marker")) st.marker = argv[++i]; /* after each command of a piped shell */
        else if (!strcmp(a, "--cpu-kernels")) kernels = argv[++i];
        else if (!strncmp(a, "--cpu-kernels=", 14)) kernels = a + 14;
        else if (!strcmp(a, "--gpu-driver")) gpu_driver = argv[++i];
        else if (!strncmp(a, "--gpu-driver=", 13)) gpu_driver = a + 13;
        else if (!strcmp(a, "--device")) device = argv[++i];
        else if (!strncmp(a, "--device=", 9)) device = a + 9;
        else if (!strcmp(a, "--json") || !strcmp(a, "--jsonl")) continue; /* taken above */
        else if (!strcmp(a, "--verbose")) verbose = 1;
        else if (!strcmp(a, "--full")) full = 1;
        else if (!strcmp(a, "--explain")) explain = 1;
        else if (!strcmp(a, "--ascii")) print_set_ascii(1);
        else if (!strcmp(a, "--echo")) st.echo = 1;
        else if (!strcmp(a, "--quiet")) quiet = 1; /* no provenance at all */
        else if (!strcmp(a, "--no-compress")) no_compress = 1; /* dataset uploads as they are */
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) help = 1;
    }
    cli_flags_cmdline(verbose, full, explain);
    if (version || help) { /* `version`, `help [CMD]`: commands, so --json has them as steps */
        static char k_version[] = "version", k_help[] = "help";
        if (version || n_rest == 0) {
            rest[0] = version ? k_version : k_help;
            n_rest = 1;
        } else {
            rest[1] = rest[0];
            rest[0] = k_help;
            n_rest = 2;
        }
        model = NULL;
        st.output = NULL;
        st.oneshot = 1;
        rc = cli_run(&st, n_rest, rest);
        goto done;
    }
    if (device && cli_device_set(&st, device, 1)) {
        rc = 2;
        if (cli_json_enabled()) cli_json_run_error("--device needs auto, cpu or cuda", NULL);
        goto done;
    }
    st.oneshot = n_rest > 0;
    /* local, or a server: client.conf's default profile, --profile, --host, --token, --user, --project */
    if (cli_remote_setup(&st, profile, host, token, user, project)) {
        rc = 2;
        if (cli_json_enabled()) cli_json_run_error("the client configuration or the server options are wrong", NULL);
        goto done;
    }
    cli_timing("configuration read (%s)", st.remote.active ? cli_remote_where(&st) : "local");
    if (keep_alive) snprintf(st.remote.keep_alive, sizeof st.remote.keep_alive, "%s", keep_alive);
    st.remote.quiet = quiet;
    { /* the CPU kernels (fast or reference): --cpu-kernels, else client.conf's cpu_kernels, else fast */
        const char *want = kernels ? kernels : cli_conf_cpu_kernels()[0] ? cli_conf_cpu_kernels() : "fast";
        nmz_cpu_kernels k;
        if (nmz_cpu_kernels_parse(want, &k) != NMZ_OK) {
            rc = early_fail("%s%s", kernels ? "--cpu-kernels: " : "client.conf: ", nmz_last_error());
            goto done;
        }
        nmz_cpu_kernels_set(k);
    }
    { /* the GPU driver (native or cuDNN): --gpu-driver, else client.conf's gpu_driver, else the
       * library's native; locally for this process, remotely sent with every request that computes */
        const char *want = gpu_driver ? gpu_driver : cli_conf_gpu_driver()[0] ? cli_conf_gpu_driver() : NULL;
        nmz_gpu_driver d = NMZ_GPU_NATIVE;
        if (want && nmz_gpu_driver_parse(want, &d) != NMZ_OK) {
            rc = early_fail("%s%s", gpu_driver ? "--gpu-driver: " : "client.conf: ", nmz_last_error());
            goto done;
        }
        if (want) {
            nmz_gpu_driver_set(d);
            snprintf(st.remote.gpu_driver, sizeof st.remote.gpu_driver, "%s", want);
        }
        if (cli_conf_cudnn_path()[0]) nmz_cudnn_path_set(cli_conf_cudnn_path());
        if (cli_conf_cuda_module()[0]) nmz_cuda_module_set(cli_conf_cuda_module()); /* before "cuda" is used */
    }
    { /* compressed uploads: --no-compress, else client.conf's compress (yes/no) and compress_level (1..19) */
        const char *cz = cli_conf_compress(), *lv = cli_conf_compress_level();
        long level = NMZP_ZSTD_LEVEL;
        st.remote.compress = 1;
        if (cz[0] && !strcmp(cz, "no")) st.remote.compress = 0;
        else if (cz[0] && strcmp(cz, "yes")) {
            rc = early_fail("client.conf: compress is yes or no, not '%s'", cz);
            goto done;
        }
        if (lv[0] && !cli_parse_int(lv, 1, 19, &level)) {
            rc = early_fail("client.conf: compress_level is 1..19, not '%s'", lv);
            goto done;
        }
        st.remote.compress_level = (int)level;
        if (no_compress) st.remote.compress = 0;
    }
    if (st.remote.active && n_rest > 0 && cli_remote_local_only(n_rest, rest)) { /* before any upload */
        rc = refuse_local_only(argc, argv, model, rest[0]);
        goto done;
    }
    if (model) {
        static char k_load[] = "load";
        char *load_argv[2];
        load_argv[0] = k_load;
        load_argv[1] = (char *)model;
        if (cli_run(&st, 2, load_argv) != 0) {
            rc = 1;
            goto done;
        }
    }
    if (n_rest == 0) {
        if (st.output) fprintf(stderr, "note: -o is for one command; in the shell use `save FILE`\n");
        st.output = NULL;
        st.interactive = cli_stdin_is_tty();
        rc = repl(&st);
    } else {
        rc = cli_run(&st, n_rest, rest);
        if (rc == 0 && st.output) {
            static char k_save[] = "save";
            char *save_argv[2];
            save_argv[0] = k_save;
            save_argv[1] = (char *)st.output;
            rc = cli_run(&st, 2, save_argv);
        }
    }
done:
    cli_json_finish(&st, rc);
    cli_remote_free(&st);
    cli_state_free(&st);
    free(rest);
    cli_timing("exit %d", rc);
    return rc;
}
