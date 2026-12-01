/* main.c — entry point of `neuromz`.
 *
 *   neuromz                          interactive shell (reads stdin; prompt only on a terminal)
 *   neuromz [-m FILE] CMD ARGS [-o FILE]   one command, optionally loading/saving a model
 *
 * Operating-system calls live in platform.c; the library stays plain C11. */
#include "cli.h"
#include "nmzp.h"

#include <stdlib.h>
#include <string.h>

static int repl(cli_state *st) {
    int errors = 0, first = 1;
    if (st->interactive) {
        printf("NeuroMZ %s — type `help`, or start with `new 2 4 1`. Ctrl-D to quit.\n", NMZ_CLI_VERSION);
    }
    while (!st->quit) {
        char *line, **tok = NULL;
        const char *err = NULL;
        int n;
        if (st->interactive) {
            if (st->remote.active) /* the server and the current model on it */
                printf("neuromz@%s:%d%s%s%s> ", st->remote.host, st->remote.port, st->remote.model[0] ? "[" : "",
                       st->remote.model, st->remote.model[0] ? "]" : "");
            else
                printf("neuromz%s%s%s> ", st->path ? "[" : "", st->path ? st->path : "", st->path ? "]" : "");
            fflush(stdout);
        }
        line = cli_read_line(stdin);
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
            if (!st->interactive && st->echo && !cli_json_enabled()) /* --echo: the script's lines, like a session */
                printf("> %s\n", line);
            if (cli_run(st, n, tok) != 0) errors++;
            if (!st->interactive && st->marker) { /* a program driving the shell knows the command ended (C37) */
                fflush(stderr);
                printf("%s\n", st->marker);
            }
            fflush(stdout);
        }
        cli_free_tokens(tok, n > 0 ? n : 0);
        free(line);
    }
    if (st->net && st->dirty && st->interactive) printf("(note: the network had unsaved changes)\n");
    return errors ? 1 : 0;
}

int main(int argc, char **argv) {
    cli_state st;
    const char *model = NULL;
    char **rest;
    const char *profile = NULL, *host = NULL, *token = NULL, *user = NULL, *project = NULL, *keep_alive = NULL;
    int n_rest = 0, i, rc, quiet = 0;
    const char *kernels = NULL, *gpu_driver = NULL;
    int no_compress = 0;
    memset(&st, 0, sizeof st);
    cli_timing_init(); /* NEUROMZ_TIMING=1 (C19) */
    cli_timing("main");
    cli_console_init(&argc, &argv);
    rest = calloc((size_t)argc + 1, sizeof *rest);
    if (!rest) return 2;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-m") || !strcmp(a, "--model") || !strcmp(a, "-o") || !strcmp(a, "--output")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a file name\n", a);
                free(rest);
                return 2;
            }
            if (a[1] == 'm' || a[2] == 'm') model = argv[++i];
            else st.output = argv[++i];
        } else if ((!strcmp(a, "--profile") || !strcmp(a, "--host") || !strcmp(a, "--token") || !strcmp(a, "--user") ||
                    !strcmp(a, "--project")) &&
                   n_rest == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", a);
                free(rest);
                return 2;
            }
            if (!strcmp(a, "--profile")) profile = argv[++i];
            else if (!strcmp(a, "--host")) host = argv[++i];
            else if (!strcmp(a, "--user")) user = argv[++i];
            else if (!strcmp(a, "--project")) project = argv[++i];
            else token = argv[++i];
        } else if (!strcmp(a, "--ascii")) {
            print_set_ascii(1);
        } else if (!strcmp(a, "--keep-alive") && n_rest == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --keep-alive needs a duration (30s, 10m, 2h; -1 = the most allowed)\n");
                free(rest);
                return 2;
            }
            keep_alive = argv[++i];
        } else if (!strcmp(a, "--json") && n_rest == 0) {
            cli_json_enable(1);
        } else if (!strcmp(a, "--echo") && n_rest == 0) {
            st.echo = 1;
        } else if (!strcmp(a, "--marker") && n_rest == 0) { /* after each command of a piped shell (C37) */
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --marker needs a text\n");
                free(rest);
                return 2;
            }
            st.marker = argv[++i];
        } else if (!strcmp(a, "--quiet") && n_rest == 0) { /* no "(computed on ...)" lines (C22) */
            quiet = 1;
        } else if ((!strcmp(a, "--cpu-kernels") || !strncmp(a, "--cpu-kernels=", 14)) && n_rest == 0) { /* C30 */
            kernels = a[13] == '=' ? a + 14 : i + 1 < argc ? argv[++i] : NULL;
            if (!kernels) {
                fprintf(stderr, "error: --cpu-kernels needs fast or reference\n");
                free(rest);
                return 2;
            }
        } else if (!strcmp(a, "--no-compress") && n_rest == 0) { /* dataset uploads as they are (C36) */
            no_compress = 1;
        } else if ((!strcmp(a, "--gpu-driver") || !strncmp(a, "--gpu-driver=", 13)) && n_rest == 0) { /* C34 */
            gpu_driver = a[12] == '=' ? a + 13 : i + 1 < argc ? argv[++i] : NULL;
            if (!gpu_driver) {
                fprintf(stderr, "error: --gpu-driver needs native or cudnn\n");
                free(rest);
                return 2;
            }
        } else if ((!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) &&
                   !(n_rest > 0 && !strcmp(rest[0], "set"))) { /* `set --device D` reports the device itself */
            const char *d = a[8] == '=' ? a + 9 : i + 1 < argc ? argv[++i] : NULL;
            if (!d) {
                fprintf(stderr, "error: --device needs auto, cpu or cuda\n");
                free(rest);
                return 2;
            }
            if (cli_device_set(&st, d, 1)) {
                free(rest);
                return 2;
            }
        } else if (n_rest == 0 && (!strcmp(a, "-h") || !strcmp(a, "--help"))) {
            cli_print_help(NULL);
            free(rest);
            return 0;
        } else if (n_rest == 0 && (!strcmp(a, "-v") || !strcmp(a, "--version"))) {
            printf("neuromz-cli %s (build %s; library %s, build %s; protocol %s, build %s)\n", NMZ_CLI_VERSION,
                   cli_build_id(), NMZ_VERSION_STRING, nmz_build_id(), NMZP_VERSION, nmzp_build_id());
            free(rest);
            return 0;
        } else {
            rest[n_rest++] = argv[i];
        }
    }
    st.oneshot = n_rest > 0;
    /* local, or a server: client.conf's default profile, --profile, --host, --token, --user, --project */
    if (cli_remote_setup(&st, profile, host, token, user, project)) {
        free(rest);
        return 2;
    }
    cli_timing("configuration read (%s)", st.remote.active ? cli_remote_where(&st) : "local");
    if (keep_alive) snprintf(st.remote.keep_alive, sizeof st.remote.keep_alive, "%s", keep_alive);
    st.remote.quiet = quiet;
    { /* the CPU kernels (C30, the library's decision 208): --cpu-kernels, else client.conf's cpu_kernels, else fast */
        const char *want = kernels ? kernels : cli_conf_cpu_kernels()[0] ? cli_conf_cpu_kernels() : "fast";
        nmz_cpu_kernels k;
        if (nmz_cpu_kernels_parse(want, &k) != NMZ_OK) {
            fprintf(stderr, "error: %s%s\n", kernels ? "--cpu-kernels: " : "client.conf: ", nmz_last_error());
            free(rest);
            return 2;
        }
        nmz_cpu_kernels_set(k);
    }
    { /* the GPU driver (C34, the library's decision 210): --gpu-driver, else client.conf's gpu_driver, else the
       * library's native; locally for this process, remotely sent with every request that computes */
        const char *want = gpu_driver ? gpu_driver : cli_conf_gpu_driver()[0] ? cli_conf_gpu_driver() : NULL;
        nmz_gpu_driver d = NMZ_GPU_NATIVE;
        if (want && nmz_gpu_driver_parse(want, &d) != NMZ_OK) {
            fprintf(stderr, "error: %s%s\n", gpu_driver ? "--gpu-driver: " : "client.conf: ", nmz_last_error());
            free(rest);
            return 2;
        }
        if (want) {
            nmz_gpu_driver_set(d);
            snprintf(st.remote.gpu_driver, sizeof st.remote.gpu_driver, "%s", want);
        }
        if (cli_conf_cudnn_path()[0]) nmz_cudnn_path_set(cli_conf_cudnn_path());
        if (cli_conf_cuda_module()[0]) nmz_cuda_module_set(cli_conf_cuda_module()); /* before "cuda" is used */
    }
    { /* compressed uploads (C36): --no-compress, else client.conf's compress (yes/no) and compress_level (1..19) */
        const char *cz = cli_conf_compress(), *lv = cli_conf_compress_level();
        long level = NMZP_ZSTD_LEVEL;
        st.remote.compress = 1;
        if (cz[0] && !strcmp(cz, "no")) st.remote.compress = 0;
        else if (cz[0] && strcmp(cz, "yes")) {
            fprintf(stderr, "error: client.conf: compress is yes or no, not '%s'\n", cz);
            free(rest);
            return 2;
        }
        if (lv[0] && !cli_parse_int(lv, 1, 19, &level)) {
            fprintf(stderr, "error: client.conf: compress_level is 1..19, not '%s'\n", lv);
            free(rest);
            return 2;
        }
        st.remote.compress_level = (int)level;
        if (no_compress) st.remote.compress = 0;
    }
    if (st.remote.active && st.interactive == 0 && n_rest == 0 && cli_stdin_is_tty())
        printf("Remote mode: %s\n", cli_remote_where(&st));
    if (model) {
        char *load_argv[2];
        load_argv[0] = "load";
        load_argv[1] = (char *)model;
        if (cli_run(&st, 2, load_argv) != 0) {
            free(rest);
            return 1;
        }
    }
    if (n_rest == 0) {
        if (st.output) fprintf(stderr, "note: -o is ignored in the interactive shell; use `save FILE`\n");
        st.output = NULL;
        st.interactive = cli_stdin_is_tty();
        rc = repl(&st);
    } else {
        rc = cli_run(&st, n_rest, rest);
        if (rc == 0 && st.output) {
            char *save_argv[2];
            save_argv[0] = "save";
            save_argv[1] = (char *)st.output;
            rc = cli_run(&st, 2, save_argv);
        }
    }
    cli_remote_free(&st);
    cli_state_free(&st);
    free(rest);
    cli_timing("exit %d", rc);
    return rc;
}
