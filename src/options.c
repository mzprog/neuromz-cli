/* options.c — the program's global options.
 *
 * Global options are accepted anywhere on the command line, like git's and
 * docker's: `neuromz train d.csv --json -m m.nmz` is `neuromz --json -m m.nmz
 * train d.csv`. `--` ends them: what follows goes to the command as it is.
 * A command keeps an option of the same name that means something else for
 * it (quota's --user, settings' --project: the level they set, not the
 * caller's). --verbose, --full and --explain are flags of every command, on
 * the command line and on a shell line alike; the others are the command
 * line's, and a shell line that has one gets the shell's way instead (`load
 * FILE` for -m). */
#include "cli.h"

#include <string.h>

static int g_verbose, g_full, g_explain;          /* the running command's (command line | its own line) */
static int g_cl_verbose, g_cl_full, g_cl_explain; /* the command line's, for every command of the run */

int cli_verbose(void) { return g_verbose; }
int cli_full(void) { return g_full; }
int cli_explain(void) { return g_explain; }

void cli_flags_cmdline(int verbose, int full, int explain) {
    g_cl_verbose = g_verbose = verbose;
    g_cl_full = g_full = full;
    g_cl_explain = g_explain = explain;
}

/* the global options: 1 = a flag, 2 = takes a value, 0 = not global */
int cli_global_kind(const char *a) {
    static const char *const flags[] = {"--json",   "--jsonl", "--verbose",     "--full", "--explain", "--ascii",
                                        "--echo",   "--quiet", "--no-compress", "--help", "-h",        NULL};
    static const char *const values[] = {"-m",     "--model",      "-o",           "--output",     "--profile",
                                         "--host", "--token",      "--user",       "--project",    "--keep-alive",
                                         "--marker", "--cpu-kernels", "--gpu-driver", "--device", NULL};
    int i;
    for (i = 0; flags[i]; i++)
        if (!strcmp(a, flags[i])) return 1;
    for (i = 0; values[i]; i++)
        if (!strcmp(a, values[i])) return 2;
    if (!strncmp(a, "--cpu-kernels=", 14) || !strncmp(a, "--gpu-driver=", 13) || !strncmp(a, "--device=", 9)) return 1;
    return 0;
}

/* options a command reads itself, where the global one of that name would mean something else */
int cli_command_owns(const char *cmd, const char *opt) {
    static const struct {
        const char *cmd, *opt;
    } k[] = {{"quota", "--user"},    {"quota", "--project"},    {"retention", "--user"}, {"retention", "--project"},
             {"settings", "--user"}, {"settings", "--project"}, {"token", "--user"},     {"train", "--quiet"},
             {"grant", "--project"}, {"revoke", "--project"},
             {"set", "--device"},    {"set", "--device="},      {"jobs", "--model"}};
    size_t i;
    if (!cmd) return 0;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strcmp(k[i].cmd, cmd) && (!strcmp(k[i].opt, opt) || (k[i].opt[strlen(k[i].opt) - 1] == '=' &&
                                                                   !strncmp(k[i].opt, opt, strlen(k[i].opt)))))
            return 1;
    return 0;
}

/* --verbose, --full and --explain out of a command's arguments (anywhere before `--`, which goes too); the
 * command line's stay on. CMD --help becomes `help CMD`. */
void cli_take_flags(int *argc, char **argv) {
    static char help[] = "help";
    int i, j = 1, ended = 0, want_help = 0;
    g_verbose = g_cl_verbose;
    g_full = g_cl_full;
    g_explain = g_cl_explain;
    for (i = 1; i < *argc; i++) {
        const char *a = argv[i];
        if (!ended && !strcmp(a, "--")) {
            ended = 1;
            continue;
        }
        if (!ended && (!strcmp(a, "--help") || !strcmp(a, "-h"))) want_help = 1;
        else if (!ended && !strcmp(a, "--verbose")) g_verbose = 1;
        else if (!ended && !strcmp(a, "--full")) g_full = 1;
        else if (!ended && !strcmp(a, "--explain")) g_explain = 1;
        else argv[j++] = argv[i];
    }
    *argc = j;
    if (want_help && strcmp(argv[0], "help")) {
        argv[1] = argv[0];
        argv[0] = help;
        *argc = 2;
    }
}

/* a shell line with an option of the command line: its message and the shell's way; 1 = refused */
int cli_shell_refuses(int argc, char **argv) {
    int i;
    for (i = 0; i < argc; i++) { /* argv[0] too: `-m FILE` as a line of its own */
        const char *a = argv[i], *how;
        if (!strcmp(a, "--")) break;
        if (cli_global_kind(a) == 0 || (i > 0 && cli_command_owns(argv[0], a))) continue;
        if (!strcmp(a, "--verbose") || !strcmp(a, "--full") || !strcmp(a, "--explain") || !strcmp(a, "--help") ||
            !strcmp(a, "-h") || !strcmp(a, "--ascii"))
            continue; /* every command's */
        if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            if (!strcmp(argv[0], "train") || !strcmp(argv[0], "new")) continue; /* this run's device */
            how = "in the shell use `set device D`";
        } else if (!strcmp(a, "-m") || !strcmp(a, "--model")) {
            how = "in the shell use `load FILE`";
        } else if (!strcmp(a, "-o") || !strcmp(a, "--output")) {
            how = "in the shell use `save FILE`";
        } else if (!strcmp(a, "--project")) {
            how = "in the shell use `project use NAME`";
        } else {
            how = "start the shell with it: neuromz OPTION";
        }
        fprintf(stderr, "error: %s is for the command line\nhint: %s\n", a, how);
        return 1;
    }
    return 0;
}
