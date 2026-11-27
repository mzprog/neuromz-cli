/* cmd_new.c — `new`: build a network from an input shape and layer specs,
 * or from a preset, and explain every choice in one line.
 *
 * The grammar, the presets and the explanations live in the library
 * (nmz_model_new, since library 2.2.0), so the program and neuromz-server
 * build the same model in the same words; this file adds what belongs to
 * the program: --device, the device line, and the note about -o. The
 * grammar is listed in `help new` and in the library's DESIGN §8. */
#include "cli.h"

#include <stdlib.h>
#include <string.h>

typedef struct new_ctx {
    cli_state *st;
    int reported; /* the device check printed its own error */
} new_ctx;

static void print_line(const char *line, void *user) {
    (void)user;
    printf("%s\n", line);
}

static int device_ready(void *user) {
    new_ctx *c = (new_ctx *)user;
    if (cli_device_apply(c->st)) {
        c->reported = 1;
        return 1;
    }
    return 0;
}

static void device_line(void *user) {
    new_ctx *c = (new_ctx *)user;
    char dv[16], dwhy[320], line[1024];
    const char *dtag;
    cli_device_describe(c->st, dv, sizeof dv, &dtag, dwhy, sizeof dwhy);
    nmz_model_format(line, sizeof line, "device", dv, dtag, dwhy);
    printf("%s\n", line);
}

int cmd_new(cli_state *st, int argc, char **argv) {
    char **av = calloc((size_t)argc + 1, sizeof *av);
    new_ctx c;
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_status s;
    int i, n = 0;
    if (!av) return cli_fail("out of memory%s", NULL);
    for (i = 1; i < argc; i++) { /* --device is the program's: the session's device from now on */
        const char *a = argv[i];
        if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : cli_opt_value(argc, argv, &i);
            if (!v || cli_device_set(st, v, 1)) {
                free(av);
                return 1;
            }
            continue;
        }
        av[n++] = argv[i];
    }
    c.st = st;
    c.reported = 0;
    memset(&env, 0, sizeof env);
    env.print = print_line;
    env.user = &c;
    env.ready = device_ready;
    env.after_settings = device_line;
    s = nmz_model_new(n, av, &env, &net);
    free(av);
    if (s != NMZ_OK) {
        if (!c.reported && nmz_last_error()[0]) fprintf(stderr, "error: %s\n", nmz_last_error());
        return 1;
    }
    cli_replace_net(st, net, NULL);
    if (st->oneshot && !st->output) printf("(not saved: add -o FILE to keep it)\n");
    return 0;
}
