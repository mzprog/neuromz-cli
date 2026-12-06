/* cmd_new.c — `new`: build a network from an input shape and layer specs,
 * or from a preset, and explain every choice in one line.
 *
 * The grammar, the presets and the explanations live in the library
 * (nmz_model_new), so the program and neuromz-server
 * build the same model in the same words; this file adds what belongs to
 * the program: --device, the device line, and the note about -o. The
 * grammar is listed in `help new` and in the library's docs/FORMATS.md. */
#include "cli.h"

#include <stdlib.h>
#include <string.h>

typedef struct new_ctx {
    cli_state *st;
    int reported; /* the device check printed its own error */
} new_ctx;

static void print_line(const char *line, void *user) {
    (void)user;
    if (cli_explain()) printf("%s\n", line); /* the library's reasons for every choice: --explain */
}

/* a new model in two lines, locally and from a server: its layers (an activation joins the layer before it,
 * the init method left out; a long stack shortened), then parameters, loss and optimizer */
void cli_print_new_summary(const char *const *descs, const char *const *types, int n, long long params, const char *loss,
                           const char *train) {
    char line[1024] = "", item[256];
    size_t len = 0;
    int i, shown = 0, items = 0;
    for (i = 0; i < n; i++) items += !(types[i] && !strcmp(types[i], "activation") && i > 0);
    for (i = 0; i < n && len + 8 < sizeof line; i++) {
        const char *d = descs[i] ? descs[i] : "?", *par = strstr(d, " (");
        size_t dl = par ? (size_t)(par - d) : strlen(d);
        int act = types[i] && !strcmp(types[i], "activation") && i > 0;
        if (act && !strncmp(d, "activation ", 11)) d += 11, dl -= 11;
        if (dl >= sizeof item) dl = sizeof item - 1;
        memcpy(item, d, dl);
        item[dl] = '\0';
        if (!act) {
            if (items > 10 && shown == 4) { /* first 4, ..., last 2 */
                int skip = items - 6, k;
                len += (size_t)snprintf(line + len, sizeof line - len, ", ... (%d more)", skip);
                for (k = i; k < n && skip > 0; k++) /* past the skipped layers and their activations */
                    if (!(types[k] && !strcmp(types[k], "activation"))) skip--;
                while (k < n && types[k] && !strcmp(types[k], "activation")) k++;
                i = k - 1;
                shown = 5;
                continue;
            }
            shown++;
        }
        len += (size_t)snprintf(line + len, sizeof line - len, "%s%s", act ? " " : len ? ", " : "", item);
    }
    if (!cli_explain()) printf("Network: %s\n", line); /* --explain: the library's lines say it all */
    {
        char opt[128];
        const char *t = train ? train : "", *comma = strchr(t, ','), *par = strstr(t, " (");
        size_t ol = strlen(t);
        if (comma && (size_t)(comma - t) < ol) ol = (size_t)(comma - t);
        if (par && (size_t)(par - t) < ol) ol = (size_t)(par - t);
        snprintf(opt, sizeof opt, "%.*s", (int)ol, t); /* the optimizer and its rate: "adam lr 0.001" */
        if (!cli_explain()) printf("%lld parameters, loss %s%s%s\n", params, loss ? loss : "?", opt[0] ? ", " : "", opt);
    }
    cli_json_int("params", params);
    cli_json_str("loss", loss);
    cli_json_begin_arr("layers");
    for (i = 0; i < n; i++) cli_json_str(NULL, descs[i]);
    cli_json_end_arr();
}

/* a text model in one line: "text 320 -> embed 64 -> block 64 -> out 96   (126,816 parameters)", locally and
 * from a server */
void cli_print_text_line(const char *line, long long params) {
    char num[40], rev[40];
    int n = 0, k = 0;
    unsigned long long p = params < 0 ? 0 : (unsigned long long)params;
    do {
        if (n && n % 3 == 0) rev[k++] = ',';
        rev[k++] = (char)('0' + p % 10);
        p /= 10;
        n++;
    } while (p && k < 38);
    for (n = 0; n < k; n++) num[n] = rev[k - 1 - n];
    num[k] = '\0';
    if (!cli_explain()) printf("%s   (%s parameters)\n", line, num);
    cli_json_str("line", line);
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
    if (!cli_explain()) return;
    char dv[16], dwhy[320], line[1024];
    const char *dtag;
    cli_device_describe(c->st, dv, sizeof dv, &dtag, dwhy, sizeof dwhy);
    nmz_model_format(line, sizeof line, "device", dv, dtag, dwhy);
    printf("%s\n", line);
}

/* ------------------------------------------------- the user's presets */

#if defined(_WIN32)
#define PRESET_SEP '\\'
#else
#define PRESET_SEP '/'
#endif

/* the folder of the user's presets: "presets" next to client.conf (NEUROMZ_CLIENT_CONFIG's when set) */
static void presets_dir(char *out, size_t n) {
    const char *env = getenv("NEUROMZ_CLIENT_CONFIG");
    char conf[1024], *slash;
    if (env && *env) snprintf(conf, sizeof conf, "%s", env);
    else cli_client_config_path(conf, sizeof conf);
    slash = strrchr(conf, '/');
#if defined(_WIN32)
    if (!slash || (strrchr(conf, '\\') && strrchr(conf, '\\') > slash)) slash = strrchr(conf, '\\');
#endif
    if (slash) *slash = '\0';
    else snprintf(conf, sizeof conf, ".");
    snprintf(out, n, "%s%cpresets", conf, PRESET_SEP);
}

static int preset_name_ok(const char *s) {
    size_t i, n = strlen(s);
    if (!n || n > 64 || s[0] == '.' || s[0] == '-') return 0;
    for (i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '-' ||
              s[i] == '_' || s[i] == '.'))
            return 0;
    return 1;
}

static void preset_path(const char *name, char *out, size_t n) {
    char dir[1100];
    presets_dir(dir, sizeof dir);
    snprintf(out, n, "%s%c%s.preset", dir, PRESET_SEP, name);
}

/* a preset's arguments, one per line (malloc'd; *n of them); NULL when there is no such preset */
static char **preset_read(const char *name, int *n) {
    char path[1200], line[4096], **v = NULL;
    FILE *f;
    int cap = 0;
    *n = 0;
    preset_path(name, path, sizeof path);
    if (!(f = cli_fopen(path, "rb"))) return NULL;
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        if (*n == cap) {
            char **g = realloc(v, (size_t)(cap = cap ? cap * 2 : 16) * sizeof *v);
            if (!g) break;
            v = g;
        }
        v[(*n)++] = cli_strdup(line);
    }
    fclose(f);
    if (!v) v = calloc(1, sizeof *v);
    return v;
}

static void preset_free(char **v, int n) {
    int i;
    for (i = 0; v && i < n; i++) free(v[i]);
    free(v);
}

#define PRESET_USAGE "usage: preset save NAME ARGS... | preset list | preset show NAME | preset delete NAME"

int cmd_preset(cli_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list";
    char path[1200], dir[1100];
    (void)st;
    presets_dir(dir, sizeof dir);
    if (!strcmp(sub, "list")) {
        char pattern[1200], **files = NULL;
        int nf = 0, i;
        snprintf(pattern, sizeof pattern, "%s%c*.preset", dir, PRESET_SEP);
        if (cli_glob(pattern, &files, &nf)) nf = 0;
        printf("Your presets (%s): %d\n", dir, nf);
        cli_json_begin_arr("presets");
        for (i = 0; i < nf; i++) {
            const char *b = strrchr(files[i], PRESET_SEP) ? strrchr(files[i], PRESET_SEP) + 1 : files[i];
            char name[80], line[600] = "";
            char **v;
            int n = 0, k;
            snprintf(name, sizeof name, "%.*s", (int)(strlen(b) > 7 ? strlen(b) - 7 : 0), b);
            v = preset_read(name, &n);
            for (k = 0; k < n && strlen(line) < 500; k++)
                snprintf(line + strlen(line), sizeof line - strlen(line), "%s%s", k ? " " : "", v[k]);
            printf("  %-20s %s\n", name, line);
            cli_json_begin_obj(NULL);
            cli_json_str("name", name);
            cli_json_str("args", line);
            cli_json_end_obj();
            preset_free(v, n);
            free(files[i]);
        }
        free(files);
        cli_json_end_arr();
        printf("  (the built-in ones: `help new`; `new --preset NAME` takes yours first)\n");
        return 0;
    }
    if (argc < 3) return cli_fail(PRESET_USAGE "%s", "");
    if (!preset_name_ok(argv[2])) return cli_fail("'%s' is not a preset name (letters, digits, . _ -; at most 64)", argv[2]);
    preset_path(argv[2], path, sizeof path);
    if (!strcmp(sub, "show")) {
        int n = 0, k;
        char **v = preset_read(argv[2], &n);
        if (!v) return cli_fail("no preset of yours named '%s' (`preset list`)", argv[2]);
        printf("new --preset %s =", argv[2]);
        for (k = 0; k < n; k++) printf(strpbrk(v[k], " \t\"") ? " \"%s\"" : " %s", v[k]);
        printf("\n");
        cli_json_begin_arr("args");
        for (k = 0; k < n; k++) cli_json_str(NULL, v[k]);
        cli_json_end_arr();
        preset_free(v, n);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (cli_remove_file(path)) return cli_fail("no preset of yours named '%s' (`preset list`)", argv[2]);
        printf("Deleted preset %s\n", argv[2]);
        return 0;
    }
    if (!strcmp(sub, "save")) {
        FILE *f;
        int k;
        char parent[1100], *slash;
        if (argc < 4) return cli_fail("usage: preset save NAME ARGS...  (the arguments of `new`, e.g. 2 8:relu 1 --loss bce)%s", "");
        for (k = 3; k < argc; k++)
            if (!strcmp(argv[k], "--preset")) return cli_fail("a preset is made of `new`'s own arguments, not another --preset%s", "");
        snprintf(parent, sizeof parent, "%s", dir);
        if ((slash = strrchr(parent, PRESET_SEP)) != NULL) {
            *slash = '\0';
            cli_mkdir(parent);
        }
        if (cli_mkdir(dir) || !(f = cli_fopen(path, "wb"))) return cli_fail("cannot write %s", path);
        for (k = 3; k < argc; k++) fprintf(f, "%s\n", argv[k]);
        if (fclose(f)) return cli_fail("cannot write %s", path);
        printf("Saved preset %s (%d argument%s): `new --preset %s` builds it\n", argv[2], argc - 3, argc - 3 == 1 ? "" : "s",
               argv[2]);
        return 0;
    }
    return cli_fail(PRESET_USAGE " (got '%s')", sub);
}

int cmd_new(cli_state *st, int argc, char **argv) {
    char **av = calloc((size_t)argc + 1, sizeof *av), **mine = NULL;
    new_ctx c;
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_status s;
    int i, n = 0, n_mine = 0;
    if (!av) return cli_fail("out of memory%s", NULL);
    for (i = 1; i + 1 < argc && !mine; i++) /* a preset of the user's wins over a built-in one of that name */
        if (!strcmp(argv[i], "--preset") && preset_name_ok(argv[i + 1]) && (mine = preset_read(argv[i + 1], &n_mine)) != NULL) {
            char **all = calloc((size_t)argc + (size_t)n_mine + 1, sizeof *all);
            int k, m = 0;
            if (!all) break;
            for (k = 0; k < n_mine; k++) all[m++] = mine[k];
            for (k = 1; k < argc; k++) {
                if (k == i) {
                    k++;
                    continue;
                }
                all[m++] = argv[k];
            }
            if (cli_verbose()) printf("(your preset %s)\n", argv[i + 1]);
            free(av);
            av = all;
            n = m;
        }
    for (i = 1; i < argc && !mine; i++) { /* --device is the program's: the session's device from now on */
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
    if (mine) { /* the --device of a user's preset run: as above */
        int k, m = 0;
        for (k = 0; k < n; k++) {
            if (!strcmp(av[k], "--device") || !strncmp(av[k], "--device=", 9)) {
                const char *v = av[k][8] == '=' ? av[k] + 9 : k + 1 < n ? av[++k] : NULL;
                if (!v || cli_device_set(st, v, 1)) {
                    free(av);
                    preset_free(mine, n_mine);
                    return 1;
                }
                continue;
            }
            av[m++] = av[k];
        }
        n = m;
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
    preset_free(mine, n_mine);
    if (s != NMZ_OK) {
        if (!c.reported && nmz_last_error()[0]) fprintf(stderr, "error: %s\n", nmz_last_error());
        return 1;
    }
    cli_replace_net(st, net, NULL);
    { /* the summary */
        int k, n_l = nmz_net_layer_count(net);
        char **descs = calloc((size_t)n_l + 1, sizeof *descs), buf[256], train[512];
        const char **types = calloc((size_t)n_l + 1, sizeof *types);
        for (k = 0; descs && types && k < n_l; k++) {
            nmz_layer_describe(nmz_net_layer(net, k), buf, sizeof buf);
            descs[k] = cli_strdup(buf);
            types[k] = nmz_layer_type(nmz_net_layer(net, k));
        }
        nmz_train_describe(nmz_net_train_config(net), train, sizeof train);
        if (nmz_net_text_line(net, buf, sizeof buf) > 0) { /* a text model: one line */
            cli_print_text_line(buf, (long long)nmz_net_param_count(net));
            cli_json_int("params", (long long)nmz_net_param_count(net));
            cli_json_str("loss", nmz_loss_name(nmz_net_loss_kind(net)));
        } else if (descs && types)
            cli_print_new_summary((const char *const *)descs, types, n_l, (long long)nmz_net_param_count(net),
                                  nmz_loss_name(nmz_net_loss_kind(net)), train);
        for (k = 0; descs && k < n_l; k++) free(descs[k]);
        free(descs);
        free(types);
    }
    if (st->oneshot && !st->output) printf("(not saved: add -o FILE to keep it)\n");
    return 0;
}
