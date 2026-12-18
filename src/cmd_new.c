/* cmd_new.c — `new`: build a network from an input shape and layer specs,
 * or from a preset (a file of these arguments), and explain every choice in one line.
 *
 * The grammar and the explanations live in the library
 * (nmz_model_new), so the program and neuromz-server
 * build the same model in the same words; this file adds what belongs to
 * the program: --device, the device line, and the note about -o. The
 * grammar is listed in `help new TYPE` and in the library's docs/FORMATS.md. */
#include "cli.h"
#include "nmzp.h" /* nmzp_sha256_hex: the presets' hashes */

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

/* a model's summary as `new` prints it: a text model in one line, others in two */
void cli_print_net_summary(nmz_net *net) {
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

/* -------------------------------------------------------------- presets
 *
 * A preset is a file of `new`'s arguments, one per line ('#' lines are comments: what the preset is for, and why
 * each choice), NAME.preset in the presets folder next to client.conf. The presets shipped with the program
 * (presets/NAME.preset, built in: cli_shipped_presets) are copied there the first time a preset is needed; from then
 * on the folder is the user's: edit, delete or add presets. A copy the user did not edit follows a newer program;
 * an edited one is kept, and a line says when another version ships; `preset restore [NAME]` writes them again. */

#if defined(_WIN32)
#define PRESET_SEP '\\'
#else
#define PRESET_SEP '/'
#endif
#define PRESET_MARKER ".shipped" /* the shipped presets as last written here: NAME SHA-256 */

/* the folder of the presets: "presets" next to client.conf (NEUROMZ_CLIENT_CONFIG's when set) */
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

/* the folder, made with its parent when missing; 0 = there */
static int presets_mkdir(void) {
    char dir[1100], parent[1100], *slash;
    presets_dir(dir, sizeof dir);
    snprintf(parent, sizeof parent, "%s", dir);
    if ((slash = strrchr(parent, PRESET_SEP)) != NULL) {
        *slash = '\0';
        cli_mkdir(parent);
    }
    return cli_mkdir(dir);
}

static int write_text(const char *path, const char *text) {
    FILE *f = cli_fopen(path, "wb");
    if (!f) return 1;
    fputs(text, f);
    return fclose(f) != 0;
}

/* The marker file records, for each shipped preset, the SHA-256 of the text the program last wrote here
 * ("NAME SHA256" lines). With it a copy is known unedited (its text hashes to the record), so it follows the
 * program's newer version; an edited copy is kept; a preset deleted after it was written stays deleted. */
#define MAX_SHIPPED 64
typedef struct shipped_rec {
    char name[80], sha[65];
} shipped_rec;

static void marker_path(char *out, size_t n) {
    char dir[1100];
    presets_dir(dir, sizeof dir);
    snprintf(out, n, "%s%c%s", dir, PRESET_SEP, PRESET_MARKER);
}

/* the records (0 when the marker has none); -1: no marker */
static int marker_read(shipped_rec *r, int max) {
    char path[1200], line[256];
    FILE *f;
    int n = 0;
    marker_path(path, sizeof path);
    if (!(f = cli_fopen(path, "rb"))) return -1;
    while (n < max && fgets(line, sizeof line, f))
        if (line[0] != '#' && sscanf(line, "%79s %64s", r[n].name, r[n].sha) == 2 && strlen(r[n].sha) == 64) n++;
    fclose(f);
    return n;
}

static int marker_write(const shipped_rec *r, int n) {
    char path[1200];
    FILE *f;
    int i;
    marker_path(path, sizeof path);
    if (!(f = cli_fopen(path, "wb"))) return cli_fail("cannot write %s", path);
    fputs("# The presets shipped with neuromz, as last written here (NAME SHA-256): an unedited copy follows a newer\n"
          "# program; `neuromz preset restore [NAME]` writes them again.\n",
          f);
    for (i = 0; i < n; i++) fprintf(f, "%s %s\n", r[i].name, r[i].sha);
    return fclose(f) != 0 ? cli_fail("cannot write %s", path) : 0;
}

static shipped_rec *record_of(shipped_rec *r, int n, const char *name) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(r[i].name, name)) return &r[i];
    return NULL;
}

/* the SHA-256 of a file's bytes; 1 when it cannot be read */
static int file_sha(const char *path, char hex[65]) {
    FILE *f = cli_fopen(path, "rb");
    char *buf = NULL;
    size_t len = 0, cap = 0, m;
    if (!f) return 1;
    for (;;) {
        if (len + 4096 > cap) {
            char *g = realloc(buf, cap = cap ? 2 * cap : 8192);
            if (!g) {
                free(buf);
                fclose(f);
                return 1;
            }
            buf = g;
        }
        m = fread(buf + len, 1, 4096, f);
        len += m;
        if (m < 4096) break;
    }
    fclose(f);
    nmzp_sha256_hex(buf, len, hex);
    free(buf);
    return 0;
}

/* the index of a shipped preset, or -1 (the user's own) */
static int shipped_index(const char *name) {
    int i;
    for (i = 0; cli_shipped_presets[i].name; i++)
        if (!strcmp(cli_shipped_presets[i].name, name)) return i;
    return -1;
}

/* an edited copy of a shipped preset while the program ships another version: 1 */
static int newer_shipped(const char *name) {
    shipped_rec r[MAX_SHIPPED];
    char path[1200], have[65], now[65];
    int i = shipped_index(name), n = marker_read(r, MAX_SHIPPED);
    const shipped_rec *rec;
    if (i < 0) return 0;
    preset_path(name, path, sizeof path);
    if (file_sha(path, have)) return 0;
    nmzp_sha256_hex(cli_shipped_presets[i].text, strlen(cli_shipped_presets[i].text), now);
    rec = n > 0 ? record_of(r, n, name) : NULL;
    return strcmp(have, now) && (!rec || strcmp(rec->sha, now));
}

/* the one line said where an edited preset is used while a newer shipped version exists */
static void say_newer_shipped(const char *name) {
    if (newer_shipped(name))
        fprintf(stderr, "note: preset %s is your edited copy; the program ships another version (`preset restore %s` "
                        "writes it, replacing yours)\n",
                name, name);
}

/* The folder in step with the program's presets, before any preset command: a shipped preset that is not here
 * and was never written here is written (all of them the first time); an unedited copy of an older shipped
 * version is updated (said in one line); an edited copy is kept. restore: every shipped preset (or `only`) is
 * written whatever is there. *n_written: how many were written. */
static int presets_sync(int restore, const char *only, int *n_written) {
    shipped_rec r[MAX_SHIPPED];
    char dir[1100], path[1200], have[65], now[65];
    int i, n, changed = 0;
    *n_written = 0;
    presets_dir(dir, sizeof dir);
    if (presets_mkdir()) return cli_fail("cannot make the presets folder %s", dir);
    n = marker_read(r, MAX_SHIPPED);
    if (n < 0) { /* the first time: every shipped preset */
        n = 0;
        restore = 1;
        changed = 1;
    }
    for (i = 0; cli_shipped_presets[i].name; i++) {
        const char *name = cli_shipped_presets[i].name, *text = cli_shipped_presets[i].text;
        shipped_rec *rec = record_of(r, n, name);
        int here, write;
        if (only && strcmp(only, name)) continue;
        preset_path(name, path, sizeof path);
        nmzp_sha256_hex(text, strlen(text), now);
        here = !file_sha(path, have);
        if (restore) write = 1;
        else if (!here) write = !rec; /* new in this program; else deleted by the user */
        else write = rec && !strcmp(have, rec->sha) && strcmp(have, now); /* unedited, shipped differently now */
        if (write) {
            if (write_text(path, text)) return cli_fail("cannot write %s", path);
            ++*n_written;
            if (!restore && here) printf("Updated preset %s to the program's version (you had not edited it)\n", name);
        }
        if ((write || (here && !strcmp(have, now))) && (!rec || strcmp(rec->sha, now))) { /* what is here now */
            if (!rec) {
                if (n == MAX_SHIPPED) continue;
                rec = &r[n++];
                snprintf(rec->name, sizeof rec->name, "%s", name);
            }
            snprintf(rec->sha, sizeof rec->sha, "%s", now);
            changed = 1;
        }
    }
    return changed ? marker_write(r, n) : 0;
}

/* before a preset command: the folder in step with the program */
static int presets_ready(void) {
    int n;
    return presets_sync(0, NULL, &n);
}

/* a preset's arguments, one per line, without the comments (malloc'd; *n of them) and its first comment (the
 * summary, or ""); NULL when there is no such preset */
static char **preset_read(const char *name, int *n, char *summary, size_t sn) {
    char path[1200], line[4096], **v = NULL;
    FILE *f;
    int cap = 0;
    *n = 0;
    if (summary && sn) summary[0] = '\0';
    preset_path(name, path, sizeof path);
    if (!(f = cli_fopen(path, "rb"))) return NULL;
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        if (line[0] == '#') {
            if (summary && sn && !summary[0]) snprintf(summary, sn, "%s", line + 1 + (line[1] == ' '));
            continue;
        }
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

void cli_args_free(cli_args *a) {
    preset_free(a->own, a->n_own);
    free(a->argv);
    memset(a, 0, sizeof *a);
}

int cli_preset_args(int argc, char **argv, cli_args *out) {
    int i, k, at = -1;
    memset(out, 0, sizeof *out);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--preset")) {
            if (at >= 0) return cli_fail("one --preset at a time%s", "");
            if (i + 1 >= argc) return cli_fail("--preset needs a name (`preset list`)%s", "");
            at = i;
        }
    if (at >= 0) {
        char dir[1100];
        for (i = 1; i < argc; i++) /* a value that follows no option is an input or a layer: the preset's own */
            if (i != at && i != at + 1 && argv[i][0] != '-' && (i == 1 || argv[i - 1][0] != '-' || i - 1 == at + 1)) {
                char msg[300];
                snprintf(msg, sizeof msg, "--preset %s brings the input and the layers; add options only (got '%s')",
                         argv[at + 1], argv[i]);
                return cli_fail("%s", msg);
            }
        presets_dir(dir, sizeof dir);
        if (!preset_name_ok(argv[at + 1]))
            return cli_fail("'%s' is not a preset name (letters, digits, . _ -; at most 64)", argv[at + 1]);
        if (presets_ready()) return 1;
        say_newer_shipped(argv[at + 1]);
        if (!(out->own = preset_read(argv[at + 1], &out->n_own, NULL, 0))) {
            char msg[1400];
            snprintf(msg, sizeof msg, "no preset named '%s' in %s", argv[at + 1], dir);
            return cli_fail_hint("%s", msg, "`preset list` names them; `preset restore` writes the shipped ones again");
        }
        for (k = 0; k < out->n_own; k++)
            if (!strcmp(out->own[k], "--preset")) {
                cli_args_free(out);
                return cli_fail("preset '%s' names another --preset: a preset holds `new`'s own arguments", argv[at + 1]);
            }
    }
    if (!(out->argv = calloc((size_t)argc + (size_t)out->n_own + 1, sizeof *out->argv))) {
        cli_args_free(out);
        return cli_fail("out of memory%s", NULL);
    }
    out->argv[out->argc++] = argv[0];
    for (k = 0; k < out->n_own; k++) out->argv[out->argc++] = out->own[k]; /* the preset's, then the command's own */
    for (i = 1; i < argc; i++) {
        if (i == at) {
            i++;
            continue;
        }
        out->argv[out->argc++] = argv[i];
    }
    if (at >= 0 && cli_verbose()) printf("(preset %s: %d argument%s)\n", argv[at + 1], out->n_own, out->n_own == 1 ? "" : "s");
    return 0;
}

#define PRESET_USAGE "usage: preset list | preset show NAME | preset save NAME ARGS... | preset delete NAME | preset restore [NAME]"

int cmd_preset(cli_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list";
    char path[1200], dir[1100], summary[300];
    (void)st;
    presets_dir(dir, sizeof dir);
    if (!strcmp(sub, "restore")) { /* every shipped preset, or one, written again */
        int n = 0, i;
        const char *only = argc > 2 ? argv[2] : NULL;
        if (argc > 3) return cli_fail("usage: preset restore [NAME]  (writes the shipped presets, or one, again)%s", "");
        if (only && shipped_index(only) < 0)
            return cli_fail("'%s' is not a preset shipped with the program (`preset list`)", only);
        if (presets_sync(1, only, &n)) return 1;
        printf("Restored %d shipped preset%s in %s:", n, n == 1 ? "" : "s", dir);
        cli_json_begin_arr("restored");
        for (i = 0; cli_shipped_presets[i].name; i++) {
            if (only && strcmp(only, cli_shipped_presets[i].name)) continue;
            printf(" %s", cli_shipped_presets[i].name);
            cli_json_str(NULL, cli_shipped_presets[i].name);
        }
        cli_json_end_arr();
        printf("\n");
        return 0;
    }
    if (presets_ready()) return 1;
    if (!strcmp(sub, "list")) {
        char pattern[1200], **files = NULL;
        int nf = 0, i;
        snprintf(pattern, sizeof pattern, "%s%c*.preset", dir, PRESET_SEP);
        if (cli_glob(pattern, &files, &nf)) nf = 0;
        printf("Presets (%s): %d\n", dir, nf);
        cli_json_begin_arr("presets");
        for (i = 0; i < nf; i++) {
            const char *b = strrchr(files[i], PRESET_SEP) ? strrchr(files[i], PRESET_SEP) + 1 : files[i];
            char name[80], line[600] = "";
            char **v;
            int n = 0, k;
            snprintf(name, sizeof name, "%.*s", (int)(strlen(b) > 7 ? strlen(b) - 7 : 0), b);
            v = preset_read(name, &n, summary, sizeof summary);
            for (k = 0; k < n && strlen(line) < 500; k++)
                snprintf(line + strlen(line), sizeof line - strlen(line), "%s%s", k ? " " : "", v[k]);
            {
                int newer = newer_shipped(name);
                printf("  %-20s %s%s\n", name, summary[0] ? summary : line,
                       newer ? "  (edited; the program ships another version)" : "");
                cli_json_begin_obj(NULL);
                cli_json_str("name", name);
                cli_json_str("summary", summary);
                cli_json_str("args", line);
                cli_json_bool("newer_shipped", newer);
            }
            cli_json_end_obj();
            preset_free(v, n);
            free(files[i]);
        }
        free(files);
        cli_json_end_arr();
        printf("  (`preset show NAME`: its arguments; `new --preset NAME [more options]` builds it)\n");
        return 0;
    }
    if (argc < 3) return cli_fail(PRESET_USAGE "%s", "");
    if (!preset_name_ok(argv[2])) return cli_fail("'%s' is not a preset name (letters, digits, . _ -; at most 64)", argv[2]);
    preset_path(argv[2], path, sizeof path);
    if (!strcmp(sub, "show")) {
        int n = 0, k;
        char **v = preset_read(argv[2], &n, summary, sizeof summary);
        if (!v) return cli_fail("no preset named '%s' (`preset list`)", argv[2]);
        say_newer_shipped(argv[2]);
        if (summary[0]) printf("%s: %s\n", argv[2], summary);
        printf("new --preset %s =", argv[2]);
        for (k = 0; k < n; k++) printf(strpbrk(v[k], " \t\"") ? " \"%s\"" : " %s", v[k]);
        printf("\n");
        if (cli_verbose()) { /* the file itself: the reason for each choice */
            FILE *f = cli_fopen(path, "rb");
            char line[4096];
            printf("--- %s\n", path);
            while (f && fgets(line, sizeof line, f)) fputs(line, stdout);
            if (f) fclose(f);
        }
        { /* the training settings the model gets: built here, quietly (a preset's data file must be at hand) */
            nmz_model_env env;
            nmz_net *net = NULL;
            memset(&env, 0, sizeof env);
            printf("  training     ");
            if (nmz_model_new(n, v, &env, &net) == NMZ_OK) cli_print_train_settings(net, cli_full());
            else printf("not shown: the model cannot be built here (%s)\n", nmz_last_error());
            nmz_net_free(net);
        }
        cli_json_str("summary", summary);
        cli_json_begin_arr("args");
        for (k = 0; k < n; k++) cli_json_str(NULL, v[k]);
        cli_json_end_arr();
        preset_free(v, n);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (cli_remove_file(path)) return cli_fail("no preset named '%s' (`preset list`)", argv[2]);
        printf("Deleted preset %s\n", argv[2]);
        return 0;
    }
    if (!strcmp(sub, "save")) {
        FILE *f;
        int k;
        if (argc < 4) return cli_fail("usage: preset save NAME ARGS...  (the arguments of `new`, e.g. 2 8:relu 1 --loss bce)%s", "");
        for (k = 3; k < argc; k++)
            if (!strcmp(argv[k], "--preset")) return cli_fail("a preset is made of `new`'s own arguments, not another --preset%s", "");
        if (presets_mkdir() || !(f = cli_fopen(path, "wb"))) return cli_fail("cannot write %s", path);
        for (k = 3; k < argc; k++) fprintf(f, "%s\n", argv[k]);
        if (fclose(f)) return cli_fail("cannot write %s", path);
        printf("Saved preset %s (%d argument%s): `new --preset %s` builds it\n", argv[2], argc - 3, argc - 3 == 1 ? "" : "s",
               argv[2]);
        return 0;
    }
    return cli_fail(PRESET_USAGE " (got '%s')", sub);
}

/* --name NAME: the model's file, NAME.nmz (NAME as a server's model names are: letters, digits, . _ -) */
static int named_file(const char *name, int overwrite, char *path, size_t n) {
    size_t len = strlen(name);
    int has_ext = len > 4 && !strcmp(name + len - 4, ".nmz");
    char base[80];
    snprintf(base, sizeof base, "%.*s", (int)(has_ext ? len - 4 : len), name);
    if (len >= sizeof base || !nmzp_name_valid(base))
        return cli_fail("'%s' is not a valid model name (letters, digits, . _ -; at most 64)", name);
    snprintf(path, n, "%s.nmz", base);
    if (!overwrite && cli_file_exists(path))
        return cli_fail("a model of that name exists here (%s): --overwrite replaces it", path);
    return 0;
}

int cmd_new(cli_state *st, int argc, char **argv) {
    char **av, path[96] = "";
    cli_args pa;
    new_ctx c;
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_status s;
    int i, n = 0, overwrite = 0;
    const char *name = NULL;
    if (cli_preset_args(argc, argv, &pa)) return 1; /* --preset NAME: the preset's arguments, then these */
    if (!(av = calloc((size_t)pa.argc + 1, sizeof *av))) {
        cli_args_free(&pa);
        return cli_fail("out of memory%s", NULL);
    }
    for (i = 1; i < pa.argc; i++) { /* --device, --name and --overwrite are the program's */
        const char *a = pa.argv[i];
        if (!strcmp(a, "--name") || !strncmp(a, "--name=", 7)) { /* the model's name: its file, NAME.nmz */
            if (!(name = a[6] == '=' ? a + 7 : cli_opt_value(pa.argc, pa.argv, &i))) {
                free(av);
                cli_args_free(&pa);
                return 1;
            }
            continue;
        }
        if (!strcmp(a, "--overwrite")) {
            overwrite = 1;
            continue;
        }
        if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : cli_opt_value(pa.argc, pa.argv, &i);
            if (!v || cli_device_set(st, v, 1)) {
                free(av);
                cli_args_free(&pa);
                return 1;
            }
            continue;
        }
        av[n++] = pa.argv[i];
    }
    if (name && named_file(name, overwrite, path, sizeof path)) {
        free(av);
        cli_args_free(&pa);
        return 1;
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
    cli_args_free(&pa);
    if (s != NMZ_OK) {
        if (!c.reported && nmz_last_error()[0]) fprintf(stderr, "error: %s\n", nmz_last_error());
        return 1;
    }
    if (path[0] && nmz_net_save(net, path) != NMZ_OK) { /* a named model exists from the start, as on a server */
        char why[600];
        snprintf(why, sizeof why, "%s: %s", path, nmz_last_error());
        nmz_net_free(net);
        return cli_fail("cannot write %s", why);
    }
    cli_replace_net(st, net, path[0] ? path : NULL);
    cli_print_net_summary(net);
    if (path[0]) {
        printf("Saved to %s (`save` writes it again)\n", path);
        cli_json_file(path);
    } else if (st->oneshot && !st->output) {
        printf("(not saved: add -o FILE or --name NAME to keep it)\n");
    }
    return 0;
}
