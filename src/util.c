/* util.c — helpers shared by the CLI commands: errors, number parsing,
 * training options, and dataset resolution (CSV, IDX, "mnist"). */
#include "cli.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

int cli_fail(const char *fmt, const char *arg) {
    fputs("error: ", stderr);
    fprintf(stderr, fmt, arg ? arg : "");
    fputc('\n', stderr);
    return 1;
}

int cli_lib_fail(const char *what) {
    fprintf(stderr, "error: %s: %s\n", what, nmz_last_error());
    return 1;
}

int cli_need_net(cli_state *st) {
    if (st->net) return 1;
    fprintf(stderr, "error: no network loaded. Create one with `new 2 4 1` (or `new --preset mnist-cnn`) "
                    "or open one with `load FILE`.\n");
    return 0;
}

int cli_parse_int(const char *s, long lo, long hi, long *out) {
    char *end;
    long v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtol(s, &end, 10);
    if (*end || errno || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

int cli_parse_u64(const char *s, uint64_t *out) {
    char *end;
    unsigned long long v;
    if (!s || !*s || *s == '-') return 0;
    errno = 0;
    v = strtoull(s, &end, 10);
    if (*end || errno) return 0;
    *out = (uint64_t)v;
    return 1;
}

int cli_parse_double(const char *s, double *out) {
    char *end;
    double v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

int cli_is_option(const char *s) { return s[0] == '-' && s[1] == '-'; }

const char *cli_opt_value(int argc, char **argv, int *i) {
    if (*i + 1 >= argc) {
        cli_fail("option %s needs a value", argv[*i]);
        return NULL;
    }
    return argv[++*i];
}

char *cli_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

void cli_set_path(cli_state *st, const char *path) {
    char *p = path ? cli_strdup(path) : NULL;
    free(st->path);
    st->path = p;
}

void cli_replace_net(cli_state *st, nmz_net *net, const char *path) {
    if (st->net && st->dirty && st->interactive)
        printf("(the previous network had unsaved changes; it was discarded)\n");
    cli_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = net;
    cli_set_path(st, path);
    st->dirty = path == NULL;
}

void cli_print_train_config(const nmz_train_opts *o) {
    char line[600];
    nmz_train_describe(o, line, sizeof line); /* the library's wording */
    printf("%s\n", line);
}

/* returns 1 if consumed, 0 if not a training option, -1 on a bad value
 * (the parser is the library's, shared with neuromz-server) */
int cli_train_option(int argc, char **argv, int *i, nmz_train_opts *o, unsigned *mask) {
    int r = nmz_train_option(argc, argv, i, o, mask);
    if (r < 0) fprintf(stderr, "error: %s\n", nmz_last_error());
    return r;
}

/* ------------------------------------------------------------------ data */

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

static int file_exists(const char *p) {
    FILE *f = cli_fopen(p, "rb");
    if (f) fclose(f);
    return f != NULL;
}

static int check_fit(cli_state *st, const char *spec, int inputs_only, nmz_dataset **out);

/* "mnist", "mnist:train", "mnist:test", "cifar10", "cifar10:train",
 * "cifar10:test", an IDX image file (labels found by name), or a CSV file. */
int cli_load_data(cli_state *st, const char *spec, int want_test, int limit, int header, int seq_len,
                  nmz_dataset **out) {
    nmz_status s;
    *out = NULL;
    if (st->net && nmz_net_is_sequence(st->net)) { /* text: the model's vocabulary (or tokenizer) and item mode */
        nmz_text_opts to = nmz_text_defaults();
        const nmz_vocab *v = nmz_net_vocab(st->net);
        to.bpe = nmz_net_tokenizer(st->net);
        if (!v && !to.bpe) return cli_fail("this sequence model has no vocabulary or tokenizer%s", NULL);
        to.vocab = v;
        to.items = v ? v->items : 0;
        to.seq_len = seq_len > 0 ? seq_len : nmz_net_train_config(st->net)->seq_len > 0 ? nmz_net_train_config(st->net)->seq_len : 64;
        if (nmz_dataset_load_text(out, spec, &to) != NMZ_OK) return cli_lib_fail("cannot read text");
        if ((*out)->invalid_utf8)
            fprintf(stderr, "warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
        if (limit > 0) nmz_dataset_truncate(*out, limit);
        return 0;
    }
    if (!strcmp(spec, "mnist") || !strcmp(spec, "mnist:train") || !strcmp(spec, "mnist:test")) {
        char dirb[960]; /* room for the file names after it in the 1024 of a path */
        const char *dir = cli_env_utf8("NEUROMZ_DATA", dirb, sizeof dirb) ? NULL : dirb; /* UTF-8 */
        int test = !strcmp(spec, "mnist:test") || (!strcmp(spec, "mnist") && want_test);
        char img[1024], lab[1024];
        if (!dir || !*dir) dir = "data";
        snprintf(img, sizeof img, "%s/%s-images-idx3-ubyte", dir, test ? "t10k" : "train");
        snprintf(lab, sizeof lab, "%s/%s-labels-idx1-ubyte", dir, test ? "t10k" : "train");
        if (!file_exists(img) || !file_exists(lab)) {
            fprintf(stderr, "error: MNIST not found in %s/ — run `cmake --build build --target data` (downloads ~11 MB, verifies checksums)\n", dir);
            return 1;
        }
        s = nmz_dataset_load_idx(out, img, lab, limit);
    } else if (!strcmp(spec, "cifar10") || !strcmp(spec, "cifar10:train") || !strcmp(spec, "cifar10:test")) {
        char dirb[960]; /* room for the file names after it in the 1024 of a path */
        const char *dir = cli_env_utf8("NEUROMZ_DATA", dirb, sizeof dirb) ? NULL : dirb; /* UTF-8 */
        int test = !strcmp(spec, "cifar10:test") || (!strcmp(spec, "cifar10") && want_test), i, n = test ? 1 : 5;
        char paths[5][1024];
        const char *pp[5];
        if (!dir || !*dir) dir = "data";
        for (i = 0; i < n; i++) {
            if (test) snprintf(paths[i], sizeof paths[i], "%s/cifar-10-batches-bin/test_batch.bin", dir);
            else snprintf(paths[i], sizeof paths[i], "%s/cifar-10-batches-bin/data_batch_%d.bin", dir, i + 1);
            pp[i] = paths[i];
            if (!file_exists(paths[i])) {
                fprintf(stderr, "error: CIFAR-10 not found in %s/cifar-10-batches-bin/ — run `cmake --build build --target "
                                "data-cifar10` (downloads ~163 MB, verifies checksums)\n", dir);
                return 1;
            }
        }
        s = nmz_dataset_load_cifar10(out, pp, n, limit);
    } else if (ends_with(spec, "idx3-ubyte")) {
        char *lab = cli_strdup(spec), *p;
        if (!lab) return cli_fail("out of memory%s", NULL);
        p = strstr(lab, "images-idx3-ubyte");
        if (!p) {
            free(lab);
            return cli_fail("cannot guess the labels file for '%s' (expected a name like train-images-idx3-ubyte)", spec);
        }
        memcpy(p, "labels-idx1-ubyte", 17);
        s = nmz_dataset_load_idx(out, spec, lab, limit);
        free(lab);
    } else {
        nmz_csv_opts co = nmz_csv_defaults();
        co.n_inputs = st->net ? nmz_net_input_size(st->net) : 0;
        co.header = header;
        s = nmz_dataset_load_csv(out, spec, &co);
        if (s == NMZ_OK && limit > 0) nmz_dataset_truncate(*out, limit);
    }
    if (s != NMZ_OK) return cli_lib_fail("cannot read data");
    return check_fit(st, spec, 0, out);
}

/* the data fits the network: its inputs, and the targets its loss reads */
static int check_fit(cli_state *st, const char *spec, int inputs_only, nmz_dataset **out) {
    if (st->net && ((*out)->n_inputs != nmz_net_input_size(st->net) ||
                    (!inputs_only && (*out)->n_outputs != nmz_net_target_size(st->net)))) {
        if (nmz_net_target_size(st->net) != nmz_net_output_size(st->net))
            fprintf(stderr, "error: %s has %d input(s) and %d target value(s) per sample, but the network has %d "
                            "input(s) and its loss (%d outputs) reads %d target(s)\n",
                    spec, (*out)->n_inputs, (*out)->n_outputs, nmz_net_input_size(st->net), nmz_net_output_size(st->net),
                    nmz_net_target_size(st->net));
        else
            fprintf(stderr, "error: %s has %d input(s) and %d target value(s) per sample%s, but the network has %d "
                            "input(s) and %d output(s)\n",
                    spec, (*out)->n_inputs, (*out)->n_outputs, (*out)->n_classes ? " (one-hot classes)" : "",
                    nmz_net_input_size(st->net), nmz_net_output_size(st->net));
        nmz_dataset_free(*out);
        *out = NULL;
        return 1;
    }
    return 0;
}

/* the first words of a training summary, the same locally and remotely
 * (C24): "Early stop" only when patience ended the run before the epoch
 * limit; a run that reaches the limit says so, with the epoch it kept.
 * target: the loss target (NaN: not known, 0: none). */
void cli_print_train_head(int cancelled, int converged, int early, long epochs, long best, double loss, double target) {
    if (cancelled)
        printf("Cancelled after %ld epoch(s): loss %.6g, ", epochs, loss);
    else if (converged)
        printf("Converged after %ld epoch(s): loss %.6g <= target %g, ", epochs, loss, target);
    else if (early)
        printf("Early stop after %ld epoch(s) (no better validation loss since epoch %ld): kept the weights of epoch %ld, "
               "loss %.6g, ", epochs, best, best, loss);
    else if (best > 0 && best < epochs)
        printf("Finished %ld epoch(s) (the epoch limit): kept the weights of epoch %ld (best validation loss), loss %.6g, ",
               epochs, best, loss);
    else if (target > 0)
        printf("Stopped at the epoch limit (%ld): loss %.6g > target %g, ", epochs, loss, target);
    else
        printf("Finished %ld epoch(s): loss %.6g, ", epochs, loss);
}

/* --groups SPEC or @FILE (one NAME=COLUMNS per line; blank lines and
 * lines starting with # skipped): *out = the groups joined by ';' for a
 * file, NULL for a spec given as it is (C26). 0 = ok */
int cli_groups_arg(const char *spec, char **out) {
    char *text, *p, *res;
    size_t n = 0, len;
    FILE *f;
    *out = NULL;
    if (spec[0] != '@') return 0;
    if (!(f = cli_fopen(spec + 1, "rb"))) return cli_fail("--groups @FILE: cannot open '%s'", spec + 1);
    fseek(f, 0, SEEK_END);
    len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    text = malloc(len + 1);
    res = malloc(len + 2);
    if (!text || !res || fread(text, 1, len, f) != len) {
        fclose(f);
        free(text);
        free(res);
        return cli_fail("--groups @FILE: cannot read '%s'", spec + 1);
    }
    fclose(f);
    text[len] = '\0';
    for (p = text; *p;) {
        char *e = strchr(p, '\n'), *a = p, *b;
        if (e) *e = '\0';
        b = a + strlen(a);
        while (*a == ' ' || *a == '\t') a++;
        while (b > a && (b[-1] == ' ' || b[-1] == '\t' || b[-1] == '\r')) b--;
        if (b > a && *a != '#') {
            if (n) res[n++] = ';';
            memcpy(res + n, a, (size_t)(b - a));
            n += (size_t)(b - a);
        }
        p = e ? e + 1 : b + strlen(b);
    }
    res[n] = '\0';
    free(text);
    if (!n) {
        free(res);
        return cli_fail("--groups @FILE: '%s' has no groups (NAME=COLUMNS, one per line)", spec + 1);
    }
    *out = res;
    return 0;
}

/* predict --rows FILE|-: rows of numbers, one sample per line (commas or
 * spaces between them; blank lines skipped), each of n_in values (C23) */
int cli_read_rows(const char *path, int n_in, float **out, int *n_rows) {
    FILE *f = !strcmp(path, "-") ? stdin : cli_fopen(path, "r");
    char *line;
    float *x = NULL;
    int n = 0, cap = 0, lineno = 0;
    *out = NULL;
    *n_rows = 0;
    if (!f) return cli_fail("cannot open '%s'", path);
    while ((line = cli_read_line(f)) != NULL) {
        char *p = line, *end;
        int k = 0;
        lineno++;
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (!*p) {
            free(line);
            continue;
        }
        if (n == cap) {
            float *nx = realloc(x, (size_t)(cap = cap ? cap * 2 : 256) * (size_t)n_in * sizeof *nx);
            if (!nx) {
                free(line);
                free(x);
                if (f != stdin) fclose(f);
                return cli_fail("out of memory for the rows of %s", path);
            }
            x = nx;
        }
        while (*p) {
            double v = strtod(p, &end);
            if (end == p || k == n_in) {
                fprintf(stderr, "error: %s:%d: expected %d number%s on a line (the model's inputs)%s\n", path, lineno, n_in, CLI_S(n_in),
                        end == p ? ", found something else" : ", found more");
                free(line);
                free(x);
                if (f != stdin) fclose(f);
                return 1;
            }
            x[(size_t)n * n_in + k++] = (float)v;
            p = end;
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == ';' || *p == '\r') p++;
        }
        free(line);
        if (k != n_in) {
            fprintf(stderr, "error: %s:%d: %d number%s, the model takes %d\n", path, lineno, k, CLI_S(k), n_in);
            free(x);
            if (f != stdin) fclose(f);
            return 1;
        }
        n++;
    }
    if (f != stdin) fclose(f);
    *out = x;
    *n_rows = n;
    return 0;
}

/* ------------------------------------------- columns, windows, binary data */

void cli_data_defaults(cli_data_opts *d) {
    memset(d, 0, sizeof *d);
    d->header = -1;
    d->win = nmz_window_defaults();
}

int cli_data_used(const cli_data_opts *d) { return d->inputs || d->targets || d->windowed; }

/* 1 consumed, 0 not a data option, -1 a bad value */
int cli_data_option(int argc, char **argv, int *i, cli_data_opts *d) {
    const char *a = argv[*i], *v;
    long n;
    if (!strcmp(a, "--inputs") || !strcmp(a, "--targets") || !strcmp(a, "--scale-columns") || !strcmp(a, "--scale-ref") ||
        !strcmp(a, "--series") || !strcmp(a, "--scale-only") || !strcmp(a, "--window-rows") || !strcmp(a, "--val-window-rows")) {
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--inputs")) d->inputs = v;
        else if (!strcmp(a, "--targets")) d->targets = v;
        else if (!strcmp(a, "--scale-columns")) d->win.scale_columns = v;
        else if (!strcmp(a, "--scale-ref")) d->win.scale_ref = v;
        else if (!strcmp(a, "--scale-only")) d->win.scale_only = v; /* C27: divided by the window's scale, no shift */
        else if (!strcmp(a, "--window-rows")) d->win.rows = v;      /* C27: the rows that end a window */
        else if (!strcmp(a, "--val-window-rows")) d->val_rows = v;  /* C43: those of the validation file */
        else d->win.series = v;
        return 1;
    }
    if (!strcmp(a, "--window") || !strcmp(a, "--stride") || !strcmp(a, "--horizon")) {
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        if (!cli_parse_int(v, !strcmp(a, "--horizon") ? 0 : 1, 1000000, &n)) {
            cli_fail("%s needs a whole number", a);
            return -1;
        }
        if (!strcmp(a, "--window")) {
            d->win.window = (int)n;
            d->windowed = 1;
        } else if (!strcmp(a, "--stride")) {
            d->win.stride = (int)n;
        } else {
            d->win.horizon = (int)n;
        }
        return 1;
    }
    if (!strcmp(a, "--window-scale")) {
        char kind[16];
        const char *colon;
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        colon = strchr(v, ':');
        snprintf(kind, sizeof kind, "%.*s", colon ? (int)(colon - v) : (int)strlen(v), v);
        if (nmz_wscale_parse(kind, &d->win.scale) != NMZ_OK) {
            fprintf(stderr, "error: %s\n", nmz_last_error());
            return -1;
        }
        if (colon) { /* minmax:LO,HI, an output range (C27) */
            char *end;
            double lo = strtod(colon + 1, &end), hi;
            if (d->win.scale != NMZ_WSCALE_MINMAX || end == colon + 1 || *end != ',' ||
                (hi = strtod(end + 1, &end), *end != '\0') || !(hi > lo)) {
                cli_fail("--window-scale minmax:LO,HI takes an output range with LO < HI (e.g. minmax:-1,1), not '%s'", v);
                return -1;
            }
            d->win.has_range = 1;
            d->win.range_lo = lo;
            d->win.range_hi = hi;
        }
        return 1;
    }
    if (!strcmp(a, "--scale-targets")) {
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        if (!strcmp(v, "none")) d->win.scale_targets = 0;
        else if (!strcmp(v, "same")) d->win.scale_targets = 1;
        else if (!strcmp(v, "diff")) d->win.scale_targets = 2;
        else if (strchr(v, ',')) d->win.target_modes = v; /* one per target (C27): the library checks them */
        else {
            cli_fail("--scale-targets is none, same (like the inputs) or diff (the scale only), or one of them per target "
                     "(M,M,...), not '%s'", v);
            return -1;
        }
        return 1;
    }
    return 0;
}

/* a whole file, NUL-terminated (*n: its bytes); NULL if it cannot be read */
char *cli_read_file(const char *path, size_t *n) {
    FILE *f = cli_fopen(path, "rb");
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (!f) return NULL;
    for (;;) {
        size_t k;
        if (len + 65536 + 1 > cap) {
            char *nb;
            cap = cap ? cap * 2 : 1 << 16;
            if (!(nb = realloc(buf, cap))) {
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = nb;
        }
        k = fread(buf + len, 1, 65536, f);
        len += k;
        if (k < 65536) break;
    }
    fclose(f);
    buf[len] = '\0';
    *n = len;
    return buf;
}

int cli_is_nmzd(const char *path) { return cli_nmzd_version(path) > 0; }

/* a .nmzd file's version (1, or 2 with float64 columns: the library's decision 215), 0 if not one */
int cli_nmzd_version(const char *path) {
    static const unsigned char magic[8] = {0x89, 'N', 'M', 'Z', 'D', '\r', '\n', 0x1a};
    unsigned char b[12];
    FILE *f = cli_fopen(path, "rb");
    size_t n;
    if (!f) return 0;
    n = fread(b, 1, sizeof b, f);
    fclose(f);
    if (n < 8 || memcmp(b, magic, 8)) return 0;
    if (n < 12) return 1;
    return (int)((unsigned)b[8] | (unsigned)b[9] << 8 | (unsigned)b[10] << 16 | (unsigned)b[11] << 24);
}

int cli_load_data_ex(cli_state *st, const char *spec, int want_test, const cli_data_opts *d, nmz_dataset **out) {
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_table_opts to = nmz_table_defaults();
    nmz_status s;
    int special = st->net && nmz_net_is_sequence(st->net);
    *out = NULL;
    if (!strcmp(spec, "mnist") || !strncmp(spec, "mnist:", 6) || !strcmp(spec, "cifar10") || !strncmp(spec, "cifar10:", 8) ||
        ends_with(spec, "idx3-ubyte"))
        special = 1;
    if (special || (!cli_data_used(d) && !d->inputs_only && !d->want_names && !cli_is_nmzd(spec))) { /* as before */
        if (special && cli_data_used(d))
            return cli_fail("--inputs, --targets and --window are for CSV and .nmzd files, not '%s'", spec);
        return cli_load_data(st, spec, want_test, d->limit, d->header, d->seq_len, out);
    }
    if (d->windowed && !d->targets && !d->inputs)
        return cli_fail("--window needs the columns: --inputs (the features of each row) and --targets%s", NULL);
    if (nmz_table_load(&t, spec, &to) != NMZ_OK) return cli_lib_fail("cannot read data");
    sel.inputs = d->inputs;
    sel.targets = d->targets;
    sel.header = d->header;
    sel.name = spec;
    sel.inputs_only = d->inputs_only;
    if (!d->inputs && !d->targets) sel.n_inputs = st->net ? nmz_net_input_size(st->net) : 0;
    if (d->windowed) { /* one copy of the series, each batch's windows cut when needed (library 223) */
        nmz_window_opts w = d->win;
        w.lazy = 1;
        s = nmz_table_windows(t, &sel, &w, out);
    }
    else s = nmz_table_dataset(t, &sel, out);
    nmz_table_free(t);
    if (s != NMZ_OK) return cli_lib_fail("cannot read data");
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    return check_fit(st, spec, d->inputs_only && (*out)->n_outputs == 0, out);
}

/* the files of DATA arguments: FILE, a glob pattern, or @LIST (a file of
 * paths, one per line; blank lines and # comments skipped) */
static int add_file(char ***v, int *n, int *cap, const char *s) {
    if (*n == *cap) {
        char **q = realloc(*v, (size_t)(*cap = *cap ? *cap * 2 : 16) * sizeof *q);
        if (!q) return cli_fail("out of memory%s", NULL);
        *v = q;
    }
    if (!((*v)[*n] = cli_strdup(s))) return cli_fail("out of memory%s", NULL);
    (*n)++;
    return 0;
}

static int add_spec(char ***v, int *n, int *cap, const char *a, int depth) {
    if (a[0] == '@' && a[1]) {
        FILE *f = cli_fopen(a + 1, "rb");
        char *line;
        if (!f) return cli_fail("cannot open the list %s", a + 1);
        if (depth > 0) {
            fclose(f);
            return cli_fail("a list file cannot name another list (%s)", a);
        }
        while ((line = cli_read_line(f)) != NULL) {
            char *p = line, *e;
            int r = 0;
            while (*p == ' ' || *p == '\t') p++;
            e = p + strlen(p);
            while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = '\0';
            if (*p && *p != '#') r = add_spec(v, n, cap, p, depth + 1);
            free(line);
            if (r) {
                fclose(f);
                return 1;
            }
        }
        fclose(f);
        return 0;
    }
    if (cli_has_wildcard(a) && !cli_file_exists(a)) {
        char **m = NULL;
        int k, nm = 0, r = 0;
        if (cli_glob(a, &m, &nm)) return cli_fail("cannot expand '%s'", a);
        if (nm == 0) r = cli_fail("no file matches '%s'", a);
        for (k = 0; k < nm; k++) {
            if (!r) r = add_file(v, n, cap, m[k]);
            free(m[k]);
        }
        free(m);
        return r;
    }
    return add_file(v, n, cap, a);
}

int cli_expand_files(int n_specs, char **specs, char ***out, int *n_out) {
    char **v = NULL;
    int n = 0, cap = 0, i;
    for (i = 0; i < n_specs; i++)
        if (add_spec(&v, &n, &cap, specs[i], 0)) {
            cli_free_files(v, n);
            return 1;
        }
    if (n == 0) {
        free(v);
        return cli_fail("no data files%s", NULL);
    }
    *out = v;
    *n_out = n;
    return 0;
}

void cli_free_files(char **v, int n) {
    int i;
    for (i = 0; v && i < n; i++) free(v[i]);
    free(v);
}

const char *cli_char_label(uint32_t cp, char *buf, size_t n) {
    if (cp == '\n')
        snprintf(buf, n, "%s", print_is_ascii() ? "\\n" : "⏎");
    else if (cp == ' ')
        snprintf(buf, n, "%s", print_is_ascii() ? "' '" : "␣");
    else if (cp == '\t')
        snprintf(buf, n, "\\t");
    else if (cp < 0x20 || cp == 0x7f)
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else if (cp >= 0x80 && print_is_ascii())
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else {
        char u[5];
        nmz_utf8_encode(cp, u);
        snprintf(buf, n, "%s", u);
    }
    return buf;
}

/* one output value for people: 6 significant digits, the same locally and
 * remotely (the server sends float32s; files and --json keep all 9) */
const char *cli_fmt_output(float v) {
    static char buf[4][32];
    static int k;
    char *b = buf[k++ & 3];
    snprintf(b, sizeof buf[0], "%.6g", (double)v);
    return b;
}

/* ------------------------------------------------------------ timing (C19) */

static int g_timing = -1;
static double g_t_start, g_t_last;

void cli_timing_init(void) {
    char v[8];
    g_timing = !cli_env_utf8("NEUROMZ_TIMING", v, sizeof v) && strcmp(v, "0");
    if (g_timing) g_t_start = g_t_last = cli_now();
}

int cli_timing_on(void) { return g_timing > 0; }

void cli_timing(const char *fmt, ...) {
    char what[300];
    va_list ap;
    double now;
    if (g_timing <= 0) return;
    now = cli_now();
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    {
        char line[400];
        snprintf(line, sizeof line, "timing: %.4f s (+%.4f) %s\n", now - g_t_start, now - g_t_last, what);
        cli_stderr_line(line); /* past --json's capture */
    }
    g_t_last = now;
}

/* a job's state as a phrase: "is queued", "is held", "is preparing", "is running", "has succeeded", "has failed",
 * "was cancelled", "was interrupted" (not "is succeeded") */
const char *cli_job_state_phrase(const char *state) {
    static char out[64];
    if (!strcmp(state, "succeeded") || !strcmp(state, "failed")) snprintf(out, sizeof out, "has %s", state);
    else if (!strcmp(state, "cancelled") || !strcmp(state, "interrupted")) snprintf(out, sizeof out, "was %s", state);
    else snprintf(out, sizeof out, "is %s", state);
    return out;
}

/* every row's outputs, in chunks of whole library chunks (256 rows: the same numbers as one call); the inputs
 * copied, or a lazy dataset's windows cut now (library decision 223). 0 = ok */
int cli_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y) {
    int at, chunk = 256 * 64, n_out = nmz_net_output_size(net);
    float *xb = malloc((size_t)chunk * (size_t)ds->n_inputs * sizeof *xb + 1);
    if (!xb) return -1;
    for (at = 0; at < ds->n_samples; at += chunk) {
        int b = ds->n_samples - at < chunk ? ds->n_samples - at : chunk;
        if (nmz_dataset_inputs(ds, NULL, at, b, xb) != NMZ_OK || nmz_net_predict_batch(net, xb, b, y + (size_t)at * n_out) != NMZ_OK) {
            free(xb);
            return -1;
        }
    }
    free(xb);
    return 0;
}
