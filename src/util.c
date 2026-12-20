/* util.c — helpers shared by the CLI commands: errors, number parsing,
 * training options, and dataset resolution (CSV, IDX, "mnist"). */
#include "cli.h"
#include "neuromz_layer.h" /* an image model's input shape */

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

/* an error and what to do instead, on two lines ("error: ...", "hint: ..."; --json: error.message, error.hint) */
int cli_fail_hint(const char *fmt, const char *arg, const char *hint) {
    cli_fail(fmt, arg);
    if (hint) fprintf(stderr, "hint: %s\n", hint);
    return 1;
}

int cli_lib_fail(const char *what) {
    fprintf(stderr, "error: %s: %s\n", what, nmz_last_error());
    return 1;
}

int cli_need_net(cli_state *st) {
    if (st->net) return 1;
    fprintf(stderr, "error: no model loaded\nhint: `load FILE`, or `new 2 4 1` to create one\n");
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

/* the configuration a run follows (the library's wording): its end rate and warm-up worked out for its
 * per_epoch batches, as training will, then where a share of the run came from */
void cli_print_train_config(const nmz_train_opts *o, long per_epoch) {
    char line[600];
    nmz_train_opts run = *o;
    long updates = per_epoch * o->max_epochs;
    int warm = o->schedule == NMZ_SCHED_WARMUP_COSINE && o->warmup_fraction > 0.0f,
        end = (o->schedule == NMZ_SCHED_COSINE || o->schedule == NMZ_SCHED_WARMUP_COSINE) && o->min_lr_fraction > 0.0f;
    nmz_train_resolve(&run, updates);
    nmz_train_describe(&run, line, sizeof line);
    printf("%s\n", line);
    if (warm)
        printf("  (warm-up: %g%% of the run's %ld updates, %ld batches per epoch x %d epochs, at least 10)\n",
               100.0 * o->warmup_fraction, updates, per_epoch, o->max_epochs);
    if (end) printf("  (end rate: %g%% of the run's rate %g)\n", 100.0 * o->min_lr_fraction, (double)o->learning_rate);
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

static int check_fit(cli_state *st, const char *spec, int inputs_only, int learn, nmz_dataset **out);
static int load_diffusion(cli_state *st, const char *spec, const cli_data_opts *d, nmz_dataset **out);
static int load_data(cli_state *st, const char *spec, int want_test, int limit, int header, int seq_len, int learn,
                     nmz_dataset **out);

int cli_is_csv(const char *path) {
    size_t n = strlen(path);
    return n > 4 && (!strcmp(path + n - 4, ".csv") || !strcmp(path + n - 4, ".CSV"));
}

/* a text model's data: a CSV of input,output rows (the columns named by in_col and out_col, default
 * "input" and "output"), a one-item-per-line text (a sequence per line) or running text (windows of
 * seq_len); rows and items are limited to the model's context window */
static int load_text(cli_state *st, const char *spec, int limit, int seq_len, const char *in_col, const char *out_col,
                     int resize, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    const nmz_vocab *v = nmz_net_vocab(st->net);
    int csv = cli_is_csv(spec);
    to.bpe = nmz_net_tokenizer(st->net);
    if (!v && !to.bpe) return cli_fail("this sequence model has no vocabulary or tokenizer%s", NULL);
    if ((in_col || out_col) && !csv)
        return cli_fail("--inputs and --targets name the columns of a CSV file of rows; '%s' is a text", spec);
    to.vocab = v;
    to.items = v ? v->items : 0;
    to.seq_len = seq_len > 0 ? seq_len : nmz_net_train_config(st->net)->seq_len > 0 ? nmz_net_train_config(st->net)->seq_len : 64;
    to.max_len = nmz_net_context_length(st->net) > 0 ? nmz_net_context_length(st->net) : 0;
    to.input_column = in_col;
    to.output_column = out_col;
    if (nmz_net_image_input(st->net, &to.image[0], &to.image[1], &to.image[2], &to.image_steps) && !csv)
        return cli_fail("an image model reads a CSV of image,text rows; '%s' is not a .csv", spec);
    if (resize && !to.image[0]) return cli_fail("--resize is for an image model's images%s", "");
    to.image_resize = resize;
    if ((csv ? nmz_dataset_load_text_csv(out, spec, &to) : nmz_dataset_load_text(out, spec, &to)) != NMZ_OK)
        return cli_lib_fail("cannot read text");
    if ((*out)->invalid_utf8)
        fprintf(stderr, "warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
    if (limit > 0) nmz_dataset_truncate(*out, limit);
    return 0;
}

/* "mnist", "mnist:train", "mnist:test", "cifar10", "cifar10:train",
 * "cifar10:test", an IDX image file (labels found by name), or a CSV file. */
int cli_load_data(cli_state *st, const char *spec, int want_test, int limit, int header, int seq_len,
                  nmz_dataset **out) {
    return load_data(st, spec, want_test, limit, header, seq_len, 0, out);
}

/* learn: training data, whose class labels a new model takes as its classes */
static int load_data(cli_state *st, const char *spec, int want_test, int limit, int header, int seq_len, int learn,
                     nmz_dataset **out) {
    nmz_status s;
    *out = NULL;
    if (st->net && nmz_net_diffusion(st->net, NULL)) { /* text,image rows */
        cli_data_opts d;
        cli_data_defaults(&d);
        d.limit = limit;
        return load_diffusion(st, spec, &d, out);
    }
    if (st->net && nmz_net_is_sequence(st->net)) { /* text: the model's vocabulary (or tokenizer) and item mode */
        nmz_text_opts to = nmz_text_defaults();
        const nmz_vocab *v = nmz_net_vocab(st->net);
        if (cli_is_csv(spec) || nmz_net_image_input(st->net, NULL, NULL, NULL, NULL))
            return load_text(st, spec, limit, seq_len, NULL, NULL, 0, out);
        to.bpe = nmz_net_tokenizer(st->net);
        if (!v && !to.bpe) return cli_fail("this sequence model has no vocabulary or tokenizer%s", NULL);
        to.vocab = v;
        to.items = v ? v->items : 0;
        to.seq_len = seq_len > 0 ? seq_len : nmz_net_train_config(st->net)->seq_len > 0 ? nmz_net_train_config(st->net)->seq_len : 64;
        to.max_len = nmz_net_context_length(st->net) > 0 ? nmz_net_context_length(st->net) : 0;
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
            char *abs = cli_abspath(dir);
            fprintf(stderr, "error: MNIST not found in %s/\nhint: " CLI_DATA_HINT("get_mnist", "data") " (~11 MB)\n",
                    abs ? abs : dir);
            free(abs);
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
                char *abs = cli_abspath(dir);
                fprintf(stderr, "error: CIFAR-10 not found in %s/cifar-10-batches-bin/\nhint: " CLI_DATA_HINT("get_cifar10", "data-cifar10") " (~163 MB)\n", abs ? abs : dir);
                free(abs);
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
        if (cli_is_nmzd(spec)) { /* a .nmzd here too (show sample without a model): its table, the CSV's rule */
            nmz_table *t = NULL;
            nmz_select sel = nmz_select_defaults();
            sel.n_inputs = co.n_inputs;
            sel.header = header;
            s = nmz_table_load(&t, spec, NULL);
            if (s == NMZ_OK) s = nmz_table_dataset(t, &sel, out);
            nmz_table_free(t);
        } else {
            s = nmz_dataset_load_csv(out, spec, &co);
        }
        if (s == NMZ_OK && limit > 0) nmz_dataset_truncate(*out, limit);
    }
    if (s != NMZ_OK) return cli_lib_fail("cannot read data");
    return check_fit(st, spec, 0, learn, out);
}

/* the data fits the network: its class labels matched by name to the model's classes (learn: training data, a
 * new model takes them), its inputs, and the targets its loss reads */
static int check_fit(cli_state *st, const char *spec, int inputs_only, int learn, nmz_dataset **out) {
    /* (a prediction that ignores the other columns has no labels to match) */
    if (st->net && !inputs_only && nmz_dataset_match_classes(*out, st->net, learn) != NMZ_OK) {
        fprintf(stderr, "error: %s: %s\n", spec, nmz_last_error());
        nmz_dataset_free(*out);
        *out = NULL;
        return 1;
    }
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
 *: "Early stop" only when patience ended the run before the epoch
 * limit; a run that reaches the limit says so, with the epoch it kept.
 * target: the loss target (NaN: not known, 0: none). */
/* best > 0 (a validation set): the epoch whose weights the model has, the best validation loss's */
void cli_print_train_head(int cancelled, int converged, int early, long epochs, long best, double loss, double target) {
    char kept[96] = "";
    if (best > 0) snprintf(kept, sizeof kept, ": kept the weights of epoch %ld (best validation loss)", best);
    if (cancelled)
        printf("Cancelled after %ld epoch(s)%s, loss %.6g, ", epochs, kept, loss);
    else if (converged)
        printf("Converged after %ld epoch(s)%s, loss %.6g <= target %g, ", epochs, kept, loss, target);
    else if (early)
        printf("Early stop after %ld epoch(s) (no better validation loss since epoch %ld)%s, loss %.6g, ", epochs, best,
               kept, loss);
    else if (best > 0)
        printf("Finished %ld epoch(s) (the epoch limit)%s, loss %.6g, ", epochs, kept, loss);
    else if (target > 0)
        printf("Stopped at the epoch limit (%ld): loss %.6g > target %g, ", epochs, loss, target);
    else
        printf("Finished %ld epoch(s): loss %.6g, ", epochs, loss);
}

/* a local run's checkpoint file: beside the model's (dir/m.nmz: dir/m.checkpoint.nmz), else here */
void cli_checkpoint_path(const char *model, char *out, size_t n) {
    size_t len = model ? strlen(model) : 0;
    if (!len) snprintf(out, n, "neuromz-checkpoint.nmz");
    else if (len > 4 && !strcmp(model + len - 4, ".nmz")) snprintf(out, n, "%.*s.checkpoint.nmz", (int)(len - 4), model);
    else snprintf(out, n, "%s.checkpoint.nmz", model);
}

int cli_checkpoint_arg(const char *v, long *epochs, long *minutes) {
    char *end;
    long n = strtol(v, &end, 10);
    *epochs = *minutes = -1;
    if (end != v && n >= 0 && n <= 100000) {
        if (!*end) *epochs = n;
        else if (!strcmp(end, "m") || !strcmp(end, "min")) *minutes = n;
        else if (!strcmp(end, "h") && n <= 100000 / 60) *minutes = n * 60;
    }
    if (*epochs >= 0 || *minutes >= 0) return 0;
    return cli_fail("--checkpoint-every takes epochs (N, 0 = none) or a time (30m, 2h; 0m = none), not '%s'", v);
}

/* --groups SPEC or @FILE (one NAME=COLUMNS per line; blank lines and
 * lines starting with # skipped): *out = the groups joined by ';' for a
 * file, NULL for a spec given as it is. 0 = ok */
int cli_groups_arg(const char *spec, char **out) {
    char *text, *p, *res;
    size_t n = 0, len;
    FILE *f;
    *out = NULL;
    if (spec[0] != '@') return 0;
    if (!(f = cli_fopen(spec + 1, "rb"))) return cli_fail_file("--groups @FILE", spec + 1);
    fseek(f, 0, SEEK_END);
    len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    text = malloc(len + 1);
    res = malloc(len + 2);
    if (!text || !res || fread(text, 1, len, f) != len) {
        fclose(f);
        free(text);
        free(res);
        return cli_fail_file("--groups @FILE", spec + 1);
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
 * spaces between them; blank lines skipped), each of n_in values */
int cli_read_rows(const char *path, int n_in, float **out, int *n_rows) {
    FILE *f = !strcmp(path, "-") ? stdin : cli_fopen(path, "r");
    char *line;
    float *x = NULL;
    int n = 0, cap = 0, lineno = 0;
    *out = NULL;
    *n_rows = 0;
    if (!f) return cli_fail_file(NULL, path);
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

int cli_data_check(const cli_data_opts *d) {
    if (d->window_option && !d->windowed) return cli_fail("%s needs --window N", d->window_option);
    return 0;
}

/* 1 consumed, 0 not a data option, -1 a bad value */
int cli_data_option(int argc, char **argv, int *i, cli_data_opts *d) {
    static const char *const window_options[] = {"--scale-columns", "--scale-ref", "--series", "--scale-only", "--window-rows",
                                                 "--val-window-rows", "--stride", "--horizon", "--window-scale",
                                                 "--scale-targets", NULL};
    const char *a = argv[*i], *v;
    long n;
    int k;
    for (k = 0; window_options[k] && !d->window_option; k++)
        if (!strcmp(a, window_options[k])) d->window_option = window_options[k];
    if (!strcmp(a, "--inputs") || !strcmp(a, "--targets") || !strcmp(a, "--scale-columns") || !strcmp(a, "--scale-ref") ||
        !strcmp(a, "--series") || !strcmp(a, "--scale-only") || !strcmp(a, "--window-rows") || !strcmp(a, "--val-window-rows")) {
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--inputs")) d->inputs = v;
        else if (!strcmp(a, "--targets")) d->targets = v;
        else if (!strcmp(a, "--scale-columns")) d->win.scale_columns = v;
        else if (!strcmp(a, "--scale-ref")) d->win.scale_ref = v;
        else if (!strcmp(a, "--scale-only")) d->win.scale_only = v; /* divided by the window's scale, no shift */
        else if (!strcmp(a, "--window-rows")) d->win.rows = v;      /* the rows that end a window */
        else if (!strcmp(a, "--val-window-rows")) d->val_rows = v;  /* those of the validation file */
        else d->win.series = v;
        return 1;
    }
    if (!strcmp(a, "--resize")) {
        d->resize = 1;
        return 1;
    }
    if (!strcmp(a, "--noise")) {
        if (!(v = cli_opt_value(argc, argv, i))) return -1;
        if (!cli_parse_double(v, &d->noise) || !(d->noise > 0 && d->noise <= 255)) {
            cli_fail("--noise needs the noise's sigma on the 0..255 scale, e.g. 25, got '%s'", v);
            return -1;
        }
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
        if (colon) { /* minmax:LO,HI, an output range */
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
        else if (strchr(v, ',')) d->win.target_modes = v; /* one per target: the library checks them */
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

/* a .nmzd file's version (1, or 2 with float64 columns), 0 if not one */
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

int cli_image_output_input(nmz_net *net, int *c, int *h, int *w) {
    const nmz_layer *l0 = net && nmz_net_layer_count(net) ? nmz_net_layer(net, 0) : NULL;
    if (!nmz_net_image_output(net, NULL, NULL, NULL) || !l0 || l0->in_rank != 3) return 0;
    *c = l0->in_shape[0];
    *h = l0->in_shape[1];
    *w = l0->in_shape[2];
    return 1;
}

/* an image-output model's data: a CSV with an image column (the images the inputs and the targets), with
 * --noise the inputs noisy */
static int load_images(cli_state *st, const char *spec, const cli_data_opts *d, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    int c, h, w;
    if (!cli_is_csv(spec)) return cli_fail("an image-output model reads a CSV with an image column; '%s' is not a .csv", spec);
    if (d->targets) return cli_fail("--targets: an image-output model's targets are its images%s", "");
    if (d->noise > 0 && !(cli_image_output_input(st->net, &to.image[0], &to.image[1], &to.image[2]) &&
                          nmz_net_image_output(st->net, &c, &h, &w) && c == to.image[0] && h == to.image[1] &&
                          w == to.image[2]))
        return cli_fail("--noise needs a model whose output image has its input's shape%s", "");
    cli_image_output_input(st->net, &to.image[0], &to.image[1], &to.image[2]);
    to.image_resize = d->resize;
    to.input_column = d->inputs;
    if (nmz_dataset_load_images(out, spec, &to) != NMZ_OK) return cli_lib_fail("cannot read data");
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    if (d->noise > 0 && nmz_dataset_set_noise(*out, d->noise, d->noise_seed) != NMZ_OK) return cli_lib_fail("--noise");
    return 0;
}

/* a diffusion model's data: a CSV with a text and an image column; each read of a row draws its timestep and noise
 * from d->noise_seed (the command's --seed) */
static int load_diffusion(cli_state *st, const char *spec, const cli_data_opts *d, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    if (!cli_is_csv(spec)) return cli_fail("a diffusion model reads a CSV of text,image rows; '%s' is not a .csv", spec);
    if (d->noise > 0) return cli_fail("--noise: a diffusion model draws its own noise (--seed N picks it)%s", "");
    if (cli_data_used(d)) return cli_fail("--inputs, --targets and --window: a diffusion model reads a CSV's text and image columns%s", "");
    to.image_resize = d->resize;
    if (nmz_dataset_load_diffusion(out, spec, st->net, &to, d->noise_seed) != NMZ_OK) return cli_lib_fail("cannot read data");
    if ((*out)->invalid_utf8)
        fprintf(stderr, "warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    return 0;
}

int cli_load_data_ex(cli_state *st, const char *spec, int want_test, const cli_data_opts *d, nmz_dataset **out) {
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_table_opts to = nmz_table_defaults();
    nmz_status s;
    int special = st->net && nmz_net_is_sequence(st->net);
    *out = NULL;
    if (cli_data_check(d)) return 1;
    if (!strcmp(spec, "mnist") || !strncmp(spec, "mnist:", 6) || !strcmp(spec, "cifar10") || !strncmp(spec, "cifar10:", 8) ||
        ends_with(spec, "idx3-ubyte"))
        special = 1;
    if (st->net && nmz_net_diffusion(st->net, NULL)) return load_diffusion(st, spec, d, out);
    if (st->net && nmz_net_image_output(st->net, NULL, NULL, NULL)) return load_images(st, spec, d, out);
    if (d->noise > 0) return cli_fail("--noise is for an image-output model (C:out)%s", "");
    if (st->net && nmz_net_is_sequence(st->net) && cli_is_csv(spec)) { /* rows of a text model */
        if (d->windowed) return cli_fail("--window is for series of numbers, not the rows of a text model%s", NULL);
        return load_text(st, spec, d->limit, d->seq_len, d->inputs, d->targets, d->resize, out);
    }
    if (d->resize) return cli_fail("--resize is for an image model's images%s", "");
    if (special || (!cli_data_used(d) && !d->inputs_only && !d->want_names && !cli_is_nmzd(spec))) { /* as before */
        if (special && cli_data_used(d))
            return cli_fail("--inputs, --targets and --window are for CSV and .nmzd files, not '%s'", spec);
        return load_data(st, spec, want_test, d->limit, d->header, d->seq_len, d->learn_classes, out);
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
    if (d->windowed) { /* one copy of the series, each batch's windows cut when needed */
        nmz_window_opts w = d->win;
        w.lazy = 1;
        s = nmz_table_windows(t, &sel, &w, out);
    }
    else s = nmz_table_dataset(t, &sel, out);
    nmz_table_free(t);
    if (s != NMZ_OK) return cli_lib_fail("cannot read data");
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    /* predict without --targets reads the inputs; the other columns are not targets to check */
    return check_fit(st, spec, d->inputs_only && ((*out)->n_outputs == 0 || !d->targets), d->learn_classes, out);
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
    char *home = cli_home_path(a); /* ~/x.csv, @~/list.txt (a list's lines too) */
    if (home) {
        int r = add_spec(v, n, cap, home, depth);
        free(home);
        return r;
    }
    if (a[0] == '@' && a[1]) {
        FILE *f = cli_fopen(a + 1, "rb");
        char *line;
        if (!f) return cli_fail_file("the list", a + 1);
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
    if (cli_is_dir(a)) { /* a folder: its files, in the order of their names (not the files in its folders) */
        size_t len = strlen(a);
        char *pat = malloc(len + 3), **m = NULL;
        int k, nm = 0, r = 0;
        if (!pat) return cli_fail("out of memory%s", NULL);
        snprintf(pat, len + 3, "%s%s*", a, len && (a[len - 1] == '/' || a[len - 1] == '\\') ? "" : "/");
        r = cli_glob(pat, &m, &nm) ? cli_fail("cannot list the folder '%s'", a) : 0;
        free(pat);
        if (!r && nm == 0) r = cli_fail("the folder %s has no files", a);
        for (k = 0; k < nm; k++) {
            if (!r) r = add_file(v, n, cap, m[k]);
            free(m[k]);
        }
        free(m);
        return r;
    }
    if (cli_has_wildcard(a) && !cli_file_exists(a)) {
        char **m = NULL;
        int k, nm = 0, r = 0;
        if (cli_glob(a, &m, &nm)) return cli_fail("cannot expand '%s'", a);
        if (nm == 0) {
            char *abs = cli_abspath(a);
            r = cli_fail("no file matches %s", abs ? abs : a);
            free(abs);
        }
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

/* ------------------------------------------------------------ timing */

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
        if (cli_json_enabled() && !cli_json_lines()) cli_json_timing(now - g_t_start, now - g_t_last, what); /* into the object */
        cli_stderr_line(line); /* past --json's capture, as before */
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

/* every row's outputs, in the library's chunks (256 rows: the same numbers as one call); on a GPU the inputs stay
 * there (a lazy dataset's windows are cut there). 0 = ok */
int cli_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y) {
    return nmz_net_predict_dataset(net, ds, y, NULL, NULL, NULL) == NMZ_OK ? 0 : -1;
}

/* a size for people: 812 B, 6 KB, 4.2 MB (1024-based, like the file managers' KiB) */
const char *cli_fmt_size(long long n, char *buf, size_t len) {
    if (n < 1024) snprintf(buf, len, "%lld B", n);
    else if (n < 1024LL * 1024) snprintf(buf, len, n < 10 * 1024 ? "%.1f KB" : "%.0f KB", n / 1024.0);
    else if (n < 1024LL * 1024 * 1024) snprintf(buf, len, n < 10LL * 1024 * 1024 ? "%.1f MB" : "%.0f MB", n / 1048576.0);
    else snprintf(buf, len, "%.1f GB", n / 1073741824.0);
    return buf;
}

/* --json: the file a command wrote, "file" (absolute) and "bytes" */
void cli_json_file(const char *path) {
    long long size = -1, mtime = 0;
    char *abs = cli_abspath(path);
    if (cli_file_stamp(path, &size, &mtime)) size = -1;
    cli_json_str("file", abs ? abs : path);
    if (size >= 0) cli_json_int("bytes", size);
    free(abs);
}

/* a command wrote its result to a file (--out): one line for the terminal, `trace -> t.json (6 KB)` */
void cli_wrote_file(const char *what, const char *path) {
    long long size = -1, mtime = 0;
    char sz[32];
    if (cli_file_stamp(path, &size, &mtime)) size = -1;
    if (size >= 0) printf("%s -> %s (%s)\n", what, path, cli_fmt_size(size, sz, sizeof sz));
    else printf("%s -> %s\n", what, path);
    cli_json_file(path);
}

/* ASCII letters compared without case (file extensions); <0, 0, >0 */
int cli_strcasecmp(const char *a, const char *b) {
    for (;; a++, b++) {
        int ca = (unsigned char)*a, cb = (unsigned char)*b;
        if (ca >= 'A' && ca <= 'Z') ca += 32;
        if (cb >= 'A' && cb <= 'Z') cb += 32;
        if (ca != cb || !ca) return ca - cb;
    }
}

/* `test 1 1`: numbers where test takes a data file: the message says what test takes and that one sample is
 * `predict 1 1`; 1 = refused */
int cli_test_numbers(int argc, char **argv) {
    char hint[400] = "one sample is `predict";
    int i, n = 0;
    double d;
    for (i = 1; i < argc && !cli_is_option(argv[i]); i++) {
        if (!cli_parse_double(argv[i], &d) || (n == 0 && cli_file_exists(argv[i]))) return 0;
        if (strlen(hint) + strlen(argv[i]) + 4 < sizeof hint) {
            strcat(hint, " ");
            strcat(hint, argv[i]);
        }
        n++;
    }
    if (n == 0) return 0;
    strcat(hint, "`");
    return cli_fail_hint("test takes a data file (CSV, .nmzd, mnist), not numbers%s", NULL, hint);
}

/* a count for people: 812, 27.6K, 124.4M, 1.5B */
const char *cli_fmt_count(long long n, char *buf, size_t len) {
    if (n < 10000) snprintf(buf, len, "%lld", n);
    else if (n < 1000000) snprintf(buf, len, "%.1fK", n / 1e3);
    else if (n < 1000000000) snprintf(buf, len, "%.1fM", n / 1e6);
    else snprintf(buf, len, "%.2fB", n / 1e9);
    return buf;
}

/* a file that could not be opened or read: "WHAT: no file /abs/path" when it is not there, else "WHAT: cannot
 * read /abs/path"; WHAT may be NULL. Returns 1. */
int cli_fail_file(const char *what, const char *path) {
    char *abs = cli_abspath(path);
    int there = cli_file_exists(path);
    fprintf(stderr, "error: %s%s%s %s\n", what ? what : "", what ? ": " : "", there ? "cannot read" : "no file",
            abs ? abs : path);
    free(abs);
    return 1;
}

/* ------------------------------------------------------- escapes */

/* \n is a newline, \\ a backslash; any other backslash stays as it is. In place: never longer. */
void cli_unescape(char *s) {
    char *w = s;
    if (!s) return;
    while (*s) {
        if (s[0] == '\\' && s[1] == 'n') {
            *w++ = '\n';
            s += 2;
        } else if (s[0] == '\\' && s[1] == '\\') {
            *w++ = '\\';
            s += 2;
        } else {
            *w++ = *s++;
        }
    }
    *w = '\0';
}

/* the values of the options that take text, before any command reads them: --text (trace, step,
 * gradcheck, show gates and attention, compare), --stop, --say, --end, --chat-user, --chat-agent (generate's text:
 * cli_generate_text) */
void cli_unescape_text_options(int argc, char **argv) {
    static const char *const k[] = {"--text", "--stop", "--say", "--end", "--chat-user", "--chat-agent", NULL};
    int i, j;
    for (i = 1; i < argc; i++)
        for (j = 0; k[j]; j++) {
            size_t n = strlen(k[j]);
            if (!strncmp(argv[i], k[j], n) && argv[i][n] == '=') {
                cli_unescape(argv[i] + n + 1);
            } else if (!strcmp(argv[i], k[j]) && i + 1 < argc) {
                cli_unescape(argv[++i]);
            } else {
                continue;
            }
            break;
        }
}

static int g_escape_out; /* generate --escape */

void cli_text_escape(int on) { g_escape_out = on; }

/* generated text on stdout; with --escape on one line: a newline as \n, a backslash as \\, so that it
 * pastes into the next --prime */
void cli_put_text(const char *p, size_t n) {
    size_t i;
    if (!g_escape_out) {
        fwrite(p, 1, n, stdout);
        return;
    }
    for (i = 0; i < n; i++) {
        if (p[i] == '\n') fputs("\\n", stdout);
        else if (p[i] == '\\') fputs("\\\\", stdout);
        else putchar(p[i]);
    }
}
