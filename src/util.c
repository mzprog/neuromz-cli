/* util.c — helpers shared by the CLI commands: errors, number parsing,
 * training options, and dataset resolution (CSV, IDX, "mnist"). */
#include "cli.h"

#include <errno.h>
#include <math.h>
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
        const char *dir = getenv("NEUROMZ_DATA");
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
        const char *dir = getenv("NEUROMZ_DATA");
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
    if (st->net && ((*out)->n_inputs != nmz_net_input_size(st->net) ||
                    (*out)->n_outputs != nmz_net_output_size(st->net))) {
        fprintf(stderr, "error: %s has %d input(s) and %d target value(s) per sample%s, but the network has %d input(s) "
                        "and %d output(s)\n",
                spec, (*out)->n_inputs, (*out)->n_outputs, (*out)->n_classes ? " (one-hot classes)" : "",
                nmz_net_input_size(st->net), nmz_net_output_size(st->net));
        nmz_dataset_free(*out);
        *out = NULL;
        return 1;
    }
    return 0;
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
