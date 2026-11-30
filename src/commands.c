/* commands.c — the neuromz commands (except `new`, see cmd_new.c). Every
 * command validates its input and works (or fails with a message) whether
 * or not a network is loaded. */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */

#define fail cli_fail
#define lib_fail cli_lib_fail
#define need_net cli_need_net

void cli_state_free(cli_state *st) {
    cli_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = NULL;
    cli_set_path(st, NULL);
}

static int argmax(const float *v, int n) {
    int i, b = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

static int parse_header_opt(const char *a, int *header) {
    if (!strcmp(a, "--header")) *header = 1;
    else if (!strcmp(a, "--no-header")) *header = 0;
    else return 0;
    return 1;
}

/* --limit N */
static int parse_limit(int argc, char **argv, int *i, int *limit) {
    long n;
    const char *v = cli_opt_value(argc, argv, i);
    if (!v) return 0;
    if (!cli_parse_int(v, 1, 1000000000L, &n)) return !fail("--limit needs a positive integer, got '%s'", v);
    *limit = (int)n;
    return 1;
}

/* ------------------------------------------------------------------ show */

static void show_filters(cli_state *st) {
    int li, found = 0;
    for (li = 0; li < nmz_net_layer_count(st->net); li++) {
        nmz_layer *l = nmz_net_layer(st->net, li);
        const nmz_tensor *W;
        int F, C, kh, kw, f, c, y, per_row = 8;
        if (strcmp(nmz_layer_type(l), "conv2d")) continue;
        found = 1;
        W = nmz_layer_param_value(l, 0);
        F = W->shape[0];
        C = W->shape[1];
        kh = W->shape[2];
        kw = W->shape[3];
        printf("[layer %d] conv2d: %d filters of %dx%d over %d channel(s)   (each filter scaled to its own min..max: "
               "' ' lowest, '@' highest)\n", li, F, kh, kw, C);
        for (c = 0; c < 1; c++) {
            int f0;
            if (C > 1) printf("  input channel 1 of %d (each filter has one %dx%d kernel per input channel)\n", C, kh, kw);
            for (f0 = 0; f0 < F; f0 += per_row) {
                int f1 = f0 + per_row < F ? f0 + per_row : F;
                printf("  ");
                for (f = f0; f < f1; f++) printf(" f%-*d", kw * 2 + 3, f + 1);
                printf("\n");
                for (y = 0; y < kh; y++) {
                    printf("  ");
                    for (f = f0; f < f1; f++) {
                        const float *k = W->data + ((size_t)f * C + (size_t)c) * kh * kw;
                        double lo = k[0], hi = k[0];
                        int i, x;
                        for (i = 1; i < kh * kw; i++) {
                            if (k[i] < lo) lo = k[i];
                            if (k[i] > hi) hi = k[i];
                        }
                        putchar('|');
                        for (x = 0; x < kw; x++) {
                            char ch = heat_char(k[y * kw + x], lo, hi);
                            putchar(ch);
                            putchar(ch);
                        }
                        printf("|  ");
                    }
                    printf("\n");
                }
            }
        }
        for (f = 0; f < F && f < 4; f++) {
            const float *k = W->data + (size_t)f * C * kh * kw;
            printf("  filter %d, channel 1, row by row:", f + 1);
            for (y = 0; y < kh * kw; y++) printf("%s%6.3f%s", y % kw ? " " : "  [", (double)k[y], y % kw == kw - 1 ? "]" : "");
            printf("\n");
        }
        if (F > 4) printf("  (use `show weights` for every value)\n");
    }
    if (!found) printf("This network has no conv2d layers (`show weights` prints dense weights).\n");
}

static int show_sample(cli_state *st, long idx, const char *spec, int header) {
    nmz_dataset *ds = NULL;
    const float *x;
    int i;
    if (cli_load_data(st, spec, 1, (int)idx, header, 0, &ds)) return 1;
    if (idx < 1 || idx > ds->n_samples) {
        fprintf(stderr, "error: sample %ld is out of range (1..%d)\n", idx, ds->n_samples);
        nmz_dataset_free(ds);
        return 1;
    }
    x = ds->x + (size_t)(idx - 1) * ds->n_inputs;
    printf("Sample %ld of %s", idx, spec);
    if (ds->n_classes)
        printf(", label %s\n", ds->class_names[argmax(ds->y + (size_t)(idx - 1) * ds->n_outputs, ds->n_outputs)]);
    else
        printf("\n");
    if (ds->sample_rank == 3) {
        printf("  +");
        for (i = 0; i < ds->sample_shape[2] * 2; i++) putchar('-');
        printf("+\n");
        {
            /* raw pixel values are 0..255: use a fixed scale so faint strokes stay faint */
            int y, xx, w = ds->sample_shape[2];
            for (y = 0; y < ds->sample_shape[1]; y++) {
                printf("  |");
                for (xx = 0; xx < w; xx++) {
                    char ch = heat_char(x[y * w + xx], 0.0, 255.0);
                    putchar(ch);
                    putchar(ch);
                }
                printf("|\n");
            }
        }
        printf("  +");
        for (i = 0; i < ds->sample_shape[2] * 2; i++) putchar('-');
        printf("+\n");
    } else {
        printf("  inputs:");
        for (i = 0; i < ds->n_inputs && i < 32; i++) printf(" %g", (double)x[i]);
        printf(ds->n_inputs > 32 ? " ...\n" : "\n");
    }
    if (st->net) {
        int n = nmz_net_output_size(st->net), k, best, ncls = nmz_net_class_count(st->net);
        float *y = malloc(sizeof(float) * (size_t)n);
        int ok = y && nmz_net_predict(st->net, x, y) == NMZ_OK, classes = nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY;
        if (!classes && ds->y) { /* the library's rule for accuracy: targets that are all 0 or 1 are classes too */
            size_t t, nt = (size_t)ds->n_samples * (size_t)ds->n_outputs;
            classes = 1;
            for (t = 0; t < nt && classes; t++) classes = ds->y[t] == 0.0f || ds->y[t] == 1.0f;
        }
        if (ok && !classes) {
            /* regression (and squared error in general): the values, beside the sample's targets */
            printf("  outputs:");
            for (k = 0; k < n && k < 32; k++) printf(" %g", (double)y[k]);
            printf(n > 32 ? " ...\n" : "\n");
            if (ds->y && ds->n_outputs == n) {
                const float *t = ds->y + (size_t)(idx - 1) * (size_t)n;
                printf("  targets:");
                for (k = 0; k < n && k < 32; k++) printf(" %g", (double)t[k]);
                printf(n > 32 ? " ...\n" : "\n");
            }
        } else if (ok) { /* class probabilities */
            best = argmax(y, n);
            printf("  prediction: %s (%.1f%%)\n", ncls == n ? nmz_net_class_name(st->net, best) : "", 100.0 * y[best]);
            for (k = 0; k < n && n <= 20; k++) {
                int bar = (int)(y[k] * 40 + 0.5), b;
                printf("  %6s %6.2f%% ", ncls == n ? nmz_net_class_name(st->net, k) : "", 100.0 * y[k]);
                for (b = 0; b < bar; b++) putchar('#');
                printf("%s\n", k == best ? "  <" : "");
            }
        } else if (y) {
            lib_fail("predict");
        }
        free(y);
    }
    nmz_dataset_free(ds);
    return 0;
}

static void print_shape(const nmz_layer *l) {
    int i;
    for (i = 0; i < l->in_rank; i++) {
        if (l->in_shape[i] == NMZ_ANY_LENGTH) printf(i ? "xT" : "T");
        else printf(i ? "x%d" : "%d", l->in_shape[i]);
    }
}

/* show importance --data FILE [--groups SPEC] [--repeats N] [--seed N] [--limit N] (DESIGN C16) */
typedef struct rank_item {
    int g;
    double v;
} rank_item;

static int by_delta(const void *a, const void *b) {
    double x = ((const rank_item *)a)->v, y = ((const rank_item *)b)->v;
    return (x < y) - (x > y);
}

/* what a group's loss increase says (C31), each verdict with a reason that holds: with an
 * interval (2+ repeats) it is above 0, reaches 0, or lies below 0; with one repeat there is no
 * interval, only the one increase (exactly none, or its sign) */
enum { V_RAISES, V_NO_EFFECT, V_BELOW, V_UNCHANGED, V_ONE_UP, V_ONE_DOWN, V_NAN, N_VERDICTS };
static const struct {
    const char *json, *label, *footer;
} k_verdict[N_VERDICTS] = {
    {"raises_loss", "", NULL},
    {"no_effect", "no measurable effect", "no measurable effect (the interval reaches 0)"},
    {"below_zero", "below zero", "below zero (shuffling it lowered the loss: the whole interval is under 0)"},
    {"unchanged", "no effect", "no effect (one repeat: shuffling did not change the loss)"},
    {"raised_once", "", NULL},
    {"lowered_once", "lowered the loss", "lowered the loss in its one repeat (no interval: --repeats 2 or more gives one)"},
    {"not_a_number", "not a number", "not measured (the loss was not a number)"},
};

static int importance_verdict(const nmz_importance *imp, int g) {
    double d = imp->delta[g], ci = imp->ci[g];
    if (isnan(d)) return V_NAN;
    if (!isnan(ci)) return d - ci > 0.0 ? V_RAISES : d + ci < 0.0 ? V_BELOW : V_NO_EFFECT;
    if (fabs(d) <= 1e-12 * (1.0 + fabs(imp->base_loss))) return V_UNCHANGED;
    return d > 0.0 ? V_ONE_UP : V_ONE_DOWN;
}

/* print and --json an importance result (local and remote alike) */
void cli_print_importance(const nmz_importance *imp, const char *data) {
    rank_item *it = malloc((size_t)imp->n_groups * sizeof *it + 1);
    int k, shown = 0, v, count[N_VERDICTS] = {0};
    if (!it) return;
    for (k = 0; k < imp->n_groups; k++) {
        it[k].g = k;
        it[k].v = isnan(imp->delta[k]) ? -HUGE_VAL : imp->delta[k];
    }
    qsort(it, (size_t)imp->n_groups, sizeof *it, by_delta);
    printf("Input importance on %s: %d samples, %d group(s), %d permutation(s) each; loss with nothing permuted "
           "%.6g\n", data, imp->samples, imp->n_groups, imp->repeats, imp->base_loss);
    printf("  %4s  %-24s %6s  %-26s %-12s\n", "rank", "group", "inputs", "loss increase (95% interval)", "weight RMS");
    cli_json_int("samples", imp->samples);
    cli_json_int("repeats", imp->repeats);
    cli_json_num("base_loss", imp->base_loss);
    cli_json_num("scale_ratio", imp->scale_ratio);
    cli_json_begin_arr("groups");
    for (k = 0; k < imp->n_groups; k++) {
        int g = it[k].g, verdict = importance_verdict(imp, g);
        char ci[48], w[24];
        if (isnan(imp->ci[g])) snprintf(ci, sizeof ci, "%.4g", imp->delta[g]);
        else snprintf(ci, sizeof ci, "%.4g [%.4g, %.4g]", imp->delta[g], imp->delta[g] - imp->ci[g], imp->delta[g] + imp->ci[g]);
        if (isnan(imp->weight[g])) snprintf(w, sizeof w, "-");
        else snprintf(w, sizeof w, "%.4g", imp->weight[g]);
        count[verdict]++;
        if (shown < 40 || k == imp->n_groups - 1) {
            printf("  %4d  %-24.24s %6d  %-26s %-12s%s%s\n", k + 1, imp->names[g], imp->size[g], ci, w,
                   k_verdict[verdict].label[0] ? "  " : "", k_verdict[verdict].label);
            shown++;
        } else if (shown == 40) {
            printf("  ... (%d more; --json has them all)\n", imp->n_groups - 41);
            shown++;
        }
        cli_json_begin_obj(NULL);
        cli_json_int("rank", k + 1);
        cli_json_str("name", imp->names[g]);
        cli_json_int("inputs", imp->size[g]);
        cli_json_num("delta", imp->delta[g]);
        cli_json_num("ci95", imp->ci[g]);
        cli_json_num("weight_rms", imp->weight[g]);
        cli_json_str("verdict", k_verdict[verdict].json);
        cli_json_bool("no_effect", verdict == V_NO_EFFECT || verdict == V_UNCHANGED);
        if (imp->repeat_delta) { /* each repeat's increase, beside its seed (C26) */
            int r;
            cli_json_begin_arr("repeats");
            for (r = 0; r < imp->repeats; r++) cli_json_num(NULL, imp->repeat_delta[(size_t)g * imp->repeats + r]);
            cli_json_end_arr();
        }
        if (imp->target_delta && imp->n_targets > 0) { /* each target's own term (they add up to delta) */
            int t;
            cli_json_begin_arr("targets");
            for (t = 0; t < imp->n_targets; t++) cli_json_num(NULL, imp->target_delta[(size_t)g * imp->n_targets + t]);
            cli_json_end_arr();
        }
        cli_json_end_obj();
    }
    cli_json_end_arr();
    if (imp->seeds) {
        int r;
        printf("  seeds of the repeats (one row order each, the same for every group):");
        cli_json_begin_arr("seeds");
        for (r = 0; r < imp->repeats; r++) {
            printf(" %llu", (unsigned long long)imp->seeds[r]);
            cli_json_int(NULL, (long long)imp->seeds[r]);
        }
        cli_json_end_arr();
        printf("\n");
    }
    if (imp->target_delta && imp->target_base && imp->n_targets > 0) {
        int t, nt = imp->n_targets < 8 ? imp->n_targets : 8, rows = 0;
        cli_json_begin_arr("target_base");
        for (t = 0; t < imp->n_targets; t++) cli_json_num(NULL, imp->target_base[t]);
        cli_json_end_arr();
        if (imp->n_targets > 1) {
            printf("  loss increase per target (each target's own term of the loss; a row adds up to the group's "
                   "increase)%s:\n  %-24s", imp->n_targets > 8 ? ", the first 8 (--json has them all)" : "", "group");
            for (t = 0; t < nt; t++) printf(" %11s%d", "target", t);
            printf("\n  %-24s", "(nothing permuted)");
            for (t = 0; t < nt; t++) printf(" %12.4g", imp->target_base[t]);
            printf("\n");
            for (k = 0; k < imp->n_groups && rows < 40; k++, rows++) {
                int g = it[k].g;
                printf("  %-24.24s", imp->names[g]);
                for (t = 0; t < nt; t++) printf(" %12.4g", imp->target_delta[(size_t)g * imp->n_targets + t]);
                printf("\n");
            }
        }
    }
    for (v = 0; v < N_VERDICTS; v++) { /* each verdict's groups, with its reason */
        int first = 1;
        if (!count[v] || !k_verdict[v].footer) continue;
        printf("  %s in %d group(s):", k_verdict[v].footer, count[v]);
        for (k = 0; k < imp->n_groups; k++) {
            int g = it[k].g;
            if (importance_verdict(imp, g) != v) continue;
            printf("%s %s", first ? "" : ",", imp->names[g]);
            first = 0;
        }
        printf("\n");
    }
    if (!isnan(imp->scale_ratio) && imp->scale_ratio > 10.0)
        printf("  warning: the inputs are not on a common scale (their standard deviations, as the first layer sees "
               "them, differ %.0f times): the weight norms do not compare; the permutation ranking does\n",
               imp->scale_ratio);
    printf("  (loss increase: the loss when the group's columns are shuffled between the samples, minus the loss "
           "with nothing shuffled; the weights are the first layer's, root mean square over the group's inputs)\n");
    free(it);
}

static int show_importance(cli_state *st, int argc, char **argv) {
    const char *data = NULL, *groups = NULL;
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_importance_set *set = NULL;
    nmz_dataset *ds = NULL;
    int i, rc = 1;
    char *gbuf = NULL;
    long n;
    cli_data_opts d;
    cli_data_defaults(&d);
    if (!need_net(st)) return 1;
    for (i = 2; i < argc; i++) {
        int r;
        const char *v;
        if (!strcmp(argv[i], "--data")) {
            if (!(data = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--groups")) {
            if (!(groups = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--repeats") || !strcmp(argv[i], "--seed")) {
            const char *opt = argv[i];
            if (!(v = cli_opt_value(argc, argv, &i))) return 1;
            if (!cli_parse_int(v, !strcmp(opt, "--seed") ? 0 : 1, !strcmp(opt, "--seed") ? 2147483647L : 1000, &n))
                return fail(!strcmp(opt, "--seed") ? "--seed needs a whole number >= 0, got '%s'"
                                                  : "--repeats needs 1..1000, got '%s'",
                            v);
            if (!strcmp(opt, "--seed")) io.seed = (uint64_t)n;
            else io.repeats = (int)n;
        } else if (!strcmp(argv[i], "--limit")) {
            if (!parse_limit(argc, argv, &i, &io.limit)) return 1;
        } else if (parse_header_opt(argv[i], &d.header)) {
            continue;
        } else if ((r = cli_data_option(argc, argv, &i, &d)) != 0) {
            if (r < 0) return 1;
        } else {
            return fail("unknown argument '%s' for show importance", argv[i]);
        }
    }
    d.want_names = 1;
    if (!data)
        return fail("usage: show importance --data FILE [--groups inputs|features|ages[:N]|NAME=COLS;...] [--repeats N] "
                    "[--seed N] [--limit N]%s", NULL);
    if (groups && cli_groups_arg(groups, &gbuf)) return 1;
    if (cli_load_data_ex(st, data, 1, &d, &ds)) goto out;
    /* groups may overlap, each permuted on its own pass; a seed per repeat (C26) */
    if (nmz_importance_set_parse(ds, gbuf ? gbuf : groups, &set) != NMZ_OK) {
        lib_fail("show importance");
        goto out;
    }
    if (nmz_net_importance_set(st->net, ds, set, &io, &imp) != NMZ_OK) {
        lib_fail("show importance");
        goto out;
    }
    cli_print_importance(imp, data);
    rc = 0;
out:
    nmz_importance_free(imp);
    nmz_importance_set_free(set);
    nmz_dataset_free(ds);
    free(gbuf);
    return rc;
}

/* pack FILE [--out OUT.nmzd] [--header|--no-header] [--f64-columns SPEC|auto]: a CSV as .nmzd (DESIGN C12, C35) */
static int cmd_pack(cli_state *st, int argc, char **argv) {
    const char *in = NULL, *out = NULL, *f64 = NULL;
    char def[1100];
    int i, header = -1, c, n64 = 0;
    nmz_table *t = NULL;
    nmz_table_opts to = nmz_table_defaults();
    double t0 = cli_now();
    long long a = 0, b = 0;
    FILE *f;
    (void)st;
    for (i = 1; i < argc; i++) {
        if (parse_header_opt(argv[i], &header)) continue;
        if (!strcmp(argv[i], "--out")) { /* not -o: the program's -o saves the model afterwards */
            if (!(out = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--f64-columns")) { /* these columns as float64 (.nmzd version 2, C35) */
            if (!(f64 = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--delimiter")) {
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v) return 1;
            if (strlen(v) != 1 && strcmp(v, "\\t")) return fail("--delimiter is one character (or \\t), got '%s'", v);
            to.delimiter = !strcmp(v, "\\t") ? '\t' : v[0];
        } else if (cli_is_option(argv[i]) || in) {
            return fail("usage: %s", "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto]");
        } else {
            in = argv[i];
        }
    }
    if (!in) return fail("usage: %s", "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto]");
    if (!out) {
        const char *dot = strrchr(in, '.'), *slash = strrchr(in, '/');
        size_t n = dot && (!slash || dot > slash) ? (size_t)(dot - in) : strlen(in);
        snprintf(def, sizeof def, "%.*s.nmzd", (int)(n < 1000 ? n : 1000), in);
        out = def;
    }
    if (nmz_table_load(&t, in, &to) != NMZ_OK) return lib_fail("cannot read data");
    if (nmz_table_save_nmzd_f64(t, header, f64, out) != NMZ_OK) {
        nmz_table_free(t);
        return lib_fail("pack");
    }
    nmz_table_free(t);
    if ((f = cli_fopen(in, "rb")) != NULL) {
        fseek(f, 0, SEEK_END);
        a = ftell(f);
        fclose(f);
    }
    if ((f = cli_fopen(out, "rb")) != NULL) {
        fseek(f, 0, SEEK_END);
        b = ftell(f);
        fclose(f);
    }
    if (nmz_table_load(&t, out, NULL) != NMZ_OK) return lib_fail("reading the packed file back");
    printf("Packed %s into %s: %d rows x %d columns, %lld -> %lld bytes (%.0f%%), %.1fs\n", in, out, nmz_table_rows(t),
           nmz_table_cols(t), a, b, a > 0 ? 100.0 * (double)b / (double)a : 0.0, cli_now() - t0);
    printf("  columns:");
    for (c = 0; c < nmz_table_cols(t) && c < 12; c++)
        printf(" %s%s%s", nmz_table_col_name(t, c), nmz_table_col_classes(t, c) ? " (labels)" : "",
               c + 1 < nmz_table_cols(t) ? "," : "");
    if (nmz_table_cols(t) > 12) printf(" ... %s", nmz_table_col_name(t, nmz_table_cols(t) - 1));
    printf("\n");
    for (c = 0; c < nmz_table_cols(t); c++) n64 += nmz_table_col_f64(t, c);
    if (n64) { /* C35 */
        int shown = 0;
        printf("  float64 columns (%d; .nmzd version 2, which older NeuroMZ builds refuse):", n64);
        for (c = 0; c < nmz_table_cols(t) && shown < 12; c++)
            if (nmz_table_col_f64(t, c)) printf("%s %s", shown++ ? "," : "", nmz_table_col_name(t, c));
        if (n64 > 12) printf(" ...");
        printf("\n");
    } else if (f64 && !strcmp(f64, "auto")) {
        printf("  float64 columns: none (every value is exact in float32): a version-1 file\n");
    }
    cli_json_str("in", in);
    cli_json_str("out", out);
    cli_json_int("rows", nmz_table_rows(t));
    cli_json_int("cols", nmz_table_cols(t));
    cli_json_int("bytes_in", a);
    cli_json_int("bytes_out", b);
    cli_json_begin_arr("columns");
    for (c = 0; c < nmz_table_cols(t); c++) cli_json_str(NULL, nmz_table_col_name(t, c));
    cli_json_end_arr();
    cli_json_begin_arr("f64_columns");
    for (c = 0; c < nmz_table_cols(t); c++)
        if (nmz_table_col_f64(t, c)) cli_json_str(NULL, nmz_table_col_name(t, c));
    cli_json_end_arr();
    cli_json_int("version", n64 ? 2 : 1);
    nmz_table_free(t);
    return 0;
}

/* show weights --csv FILE: every parameter, one line each (C23):
 * layer,tensor,shape,index,value; index is 0-based, row after row (a
 * dense W[i][j] is i * columns + j), the value with 9 significant digits,
 * which reads back as the same float32 */
static int write_weights_csv(cli_state *st, const char *path) {
    FILE *f = cli_fopen(path, "w");
    int i, j, d;
    long long total = 0;
    size_t k;
    if (!f) return fail("cannot write '%s'", path);
    fprintf(f, "layer,tensor,shape,index,value\n");
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        nmz_layer *l = nmz_net_layer(st->net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *v = nmz_layer_param_value(l, j);
            char shape[96] = "";
            size_t n = 1;
            for (d = 0; d < v->rank; d++) {
                snprintf(shape + strlen(shape), sizeof shape - strlen(shape), "%s%d", d ? "x" : "", v->shape[d]);
                n *= (size_t)v->shape[d];
            }
            for (k = 0; k < n; k++)
                fprintf(f, "%d,%s,%s,%lu,%.9g\n", i, nmz_layer_param_name(l, j), shape, (unsigned long)k, (double)v->data[k]);
            total += (long long)n;
        }
    }
    if (fclose(f) != 0) return fail("cannot write '%s'", path);
    printf("Wrote %lld parameters to %s (layer,tensor,shape,index,value; %%.9g)\n", total, path);
    cli_json_int("parameters", total);
    cli_json_str("out", path);
    return 0;
}

static int cmd_show(cli_state *st, int argc, char **argv) {
    int i, j, weights = 0, filters = 0, n_cls, fitted = 0, groups = 0, header = -1, full = 0;
    long sample = 0;
    const char *data = "mnist:test", *csv = NULL;
    char desc[160];
    nmz_norm norm;
    if (argc > 1 && !strcmp(argv[1], "device")) {
        if (argc > 2) return fail("show device takes no options, got '%s'", argv[2]);
        return cli_show_device(st);
    }
    if (argc > 1 && (!strcmp(argv[1], "gates") || !strcmp(argv[1], "attention") || !strcmp(argv[1], "sample")) &&
        cli_device_apply(st))
        return 1;
    if (argc > 1 && !strcmp(argv[1], "importance")) return cli_device_apply(st) ? 1 : show_importance(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "gates")) return show_gates(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "attention")) return show_attention(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "params")) {
        if (argc > 2) return fail("show params takes no options, got '%s'", argv[2]);
        return need_net(st) ? show_params(st) : 1;
    }
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "weights") || !strcmp(argv[i], "--weights"))
            weights = 1;
        else if (!strcmp(argv[i], "--full"))
            full = 1;
        else if (!strcmp(argv[i], "--csv")) {
            if (!(csv = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "filters"))
            filters = 1;
        else if (!strcmp(argv[i], "vocab"))
            filters = 2;
        else if (!strcmp(argv[i], "sample")) {
            if (i + 1 >= argc || !cli_parse_int(argv[i + 1], 1, 1000000000L, &sample))
                return fail("usage: show sample N [--data mnist:test|FILE]%s", NULL);
            i++;
        } else if (!strcmp(argv[i], "--data")) {
            if (!(data = cli_opt_value(argc, argv, &i))) return 1;
        } else if (parse_header_opt(argv[i], &header)) {
        } else
            return fail("show takes `weights`, `filters`, `vocab`, `params`, `device`, `gates [--text T | --data FILE]`, "
                        "`attention [--text T | --data FILE]` or `sample N [--data SPEC]`, got '%s'", argv[i]);
    }
    if (sample) return show_sample(st, sample, data, header);
    if ((full || csv) && !weights) return fail("--full and --csv are for `show weights`%s", NULL);
    if (!need_net(st)) return 1;
    if (csv) return write_weights_csv(st, csv);
    if (filters == 2) {
        const nmz_vocab *v = nmz_net_vocab(st->net);
        uint64_t total = 0, mx = 1;
        int k;
        if (!v) return fail("this model has no vocabulary (it is not a text model)%s", NULL);
        for (k = 0; k < v->size; k++) {
            total += v->counts[k];
            if (v->counts[k] > mx) mx = v->counts[k];
        }
        printf("Vocabulary: %d characters (Unicode code points), %llu occurrences in the training text%s\n", v->size,
               (unsigned long long)total, v->items ? "; ⏎ = end of an item" : "");
        if (v->normalize)
            printf("Text normalization: %s%s%s (applied to every text the model reads)\n",
                   v->normalize & NMZ_TEXT_STRIP_DIACRITICS ? "tashkeel and tatweel removed" : "",
                   v->normalize == NMZ_TEXT_NORMALIZE_ALL ? ", " : "",
                   v->normalize & NMZ_TEXT_UNIFY_ALEF ? "alef forms written as bare alef" : "");
        printf("  %4s  %-6s  %-8s %10s  %6s\n", "id", "char", "code", "count", "share");
        for (k = 0; k < v->size; k++) {
            char lbl[32];
            int bar = (int)(30.0 * (double)v->counts[k] / (double)mx + 0.5), b;
            cli_char_label(v->codepoints[k], lbl, sizeof lbl);
            printf("  %4d  %s", k, lbl);
            {
                int w = 0, c;
                for (c = 0; lbl[c]; c++) w += ((unsigned char)lbl[c] & 0xC0) != 0x80; /* characters, not bytes */
                for (; w < 6; w++) putchar(' ');
            }
            printf("  U+%04X   %10llu  %5.1f%%  ", (unsigned)v->codepoints[k],
                   (unsigned long long)v->counts[k], total ? 100.0 * (double)v->counts[k] / (double)total : 0.0);
            for (b = 0; b < bar; b++) putchar('#');
            putchar('\n');
        }
        return 0;
    }
    if (filters) {
        show_filters(st);
        return 0;
    }
    printf("Network %s%s\n", st->path ? st->path : "(not saved yet)", st->dirty && st->path ? "  [unsaved changes]" : "");
    if (nmz_net_layer_count(st->net) > 0) {
        printf("  input        ");
        if (nmz_net_is_sequence(st->net)) {
            const nmz_vocab *v = nmz_net_vocab(st->net);
            printf("text: T character ids per sequence (any T)%s\n",
                   v && v->items ? ", one item per line" : "");
            if (v) printf("  vocabulary   %d characters (`show vocab` lists them)%s\n", v->size,
                          v->normalize ? ", Arabic text normalization on" : "");
            if (nmz_net_tokenizer(st->net))
                printf("  tokenizer    byte-level BPE, %d tokens (%d merges)\n", nmz_bpe_size(nmz_net_tokenizer(st->net)),
                       nmz_bpe_merge_count(nmz_net_tokenizer(st->net)));
        } else {
            print_shape(nmz_net_layer(st->net, 0));
            printf(" (%d value(s) per sample)\n", nmz_net_input_size(st->net));
        }
    }
    norm = nmz_net_normalization(st->net, &fitted, &groups, NULL, NULL);
    if (norm != NMZ_NORM_NONE)
        printf("  normalize    %s, %s\n", nmz_norm_name(norm),
               fitted ? (groups == 1 ? "fitted (1 group)" : "fitted") : "not fitted yet (fitted at the first train)");
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        nmz_layer *l = nmz_net_layer(st->net, i);
        size_t count = 0;
        for (j = 0; j < nmz_layer_param_count(l); j++) count += nmz_layer_param_value(l, j)->size;
        nmz_layer_describe(l, desc, sizeof desc);
        if (count)
            printf("  [layer %d]  %-58s %zu params\n", i, desc, count);
        else
            printf("  [layer %d]  %s\n", i, desc);
    }
    printf("  loss         %s\n", nmz_loss_name(nmz_net_loss_kind(st->net)));
    printf("  parameters   %zu\n", nmz_net_param_count(st->net));
    printf("  steps        %ld backward pass(es) so far\n", nmz_net_step(st->net));
    {
        long t = 0;
        int k = nmz_net_optimizer_state(st->net, &t);
        if (k == NMZ_OPT_ADAM)
            printf("  optimizer    Adam state stored (t = %ld): training continues where it stopped\n", t);
        else if (k == NMZ_OPT_SGD)
            printf("  optimizer    SGD velocity stored: training continues where it stopped\n");
    }
    printf("  training     ");
    cli_print_train_config(nmz_net_train_config(st->net));
    n_cls = nmz_net_class_count(st->net);
    if (n_cls) {
        printf("  classes     ");
        for (i = 0; i < n_cls; i++) printf(" %d=%s", i + 1, nmz_net_class_name(st->net, i));
        printf("\n");
    }
    if (weights) {
        for (i = 0; i < nmz_net_layer_count(st->net); i++) {
            nmz_layer *l = nmz_net_layer(st->net, i);
            for (j = 0; j < nmz_layer_param_count(l); j++) {
                char name[64];
                const nmz_tensor *v = nmz_layer_param_value(l, j);
                snprintf(name, sizeof name, "[layer %d] %s", i, nmz_layer_param_name(l, j));
                if (v->rank <= 2)
                    print_matrix_cols(name, v, 0, full ? 0 : 12);
                else {
                    /* conv kernels [F,C,KH,KW]: one KH x KW matrix per filter and channel */
                    nmz_tensor view = *v;
                    view.rank = 2;
                    view.shape[0] = v->shape[0] * v->shape[1] * v->shape[2];
                    view.shape[1] = v->shape[3];
                    printf("  %s  (%d filters x %d channels, rows grouped by filter/channel, %d rows each)\n", name,
                           v->shape[0], v->shape[1], v->shape[2]);
                    print_matrix_cols(NULL, &view, 0, full ? 0 : 12);
                }
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------- generate */

/* does `item` occur as a whole line of the file? (small files only) */
static int line_in_file(const char *path, const char *item) {
    FILE *f = cli_fopen(path, "rb");
    char *line;
    int found = 0;
    if (!f) return 0;
    while (!found && (line = cli_read_line(f)) != NULL) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == ' ' || line[n - 1] == '\t')) line[--n] = '\0';
        found = !strcmp(line, item) || (!strncmp(line, "\xef\xbb\xbf", 3) && !strcmp(line + 3, item));
        free(line);
    }
    fclose(f);
    return found;
}

/* one training item as the model sees it: trailing blanks and a UTF-8 BOM
 * removed, the model's text normalisation applied (malloc'd, or NULL) */
static char *item_key(const char *line, unsigned normalize, int first) {
    size_t n = strlen(line), m = 0, i;
    uint32_t *cps = NULL;
    char *out;
    if (first && !strncmp(line, "\xef\xbb\xbf", 3)) line += 3, n -= 3;
    while (n && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r')) n--;
    if (!normalize) {
        if (!(out = malloc(n + 1))) return NULL;
        memcpy(out, line, n);
        out[n] = '\0';
        return out;
    }
    if (nmz_utf8_decode(line, n, &cps, &m, NULL) != NMZ_OK) return NULL;
    m = nmz_text_normalize(cps, m, normalize);
    if ((out = malloc(4 * m + 1)) != NULL) {
        size_t k = 0;
        for (i = 0; i < m; i++) {
            char b[5];
            int len = nmz_utf8_encode(cps[i], b);
            memcpy(out + k, b, (size_t)len);
            k += (size_t)len;
        }
        out[k] = '\0';
    }
    free(cps);
    return out;
}

/* After training on a text file, the model remembers where it came from and,
 * for line-per-item data, which items it saw (decision 111), so `generate
 * --new-only` and `show gates` work without --data. */
static void remember_data_source(cli_state *st, const char *spec) {
    const nmz_vocab *v = nmz_net_vocab(st->net);
    char *path, **items = NULL, *line;
    int n = 0, cap = 0, ok = 1;
    FILE *f;
    if (!v || !nmz_net_is_sequence(st->net) || !cli_file_exists(spec)) return;
    path = cli_abspath(spec);
    if (v->items && (f = cli_fopen(spec, "rb")) != NULL) {
        while (ok && (line = cli_read_line(f)) != NULL) {
            char *key = item_key(line, v->normalize, n == 0 && cap == 0);
            free(line);
            if (!key) {
                ok = 0;
            } else if (!*key) {
                free(key);
            } else {
                if (n == cap) {
                    char **g = realloc(items, (size_t)(cap = cap ? 2 * cap : 256) * sizeof *g);
                    if (!g) {
                        free(key);
                        ok = 0;
                        break;
                    }
                    items = g;
                }
                items[n++] = key;
            }
        }
        fclose(f);
    }
    if (!ok || nmz_net_set_data_source(st->net, path, (const char *const *)items, ok ? n : 0) != NMZ_OK)
        printf("  (note: could not record the training data in the model)\n");
    while (n > 0) free(items[--n]);
    free(items);
    free(path);
}

/* is prime + out one of the training items? */
static int item_known(const nmz_net *net, const char *data, const char *prime, const char *out) {
    size_t a = prime ? strlen(prime) : 0, b = strlen(out);
    char *full = malloc(a + b + 1);
    int known;
    if (!full) return 0;
    memcpy(full, prime ? prime : "", a);
    memcpy(full + a, out, b + 1);
    known = data ? line_in_file(data, full) : nmz_net_knows_item(net, full) > 0;
    free(full);
    return known;
}

/* --stop TEXT with the escape \n (a newline) */
static char *stop_text(const char *val) {
    size_t k = 0, j, n = strlen(val);
    char *stop = malloc(n + 1);
    if (!stop) return NULL;
    for (j = 0; val[j]; j++) {
        if (val[j] == '\\' && val[j + 1] == 'n') {
            stop[k++] = '\n';
            j++;
        } else {
            stop[k++] = val[j];
        }
    }
    stop[k] = '\0';
    return stop;
}

/* streaming (C37): each piece of the text as it becomes final */
static int print_piece(void *user, const char *p, size_t n) {
    (void)user;
    fwrite(p, 1, n, stdout);
    fflush(stdout);
    return 0;
}

void cli_gen_session_drop(cli_state *st) {
    nmz_gen_session_free(st->gen);
    st->gen = NULL;
}

static int cmd_generate(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g = nmz_gen_defaults();
    const nmz_vocab *v;
    const nmz_bpe *tk;
    const char *data = NULL;
    long count = 0, n;
    int i, length_set = 0, new_only = 0, made = 0, attempts = 0, continuation = 0, rc = 0;
    double d;
    uint64_t seed = 1;
    char **seen = NULL, *stops[NMZ_GEN_MAX_STOPS], *prime_buf = NULL;
    int n_stops = 0;
    if (!need_net(st)) return 1;
    v = nmz_net_vocab(st->net);
    tk = nmz_net_tokenizer(st->net);
    if ((!v && !tk) || !nmz_net_is_sequence(st->net))
        return fail("generate needs a text model (see `new --preset names`)%s", NULL);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (!strcmp(a, "--end")) { /* BPE models: stop at <|endoftext|> */
            g.stop_at_end = 1;
            continue;
        }
        if (!strcmp(a, "--new-only")) {
            new_only = 1;
            continue;
        }
        if (!strcmp(a, "--no-cache")) {
            g.no_cache = 1;
            continue;
        }
        if (!strcmp(a, "--continuation")) { /* the generated text only, not the prime (C37) */
            continuation = 1;
            continue;
        }
        if (!(val = cli_opt_value(argc, argv, &i))) {
            rc = 1;
            goto out;
        }
        if (!strcmp(a, "--prime")) g.prime = val;
        else if (!strcmp(a, "--prime-file")) { /* a prime with newlines, from a file (C37) */
            size_t len = 0;
            free(prime_buf);
            if (!(prime_buf = cli_read_file(val, &len))) {
                rc = fail("--prime-file: cannot read '%s'", val);
                goto out;
            }
            g.prime = prime_buf;
        } else if (!strcmp(a, "--top-p")) {
            if (!cli_parse_double(val, &d) || d < 0 || d > 1) {
                rc = fail("--top-p must be in 0..1 (0 or 1: off), got '%s'", val);
                goto out;
            }
            g.top_p = (float)d;
        } else if (!strcmp(a, "--repetition-penalty")) {
            if (!cli_parse_double(val, &d) || d < 1 || d > 100) {
                rc = fail("--repetition-penalty must be in 1..100 (1: off), got '%s'", val);
                goto out;
            }
            g.repetition_penalty = (float)d;
        }
        else if (!strcmp(a, "--length")) {
            if (!cli_parse_int(val, 1, 1000000, &n)) {
                rc = fail("--length needs a positive integer, got '%s'", val);
                goto out;
            }
            g.length = (int)n;
            length_set = 1;
        } else if (!strcmp(a, "--temperature")) {
            if (!cli_parse_double(val, &d) || d <= 0) {
                rc = fail("--temperature must be > 0, got '%s'", val);
                goto out;
            }
            g.temperature = (float)d;
        } else if (!strcmp(a, "--top-k")) {
            if (!cli_parse_int(val, 0, 1000000, &n)) {
                rc = fail("--top-k needs an integer >= 0, got '%s'", val);
                goto out;
            }
            g.top_k = (int)n;
        } else if (!strcmp(a, "--seed")) {
            if (!cli_parse_u64(val, &seed)) {
                rc = fail("--seed needs a non-negative integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--count")) {
            if (!cli_parse_int(val, 1, 10000, &count)) {
                rc = fail("--count needs a positive integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--data")) {
            data = val;
        } else if (!strcmp(a, "--stop")) { /* repeatable (C37): the output ends before the first of them (\\n escapes) */
            if (n_stops == NMZ_GEN_MAX_STOPS) {
                rc = fail("at most 16 --stop texts (NMZ_GEN_MAX_STOPS)%s", "");
                goto out;
            }
            if (!(stops[n_stops] = stop_text(val))) {
                rc = fail("out of memory%s", "");
                goto out;
            }
            n_stops++;
        } else if (!strcmp(a, "--context")) {
            if (!cli_parse_int(val, 1, 100000, &n)) {
                rc = fail("--context needs a positive integer, got '%s'", val);
                goto out;
            }
            g.context = (int)n;
        } else {
            rc = fail("unknown option '%s' for generate (see `help generate`)", a);
            goto out;
        }
    }
    g.stops = (const char *const *)stops;
    g.n_stops = n_stops;
    /* which items count as "known": --data FILE, else the items stored with
     * the model, else the file it was trained on (decision 111) */
    if (!data && nmz_net_knows_item(st->net, "") < 0 && nmz_net_data_path(st->net) &&
        cli_file_exists(nmz_net_data_path(st->net)))
        data = nmz_net_data_path(st->net);
    if (new_only && tk) {
        rc = fail("--new-only is for character models that list items (names)%s", NULL);
        goto out;
    }
    if (new_only && !data && nmz_net_knows_item(st->net, "") < 0) {
        rc = fail("--new-only: this model does not record its training items (written by an older NeuroMZ, or "
                  "not trained on a file); give --data FILE%s", NULL);
        goto out;
    }
    if ((!v || !v->items) && count <= 1) { /* one running text: streamed as it comes, the model's cache kept (C37) */
        char *out = NULL;
        nmz_status s;
        if (!length_set) g.length = 300;
        g.seed = seed;
        if (!cli_json_enabled()) {
            g.on_text = print_piece;
            if (!continuation && g.prime) fputs(g.prime, stdout);
            fflush(stdout);
        }
        if (!st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
            rc = lib_fail("generate");
            goto out;
        }
        s = nmz_gen_session_generate(st->gen, &g, &out, NULL);
        if (s != NMZ_OK) {
            if (!cli_json_enabled()) printf("\n");
            rc = lib_fail("generate");
            goto out;
        }
        if (cli_json_enabled()) printf("%s%s\n", continuation || !g.prime ? "" : g.prime, out);
        else printf("\n");
        cli_json_int("cached_tokens", nmz_gen_session_reused(st->gen));
        cli_timing("generate: %d positions of the prime from the session's cache", nmz_gen_session_reused(st->gen));
        free(out);
        goto out;
    }
    if (!v || !v->items) { /* running texts: one passage per seed, all generated at once */
        char **outs;
        if (!length_set) g.length = 300;
        g.seed = seed;
        outs = calloc((size_t)count, sizeof *outs);
        if (!outs) {
            rc = fail("out of memory%s", NULL);
            goto out;
        }
        if (nmz_net_generate_batch(st->net, &g, (int)count, outs, NULL) != NMZ_OK) {
            free(outs);
            rc = lib_fail("generate");
            goto out;
        }
        for (i = 0; i < count; i++) {
            printf("--- seed %llu\n", (unsigned long long)(seed + (uint64_t)i));
            printf("%s%s\n", continuation || !g.prime ? "" : g.prime, outs[i]);
            free(outs[i]);
        }
        free(outs);
        goto out;
    }
    /* items (names): stop at the end-of-item token, keep distinct ones. Rows
     * are generated in batches (one forward pass per step for the batch) and
     * judged in seed order, so the result is the same as one item at a time
     * with seeds seed, seed+1, ... */
    if (!count) count = 10;
    if (!length_set) g.length = 64;
    g.stop_at_end = 1;
    seen = calloc((size_t)count, sizeof *seen);
    if (!seen) {
        rc = fail("out of memory%s", NULL);
        goto out;
    }
    while (made < count && attempts < count * 50) {
        int need = (int)count - made, rows = need, k, r; /* repeated rounds replace duplicates */
        char **outs;
        if (rows > 1024) rows = 1024;
        if (rows > count * 50 - attempts) rows = (int)count * 50 - attempts;
        outs = calloc((size_t)rows, sizeof *outs);
        g.seed = seed + (uint64_t)attempts;
        if (!outs || nmz_net_generate_batch(st->net, &g, rows, outs, NULL) != NMZ_OK) {
            for (k = 0; k < made; k++) free(seen[k]);
            free(seen);
            rc = outs ? lib_fail("generate") : fail("out of memory%s", NULL);
            free(outs);
            goto out;
        }
        for (r = 0; r < rows; r++) {
            char *out = outs[r];
            size_t len;
            int dup = 0, known;
            outs[r] = NULL;
            if (made >= count) { /* enough: the rest of the batch is not used */
                free(out);
                continue;
            }
            attempts++;
            len = strlen(out);
            if (len && out[len - 1] == '\n') out[--len] = '\0';
            for (k = 0; k < made && !dup; k++) dup = !strcmp(seen[k], out);
            known = !len ? 0 : item_known(st->net, data, g.prime, out);
            if (!len || dup || (new_only && known)) {
                free(out);
                continue;
            }
            seen[made++] = out;
            printf("  %2d. %s%s%s\n", made, g.prime ? g.prime : "", out, known ? "   (in the training data)" : "");
        }
        free(outs);
    }
    if (made < count) printf("(only %d distinct item(s) after %d attempts)\n", made, attempts);
    for (i = 0; i < made; i++) free(seen[i]);
    free(seen);
out:
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return rc;
}

/* ----------------------------------------------------------------- train */

typedef struct progress {
    int every, quiet, tty, max_epochs, ce, has_val;
    int drawn; /* characters of the live line now on screen (0 = none) */
    int width; /* terminal columns */
    double t0, last_draw;
} progress;

void cli_print_acc(double acc) {
    if (isnan(acc))
        printf("accuracy n/a");
    else
        printf("accuracy %5.1f%%", 100.0 * acc);
}
#define print_acc cli_print_acc

/* one epoch line (local training, and remote training from the server's events) */
void cli_print_epoch(const nmz_epoch_info *info, int ce, int has_val, double t0) {
    printf("  epoch %6d   loss %-10.5g", info->epoch, info->loss);
    if (ce) printf(" (ppl %6.2f)", exp(info->loss));
    if (has_val) {
        printf("  val %-9.5g", info->val_loss);
        if (ce) printf(" (ppl %6.2f)", exp(info->val_loss));
        printf(info->improved ? " *" : "  ");
    }
    printf("  %s ", has_val ? "val" : "train");
    cli_print_acc(has_val ? info->val_accuracy : info->accuracy);
    if (info->clipped_batches) printf("  clipped %d", info->clipped_batches);
    printf("   lr %-8.3g %6.1fs\n", (double)info->learning_rate, cli_now() - t0);
    fflush(stdout);
}

/* Erase the live line: overwrite exactly what was drawn, then return to
 * column 0. The line is never wider than the terminal (a wrapped line
 * cannot be erased with \r), so this always leaves a clean row. */
static void clear_line(progress *p) {
    if (p->tty && p->drawn > 0) printf("\r%*s\r", p->drawn, "");
    p->drawn = 0;
}

static int on_batch(const nmz_batch_info *b, void *user) {
    progress *p = user;
    double now;
    char line[256];
    int filled, i, n, bar = 30;
    if (p->quiet || !p->tty) return 0; /* the live line is for terminals only */
    now = cli_now();
    if (now - p->last_draw < 0.1 && b->batch != b->n_batches) return 0;
    p->last_draw = now;
    if (p->width < 70) bar = p->width > 50 ? p->width - 50 : 0;
    filled = (int)((double)bar * b->batch / b->n_batches);
    n = snprintf(line, sizeof line, "  epoch %d/%d [", b->epoch, p->max_epochs);
    for (i = 0; i < bar && n < (int)sizeof line - 1; i++) line[n++] = i < filled ? '#' : '.';
    if (n < (int)sizeof line)
        snprintf(line + n, sizeof line - (size_t)n, "] %3d%%  batch loss %-9.4g %6.1fs", 100 * b->batch / b->n_batches,
                 b->loss, now - p->t0);
    n = (int)strlen(line);
    if (n > p->width - 1) n = p->width - 1; /* ASCII only, so bytes = columns */
    line[n] = '\0';
    printf("\r%s", line);
    if (p->drawn > n) printf("%*s\r%s", p->drawn - n, "", line); /* a shorter line: blank the old tail */
    p->drawn = n;
    fflush(stdout);
    return 0;
}

static int on_epoch(const nmz_epoch_info *info, void *user) {
    progress *p = user;
    cli_json_epoch(info);
    if (p->quiet) return 0;
    clear_line(p);
    if (info->epoch == 1 || info->epoch % p->every == 0 || info->epoch == p->max_epochs || p->has_val)
        cli_print_epoch(info, p->ce, p->has_val, p->t0);
    return 0;
}

/* --device D (or --device=D) at argv[*i]: 1 = handled (D in *out), -1 = error, 0 = not --device */
static int device_option(int argc, char **argv, int *i, const char **out) {
    if (!strncmp(argv[*i], "--device=", 9)) {
        *out = argv[*i] + 9;
        return 1;
    }
    if (strcmp(argv[*i], "--device")) return 0;
    return (*out = cli_opt_value(argc, argv, i)) ? 1 : -1;
}

static int train_body(cli_state *st, int argc, char **argv);

/* train ... --device D: D for this run only, then the session's device again */
static int cmd_train(cli_state *st, int argc, char **argv) {
    char **av, old[sizeof st->device];
    const char *device = NULL;
    int i, n = 0, rc, old_set = st->device_set;
    if (!need_net(st)) return 1;
    if (!(av = calloc((size_t)argc + 1, sizeof *av))) return fail("out of memory%s", NULL);
    for (i = 0; i < argc; i++) {
        int r = i ? device_option(argc, argv, &i, &device) : 0;
        if (r < 0) {
            free(av);
            return 1;
        }
        if (r == 0) av[n++] = argv[i];
    }
    snprintf(old, sizeof old, "%s", st->device);
    if (device && cli_device_set(st, device, 1)) {
        free(av);
        return 1;
    }
    rc = cli_device_apply(st) ? 1 : train_body(st, n, av);
    if (device) {
        snprintf(st->device, sizeof st->device, "%s", old);
        st->device_set = old_set;
        st->device_ready = 0;
    }
    free(av);
    return rc;
}

static int train_body(cli_state *st, int argc, char **argv) {
    nmz_train_opts o;
    nmz_train_result res;
    nmz_dataset **parts = NULL, *vds = NULL;
    progress pr;
    const char *val_file = NULL, *norm_from = NULL, *groups = NULL, *spec;
    char **specs = NULL, **files = NULL;
    cli_data_opts d;
    nmz_parts_opts po;
    unsigned mask = 0;
    int i, k, n_specs = 0, n_files = 0, fitted_before = 0, fitted_after = 0, rc = 1, total = 0;
    long every = 0;
    uint64_t seed = 1;
    nmz_status s;
    memset(&pr, 0, sizeof pr);
    memset(&po, 0, sizeof po);
    cli_data_defaults(&d);
    if (!need_net(st)) return 1;
    o = *nmz_net_train_config(st->net);
    if (!(specs = calloc((size_t)argc + 1, sizeof *specs))) return fail("out of memory%s", NULL);
    for (i = 1; i < argc; i++) {
        int r;
        if (cli_is_option(argv[i])) {
            r = cli_train_option(argc, argv, &i, &o, &mask);
            if (r < 0) goto out;
            if (r) continue;
            r = cli_data_option(argc, argv, &i, &d);
            if (r < 0) goto out;
            if (r) continue;
            if (parse_header_opt(argv[i], &d.header)) continue;
            if (!strcmp(argv[i], "--quiet")) {
                pr.quiet = 1;
            } else if (!strcmp(argv[i], "--limit")) {
                if (!parse_limit(argc, argv, &i, &d.limit)) goto out;
            } else if (!strcmp(argv[i], "--val-file")) {
                if (!(val_file = cli_opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(argv[i], "--normalize-from")) {
                if (!(norm_from = cli_opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(argv[i], "--normalize-groups")) {
                if (!(groups = cli_opt_value(argc, argv, &i))) goto out;
                if (strcmp(groups, "feature") && strcmp(groups, "channel")) {
                    fail("--normalize-groups is feature (one per input value) or channel (one per channel or "
                         "feature column), not '%s'", groups);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--shuffle-files")) {
                po.shuffle_parts = 1;
            } else if (!strcmp(argv[i], "--shuffle-files-from")) { /* a curriculum, then shuffled epochs (C28) */
                const char *v = cli_opt_value(argc, argv, &i);
                long e;
                if (!v || !cli_parse_int(v, 1, 1000000, &e)) {
                    if (v) fail("--shuffle-files-from needs an epoch >= 1, got '%s'", v);
                    goto out;
                }
                po.shuffle_parts = 1;
                po.shuffle_from = (int)e;
            } else if (!strcmp(argv[i], "--seed")) {
                const char *v = cli_opt_value(argc, argv, &i);
                if (!v || !cli_parse_u64(v, &seed)) {
                    if (v) fail("--seed needs a whole number >= 0, got '%s'", v);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--every")) {
                const char *v = cli_opt_value(argc, argv, &i);
                if (!v || !cli_parse_int(v, 1, 1000000000L, &every)) {
                    if (v) fail("--every needs a positive integer, got '%s'", v);
                    goto out;
                }
            } else {
                fail("unknown option '%s' for train (see `help train`)", argv[i]);
                goto out;
            }
        } else {
            specs[n_specs++] = argv[i];
        }
    }
    if (!n_specs) {
        fail("usage: train DATA... [options]   DATA = FILE.csv, FILE.nmzd, a glob, @LIST, mnist, or an IDX images "
             "file%s", NULL);
        goto out;
    }
    if (cli_expand_files(n_specs, specs, &files, &n_files)) goto out;
    spec = files[0];
    po.seed = seed;
    if (groups && nmz_net_set_normalization_groups(st->net, !strcmp(groups, "feature") ? NMZ_NORM_GROUPS_FEATURE
                                                                                       : NMZ_NORM_GROUPS_CHANNEL) != NMZ_OK) {
        lib_fail("--normalize-groups");
        goto out;
    }
    if (!(parts = calloc((size_t)n_files, sizeof *parts))) {
        fail("out of memory%s", NULL);
        goto out;
    }
    d.seq_len = o.seq_len;
    for (k = 0; k < n_files; k++) {
        if (cli_load_data_ex(st, files[k], 0, &d, &parts[k])) goto out;
        cli_timing("%s: read and parsed (%d samples)", files[k], parts[k]->n_samples);
        total += parts[k]->n_samples;
    }
    if (val_file) {
        cli_data_opts dv = d;
        dv.limit = 0;
        if (cli_load_data_ex(st, val_file, 1, &dv, &vds)) goto out;
    }
    if (norm_from) { /* fitted on a file you choose, before the run (decision C14) */
        nmz_dataset *nd = NULL;
        cli_data_opts dn = d;
        dn.limit = 0;
        if (nmz_net_normalization(st->net, NULL, NULL, NULL, NULL) == NMZ_NORM_NONE) {
            fail("--normalize-from: this model has no input normalization (set --normalize zscore or minmax)%s", NULL);
            goto out;
        }
        if (cli_load_data_ex(st, norm_from, 1, &dn, &nd)) goto out;
        s = nmz_net_fit_normalization(st->net, nd);
        if (s == NMZ_OK)
            printf("Input normalization (%s, %s groups) fitted on %s: %d rows\n",
                   nmz_norm_name(nmz_net_normalization(st->net, NULL, NULL, NULL, NULL)),
                   nmz_net_normalization_groups(st->net) == NMZ_NORM_GROUPS_FEATURE ? "feature" : "channel", norm_from,
                   nd->n_samples);
        nmz_dataset_free(nd);
        if (s != NMZ_OK) {
            lib_fail("--normalize-from");
            goto out;
        }
    }
    pr.max_epochs = o.max_epochs;
    pr.every = every ? (int)every : (o.max_epochs >= 20 ? o.max_epochs / 20 : 1);
    pr.tty = cli_stdout_is_tty();
    pr.width = pr.tty ? cli_term_width() : 80;
    pr.t0 = cli_now();
    pr.ce = nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY;
    pr.has_val = o.val_fraction > 0 || vds;
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.user = &pr;
    nmz_net_normalization(st->net, &fitted_before, NULL, NULL, NULL);
    if (n_files == 1) {
        printf("Training on %s: %d samples%s, %d input(s), %d output(s)", spec, parts[0]->n_samples,
               d.limit ? " (--limit)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    } else {
        printf("Training on %d files: %d samples%s, %d input(s), %d output(s)", n_files, total,
               d.limit ? " (--limit per file)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    }
    if (d.windowed)
        printf(" (windows of %d rows x %d features, stride %d)", d.win.window, parts[0]->sample_shape[1], d.win.stride);
    printf("\n");
    if (n_files > 1) {
        if (po.shuffle_parts && po.shuffle_from > 2)
            printf("  files, in this order for epochs 1-%d, then in a new order every epoch:", po.shuffle_from - 1);
        else if (po.shuffle_parts && po.shuffle_from == 2)
            printf("  files, in this order for epoch 1, then in a new order every epoch:");
        else
            printf("  files, %s:", po.shuffle_parts ? "in a new order every epoch" : "in this order every epoch");
        for (k = 0; k < n_files && k < 6; k++) printf(" %s (%d)%s", files[k], parts[k]->n_samples, k + 1 < n_files ? "," : "");
        if (n_files > 6) printf(" ... %s (%d)", files[n_files - 1], parts[n_files - 1]->n_samples);
        if (po.shuffle_parts) printf(" [--seed %llu]", (unsigned long long)seed);
        printf("\n");
    } else if (po.shuffle_parts) {
        printf("  (--shuffle-files with one file: nothing to shuffle)\n");
    }
    if (vds)
        printf("Validating on %s: %d samples (all of %s is used for training)\n", val_file, vds->n_samples,
               n_files == 1 ? spec : "the files");
    {
        char value[16], why[320];
        const char *tag;
        cli_device_describe(st, value, sizeof value, &tag, why, sizeof why);
        printf("  device: %s %s %s\n", value, tag, why);
        if (strcmp(value, "cpu") && nmz_net_param_count(st->net) < 5000)
            printf("  (a network this small usually trains faster on the CPU: every GPU operation costs a launch "
                   "that its arithmetic does not repay; --device cpu)\n");
    }
    printf("  ");
    cli_print_train_config(&o);
    if (n_files == 1 && o.batch_size > parts[0]->n_samples)
        printf("  (batch %d > %d samples: using the full dataset as one batch)\n", o.batch_size, parts[0]->n_samples);
    if (!pr.quiet)
        printf("  (each epoch line: the whole %s re-evaluated after the epoch's updates; the live bar shows the "
               "last batch)\n",
               pr.has_val ? "training set (loss) and validation set (val)" : "training set");
    cli_json_begin_arr("history"); /* --json: every epoch (on_epoch) */
    cli_timing("training starts");
    if (n_files == 1 && !po.shuffle_parts)
        s = nmz_net_train_val(st->net, parts[0], vds, &o, &res);
    else
        s = nmz_net_train_parts(st->net, (const nmz_dataset *const *)parts, n_files, vds, &o, &po, &res);
    cli_timing("training done (%d epoch(s))", res.epochs);
    cli_json_end_arr();
    clear_line(&pr);
    st->dirty = 1;
    if (s == NMZ_OK) remember_data_source(st, spec);
    nmz_net_normalization(st->net, &fitted_after, NULL, NULL, NULL);
    if (!fitted_before && fitted_after) {
        if (n_files == 1)
            printf("  (input normalization was fitted on this data and is now part of the model)\n");
        else
            printf("  (input normalization was fitted on the %d training rows of all %d files and is now part of the "
                   "model)\n", res.norm_fit_rows, n_files);
        if (res.norm_fit_rows > 0 && res.norm_fit_rows < 1000)
            printf("  (note: fitted on %d rows only; with more data in later calls, fit it on a representative file: "
                   "--normalize-from FILE)\n", res.norm_fit_rows);
    }
    if (s != NMZ_OK) {
        lib_fail("training stopped");
        goto out;
    }
    cli_print_train_head(0, res.converged, res.early_stopped, res.epochs, res.best_epoch, res.loss, o.target_loss);
    print_acc(res.accuracy);
    printf(" on the training set%s, %.1fs\n",
           res.best_epoch && res.best_epoch < res.epochs ? " (re-evaluated with the kept weights)" : "",
           cli_now() - pr.t0);
    if (vds || o.val_fraction > 0) {
        if (vds)
            printf("  validation (%s): loss %.6g", val_file, res.val_loss);
        else if (n_files > 1)
            printf("  validation (last %g%% of each file): loss %.6g", 100.0 * o.val_fraction, res.val_loss);
        else
            printf("  validation (last %g%% of the data): loss %.6g", 100.0 * o.val_fraction, res.val_loss);
        if (pr.ce) printf(", perplexity %.3f", exp(res.val_loss));
        if (!isnan(res.val_accuracy)) printf(", accuracy %.1f%%", 100.0 * res.val_accuracy);
        printf("\n");
    }
    if (!res.converged && o.target_loss > 0)
        printf("  hint: try more epochs (--epochs), another learning rate (--lr), more hidden units, or a looser "
               "--target-loss\n");
    cli_device_memory_report();
    cli_json_train(&res, n_files, total);
    rc = 0;
out:
    for (k = 0; parts && k < n_files; k++) nmz_dataset_free(parts[k]);
    free(parts);
    nmz_dataset_free(vds);
    cli_free_files(files, n_files);
    free(specs);
    return rc;
}

/* the names of the prediction columns: a classifier's classes, a Gaussian
 * NLL's means and standard deviations, else out0, out1, ... */
static void output_name(cli_state *st, int k, char *buf, size_t n) {
    int n_out = nmz_net_output_size(st->net), n_cls = nmz_net_class_count(st->net);
    if (n_cls == n_out) {
        snprintf(buf, n, "p_%s", nmz_net_class_name(st->net, k));
    } else if (nmz_net_loss_kind(st->net) == NMZ_LOSS_GAUSSIAN_NLL) {
        snprintf(buf, n, "%s%d", k < n_out / 2 ? "mean" : "sd", k < n_out / 2 ? k : k - n_out / 2);
    } else {
        snprintf(buf, n, "out%d", k);
    }
}

/* one line per row: the predictions (and the targets), every number as
 * %.9g, which a float reads back exactly (DESIGN C15). path "-" = stdout. */
int cli_write_predictions(cli_state *st, const char *path, const nmz_dataset *ds, const float *y, int header,
                          int with_targets) {
    FILE *f = !strcmp(path, "-") ? stdout : cli_fopen(path, "wb");
    int n_out = nmz_net_output_size(st->net), r, k, nt = with_targets ? ds->n_outputs : 0;
    char nm[96];
    if (!f) return fail("cannot write '%s'", path);
    if (header) {
        for (k = 0; k < n_out; k++) {
            output_name(st, k, nm, sizeof nm);
            fprintf(f, "%s%s", k ? "," : "", nm);
        }
        for (k = 0; k < nt; k++) fprintf(f, ",target%d", k);
        fputc('\n', f);
    }
    for (r = 0; r < ds->n_samples; r++) {
        for (k = 0; k < n_out; k++) fprintf(f, "%s%.9g", k ? "," : "", (double)y[(size_t)r * n_out + k]);
        for (k = 0; k < nt; k++) fprintf(f, ",%.9g", (double)ds->y[(size_t)r * nt + k]);
        fputc('\n', f);
    }
    if (f != stdout && fclose(f) != 0) return fail("cannot write '%s'", path);
    if (f == stdout) fflush(stdout);
    return 0;
}

static int is_forecast_loss(const nmz_net *net) {
    nmz_loss k = nmz_net_loss_kind(net);
    return k == NMZ_LOSS_HUBER || k == NMZ_LOSS_GAUSSIAN_NLL || k == NMZ_LOSS_HEADS;
}

static int cmd_test(cli_state *st, int argc, char **argv) {
    nmz_dataset *ds = NULL;
    const char *spec = NULL, *out_path = NULL;
    double loss, acc, t0;
    int i, n_out, n_cls, rc = 1;
    float *y = NULL;
    cli_data_opts d;
    cli_data_defaults(&d);
    if (!need_net(st)) return 1;
    for (i = 1; i < argc; i++) {
        int r;
        if (parse_header_opt(argv[i], &d.header)) continue;
        if (!strcmp(argv[i], "--limit")) {
            if (!parse_limit(argc, argv, &i, &d.limit)) return 1;
            continue;
        }
        if (!strcmp(argv[i], "--out")) {
            if (!(out_path = cli_opt_value(argc, argv, &i))) return 1;
            continue;
        }
        if (cli_is_option(argv[i])) {
            if ((r = cli_data_option(argc, argv, &i, &d)) < 0) return 1;
            if (r) continue;
            return fail("unknown option '%s' for test", argv[i]);
        }
        if (spec) return fail("test takes one dataset; unexpected '%s'", argv[i]);
        spec = argv[i];
    }
    if (!spec)
        return fail("usage: test DATA [--limit N] [--out FILE.csv]   DATA = FILE.csv, FILE.nmzd, mnist (= test set), or "
                    "an IDX file%s", NULL);
    if (cli_load_data_ex(st, spec, 1, &d, &ds)) return 1;
    t0 = cli_now();
    if (nmz_net_evaluate(st->net, ds, &loss, &acc) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    printf("Tested on %s: %d samples (%.1fs)\n  loss %.6g   ", spec, ds->n_samples, cli_now() - t0, loss);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY && ds->time_steps)
        printf("perplexity %.3f (per character)   ", exp(loss));
    print_acc(acc);
    printf(ds->time_steps ? " (next character)\n" : "\n");
    cli_json_int("samples", ds->n_samples);
    cli_json_num("loss", loss);
    cli_json_num("accuracy", acc);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY && ds->time_steps) cli_json_num("perplexity", exp(loss));
    n_out = nmz_net_output_size(st->net);
    n_cls = nmz_net_class_count(st->net);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_HEADS) { /* each head on its own (decision 195) */
        int nh = nmz_net_loss_head_count(st->net), h;
        double hl[NMZ_MAX_LOSS_HEADS], ha[NMZ_MAX_LOSS_HEADS], L, A;
        if (nmz_net_evaluate_heads(st->net, ds, &L, &A, hl, ha) == NMZ_OK) {
            cli_json_begin_arr("heads");
            for (h = 0; h < nh; h++) {
                nmz_loss_head hd;
                nmz_net_loss_head(st->net, h, &hd);
                printf("  head %d (%s, outputs %d-%d, weight %g): loss %.6g", h + 1, nmz_head_kind_name(hd.kind), hd.first,
                       hd.first + hd.count - 1, (double)hd.weight, hl[h]);
                if (!isnan(ha[h])) printf("   accuracy %.1f%%", 100.0 * ha[h]);
                printf("\n");
                cli_json_begin_obj(NULL);
                cli_json_str("kind", nmz_head_kind_name(hd.kind));
                cli_json_int("first", hd.first);
                cli_json_int("count", hd.count);
                cli_json_float("weight", hd.weight);
                cli_json_num("loss", hl[h]);
                cli_json_num("accuracy", ha[h]);
                cli_json_end_obj();
            }
            cli_json_end_arr();
        }
    } else if (!is_forecast_loss(st->net) && n_out > 1 && n_out <= 20 && isfinite(acc) && ds->n_outputs == n_out &&
               (y = malloc(sizeof(float) * (size_t)n_out)) != NULL) {
        /* a confusion matrix for a classifier only: regression (accuracy n/a) has no classes to confuse */
        int *cm = calloc((size_t)(n_out * n_out), sizeof *cm), r, c;
        if (cm) {
            for (r = 0; r < ds->n_samples; r++) {
                if (nmz_net_predict(st->net, ds->x + (size_t)r * ds->n_inputs, y) != NMZ_OK) break;
                cm[argmax(ds->y + (size_t)r * n_out, n_out) * n_out + argmax(y, n_out)]++;
            }
            printf("  confusion matrix (rows = true class, columns = predicted)\n  %14s", "");
            for (c = 0; c < n_out; c++) printf(" %*.10s", n_out > 8 ? 6 : 10, n_cls == n_out ? nmz_net_class_name(st->net, c) : "");
            printf("\n");
            cli_json_begin_arr("confusion");
            for (r = 0; r < n_out; r++) {
                char lbl[32];
                snprintf(lbl, sizeof lbl, "%d", r + 1);
                printf("  %14.14s", n_cls == n_out ? nmz_net_class_name(st->net, r) : lbl);
                cli_json_begin_arr(NULL);
                for (c = 0; c < n_out; c++) {
                    printf(" %*d", n_out > 8 ? 6 : 10, cm[r * n_out + c]);
                    cli_json_int(NULL, cm[r * n_out + c]);
                }
                cli_json_end_arr();
                printf("\n");
            }
            cli_json_end_arr();
            free(cm);
        }
        free(y);
        y = NULL;
    }
    if (out_path) { /* the predictions of every row, beside the targets */
        if (ds->time_steps) {
            fail("test --out is for rows of numbers, not text%s", NULL);
            goto out;
        }
        y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)n_out + 1);
        if (!y || nmz_net_predict_batch(st->net, ds->x, ds->n_samples, y) != NMZ_OK) {
            lib_fail("test --out");
            goto out;
        }
        if (cli_write_predictions(st, out_path, ds, y, 1, 1)) goto out;
        if (strcmp(out_path, "-")) printf("  per-row predictions and targets: %s (%d rows)\n", out_path, ds->n_samples);
        cli_json_str("out", out_path);
    }
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* predict --data FILE [--out FILE.csv] [--limit N]: every row (DESIGN C15) */
static int predict_file(cli_state *st, int argc, char **argv) {
    const char *data = NULL, *out_path = NULL;
    nmz_dataset *ds = NULL;
    float *y = NULL;
    int i, rc = 1, header = 1;
    double t0;
    cli_data_opts d;
    cli_data_defaults(&d);
    d.inputs_only = 1;
    for (i = 1; i < argc; i++) {
        int r;
        if (!strcmp(argv[i], "--data")) {
            if (!(data = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--out")) {
            if (!(out_path = cli_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--limit")) {
            if (!parse_limit(argc, argv, &i, &d.limit)) return 1;
        } else if (!strcmp(argv[i], "--no-out-header")) {
            header = 0;
        } else if (parse_header_opt(argv[i], &d.header)) {
            continue;
        } else if ((r = cli_data_option(argc, argv, &i, &d)) != 0) {
            if (r < 0) return 1;
        } else {
            return fail("unknown argument '%s' for predict --data (see `help predict`)", argv[i]);
        }
    }
    if (cli_load_data_ex(st, data, 1, &d, &ds)) return 1;
    if (ds->time_steps) {
        nmz_dataset_free(ds);
        return fail("predict --data is for rows of numbers; a text model generates (`generate`)%s", NULL);
    }
    t0 = cli_now();
    y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)nmz_net_output_size(st->net) + 1);
    if (!y || nmz_net_predict_batch(st->net, ds->x, ds->n_samples, y) != NMZ_OK) {
        lib_fail("predict");
        goto out;
    }
    if (cli_write_predictions(st, out_path ? out_path : "-", ds, y, header, 0)) goto out; /* targets: test --out */
    if (out_path) {
        double dt = cli_now() - t0;
        printf("Predicted %d rows of %s into %s (%.2fs, %.0f rows/s)\n", ds->n_samples, data, out_path, dt,
               dt > 0 ? ds->n_samples / dt : 0.0);
    }
    cli_json_int("rows", ds->n_samples);
    cli_json_str("out", out_path ? out_path : "-");
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* read exactly n numbers from argv[*i...] (stops at an option) */
static int read_numbers(int argc, char **argv, int *i, float *out, int n, const char *what) {
    int k = 0;
    double d;
    while (*i < argc && !cli_is_option(argv[*i]) && strcmp(argv[*i], "-t")) {
        if (k >= n) return fail("too many %s values", what);
        if (!cli_parse_double(argv[*i], &d)) return fail("'%s' is not a number", argv[*i]);
        out[k++] = (float)d;
        (*i)++;
    }
    if (k != n) {
        fprintf(stderr, "error: expected %d %s value(s), got %d%s\n", n, what, k,
                n > 16 ? " (for images use --sample N [--data mnist:test])" : "");
        return 1;
    }
    return 0;
}

/* --------------------------------------------- one sample: x (and t) */

typedef struct sample_args {
    float *x, *t;
    int have_t;
    long sample; /* --sample N (1-based), 0 = values on the command line */
    const char *data;
    const char *json;
    int full;
    print_opts po;
    nmz_train_opts o;
    unsigned mask;
} sample_args;

static void sample_free(sample_args *a) {
    free(a->x);
    free(a->t);
    a->x = a->t = NULL;
}

/* x1 .. xn | --sample N [--data SPEC]   [--target T.. | CLASS]  [--json F] [--full] [--at F,Y,X] [train opts] */
static int parse_sample(cli_state *st, int argc, char **argv, sample_args *a, int allow_train_opts, int need_target) {
    /* n_out: the targets the loss reads (decision 191: a gauss loss reads one per mean) */
    int n_in = nmz_net_input_size(st->net), n_out = nmz_net_target_size(st->net), i = 1, header = -1;
    memset(a, 0, sizeof *a);
    a->o = *nmz_net_train_config(st->net);
    a->data = "mnist:test";
    a->x = malloc(sizeof(float) * (size_t)n_in);
    a->t = calloc((size_t)n_out, sizeof(float));
    if (!a->x || !a->t) return fail("out of memory%s", NULL);
    if (i < argc && !cli_is_option(argv[i]) && strcmp(argv[i], "-t"))
        if (read_numbers(argc, argv, &i, a->x, n_in, "input")) return 1;
    while (i < argc) {
        const char *s = argv[i];
        if (!strcmp(s, "--target") || !strcmp(s, "-t")) {
            int c, n_cls = nmz_net_class_count(st->net);
            i++;
            if (i < argc && n_cls == n_out && n_cls > 0) { /* a class name → one-hot */
                for (c = 0; c < n_cls; c++)
                    if (!strcmp(argv[i], nmz_net_class_name(st->net, c))) break;
                if (c < n_cls && !(n_out == 1)) {
                    memset(a->t, 0, sizeof(float) * (size_t)n_out);
                    a->t[c] = 1.0f;
                    i++;
                    a->have_t = 1;
                    continue;
                }
            }
            if (read_numbers(argc, argv, &i, a->t, n_out, "target")) return 1;
            a->have_t = 1;
        } else if (!strcmp(s, "--sample")) {
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_int(v, 1, 1000000000L, &a->sample))
                return v ? fail("--sample needs a positive integer (1-based), got '%s'", v) : 1;
            i++;
        } else if (!strcmp(s, "--data")) {
            if (!(a->data = cli_opt_value(argc, argv, &i))) return 1;
            i++;
        } else if (!strcmp(s, "--json")) {
            if (!(a->json = cli_opt_value(argc, argv, &i))) return 1;
            i++;
        } else if (!strcmp(s, "--full")) {
            a->full = 1;
            i++;
        } else if (!strcmp(s, "--at")) {
            const char *v = cli_opt_value(argc, argv, &i);
            int c = 0, y = 0, x = 0;
            char extra;
            if (!v || sscanf(v, "%d,%d,%d%c", &c, &y, &x, &extra) != 3 || c < 1 || y < 1 || x < 1)
                return v ? fail("--at needs CHANNEL,ROW,COL (1-based), e.g. --at 1,14,14, got '%s'", v) : 1;
            a->po.at_set = 1;
            a->po.at_c = c - 1;
            a->po.at_y = y - 1;
            a->po.at_x = x - 1;
            i++;
        } else if (parse_header_opt(s, &header)) {
            i++;
        } else if (allow_train_opts && cli_is_option(s)) {
            int r = cli_train_option(argc, argv, &i, &a->o, &a->mask);
            if (r <= 0) return r < 0 ? 1 : fail("unexpected '%s' (see `help trace`)", s);
            i++;
        } else {
            return fail("unexpected '%s' (see `help trace`)", s);
        }
    }
    if (a->sample) {
        nmz_dataset *ds = NULL;
        if (cli_load_data(st, a->data, 1, (int)a->sample, header, 0, &ds)) return 1;
        if (a->sample > ds->n_samples) {
            fprintf(stderr, "error: sample %ld is out of range (1..%d)\n", a->sample, ds->n_samples);
            nmz_dataset_free(ds);
            return 1;
        }
        memcpy(a->x, ds->x + (size_t)(a->sample - 1) * n_in, sizeof(float) * (size_t)n_in);
        if (!a->have_t) {
            memcpy(a->t, ds->y + (size_t)(a->sample - 1) * n_out, sizeof(float) * (size_t)n_out);
            a->have_t = 1;
        }
        nmz_dataset_free(ds);
    }
    if (need_target && !a->have_t) {
        fprintf(stderr, "error: a target is needed to compute the loss and gradients: add --target with %d value(s)%s\n",
                n_out, nmz_net_class_count(st->net) == n_out ? " or a class name" : "");
        return 1;
    }
    a->po.full = a->full;
    a->po.max_rows = a->full ? 0 : 12;
    a->po.max_terms = a->full ? 0 : 6;
    return 0;
}

/* one sample's outputs, as `predict` prints them (local and remote alike, C22) */
void cli_print_outputs(const float *y, int n_out, int n_cls, const char *const *cls, int ce) {
    int k, b = 0;
    printf("output:");
    for (k = 0; k < n_out; k++) {
        if (y[k] > y[b]) b = k;
        if (n_cls == n_out) printf("  %s %.4f", cls[k], (double)y[k]);
        else printf("  %s", cli_fmt_output(y[k]));
    }
    printf("\n");
    if (n_out > 1 && ce) {
        if (n_cls == n_out) printf("predicted class: %s (%.1f%%)", cls[b], 100.0 * y[b]);
        else printf("predicted class: %d (%.1f%%)", b + 1, 100.0 * y[b]);
    }
}

/* predict --rows FILE|-: every line a sample (C23) */
static int predict_rows(cli_state *st, const char *path) {
    float *x = NULL, *y = NULL;
    int n = 0, n_in = nmz_net_input_size(st->net), n_out = nmz_net_output_size(st->net), r, k, rc = 1;
    int n_cls = nmz_net_class_count(st->net), ce = nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY;
    const char **cls = NULL;
    if (nmz_net_is_sequence(st->net)) return fail("predict --rows is for rows of numbers; a text model generates%s", NULL);
    if (cli_read_rows(path, n_in, &x, &n)) return 1;
    if (n_cls == n_out && (cls = calloc((size_t)n_cls, sizeof *cls)) != NULL)
        for (k = 0; k < n_cls; k++) cls[k] = nmz_net_class_name(st->net, k);
    if (!(y = malloc((size_t)(n ? n : 1) * (size_t)n_out * sizeof *y)) || nmz_net_predict_batch(st->net, x, n, y) != NMZ_OK) {
        lib_fail("predict");
        goto out;
    }
    cli_json_begin_arr("rows");
    for (r = 0; r < n; r++) {
        cli_print_outputs(y + (size_t)r * n_out, n_out, cls ? n_cls : 0, cls, ce);
        if (n_out > 1 && ce) printf("\n");
        cli_json_floats(NULL, y + (size_t)r * n_out, n_out);
    }
    cli_json_end_arr();
    rc = 0;
out:
    free(cls);
    free(x);
    free(y);
    return rc;
}

static int cmd_predict(cli_state *st, int argc, char **argv) {
    sample_args a;
    int n_out, k, n_cls, rc = 1, has_data = 0, has_sample = 0;
    float *y = NULL;
    if (!need_net(st)) return 1;
    if (argc == 3 && !strcmp(argv[1], "--rows")) return predict_rows(st, argv[2]);
    for (k = 1; k < argc; k++) {
        has_data |= !strcmp(argv[k], "--data") || !strcmp(argv[k], "--out");
        has_sample |= !strcmp(argv[k], "--sample");
    }
    if (has_data && !has_sample) return predict_file(st, argc, argv); /* every row of a file */
    if (parse_sample(st, argc, argv, &a, 0, 0)) goto out;
    n_out = nmz_net_output_size(st->net);
    y = malloc(sizeof(float) * (size_t)n_out);
    if (!y || nmz_net_predict(st->net, a.x, y) != NMZ_OK) {
        lib_fail("predict");
        goto out;
    }
    n_cls = nmz_net_class_count(st->net);
    printf("output:");
    for (k = 0; k < n_out; k++) {
        if (n_cls == n_out)
            printf("  %s %.4f", nmz_net_class_name(st->net, k), (double)y[k]);
        else
            printf("  %s", cli_fmt_output(y[k]));
    }
    printf("\n");
    cli_json_floats("outputs", y, n_out);
    if (n_out > 1 && nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY) {
        int b = argmax(y, n_out);
        if (n_cls == n_out)
            printf("predicted class: %s (%.1f%%)", nmz_net_class_name(st->net, b), 100.0 * y[b]);
        else
            printf("predicted class: %d (%.1f%%)", b + 1, 100.0 * y[b]);
        if (a.sample && a.have_t && n_cls == n_out)
            printf("   true class: %s", nmz_net_class_name(st->net, argmax(a.t, n_out)));
        printf("\n");
    }
    rc = 0;
out:
    free(y);
    sample_free(&a);
    return rc;
}

/* --------------------------------------------------------- trace / step */

static int write_json(const nmz_trace_recorder *rec, const char *path) {
    FILE *f = cli_fopen(path, "w");
    size_t i;
    if (!f) return fail("cannot write '%s'", path);
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) nmz_trace_event_write_json(nmz_trace_recorder_get(rec, i), f);
    if (fclose(f) != 0) return fail("cannot write '%s'", path);
    printf("\n(%zu trace events written to %s, one JSON object per line)\n", nmz_trace_recorder_count(rec), path);
    return 0;
}

static int sample_tensors(cli_state *st, const sample_args *a, nmz_tensor *x, nmz_tensor *t) {
    int shape[NMZ_MAX_RANK], i;
    nmz_layer *l0 = nmz_net_layer(st->net, 0);
    shape[0] = 1;
    for (i = 0; i < l0->in_rank; i++) shape[i + 1] = l0->in_shape[i];
    if (nmz_tensor_init(x, l0->in_rank + 1, shape) != NMZ_OK) return 1;
    memcpy(x->data, a->x, x->size * sizeof(float));
    shape[1] = nmz_net_target_size(st->net); /* the loss's targets (heads, gauss) */
    if (nmz_tensor_init(t, 2, shape) != NMZ_OK) return 1;
    memcpy(t->data, a->t, t->size * sizeof(float));
    return 0;
}

/* ------------------------------------------------------ trace on a sequence */

typedef struct seq_args {
    int *ids, *tgt, T, unit, full, layer, pos, head, attn_n;
    long sample;
    const char *data, *json, *text;
    print_opts po;
    nmz_train_opts o;
    unsigned mask;
} seq_args;

static int parse_seq_args(cli_state *st, int argc, char **argv, seq_args *a) {
    const nmz_vocab *v = nmz_net_vocab(st->net);
    int i;
    long n;
    memset(a, 0, sizeof *a); /* first: the callers free a->ids and a->tgt even when this fails */
    if (!v && nmz_net_tokenizer(st->net))
        return fail("trace, step and gradcheck show characters: this model reads BPE tokens (use generate or chat)%s",
                    NULL);
    a->o = *nmz_net_train_config(st->net);
    a->unit = -1;
    a->layer = -1;
    a->pos = -1;
    a->head = -1;
    a->attn_n = 1;
    for (i = 1; i < argc; i++) {
        const char *s = argv[i], *val;
        if (!strcmp(s, "--full")) {
            a->full = 1;
            continue;
        }
        if (!strcmp(s, "--pos") || !strcmp(s, "--head")) {
            if (!(val = cli_opt_value(argc, argv, &i))) return 1;
            if (!net_has_attention(st->net)) return fail("%s applies to Transformer models (attention)", s);
            if (!cli_parse_int(val, 0, 1000000, &n)) {
                fprintf(stderr, "error: %s needs an integer, got '%s'\n", s, val);
                return 1;
            }
            if (!strcmp(s, "--pos")) a->pos = (int)n; /* 0-based, like the trace's position numbers */
            else if (n < 1) return fail("--head is 1-based, got '%s'", val);
            else a->head = (int)n - 1;
            continue;
        }
        if (!strcmp(s, "--text") || !strcmp(s, "--sample") || !strcmp(s, "--data") || !strcmp(s, "--json") ||
            !strcmp(s, "--unit") || !strcmp(s, "--layer")) {
            if (!(val = cli_opt_value(argc, argv, &i))) return 1;
            if (!strcmp(s, "--text")) a->text = val;
            else if (!strcmp(s, "--data")) a->data = val;
            else if (!strcmp(s, "--json")) a->json = val;
            else if (!strcmp(s, "--sample")) {
                if (!cli_parse_int(val, 1, 1000000000L, &a->sample)) return fail("--sample needs a positive integer, got '%s'", val);
            } else if (!strcmp(s, "--layer")) {
                if (!cli_parse_int(val, 1, 1000, &n)) return fail("--layer needs a positive integer (1-based), got '%s'", val);
                if (net_has_attention(st->net)) {
                    if (seq_attention_layer(st->net, (int)n) < 0)
                        return fail("--layer %s: the model has fewer attention layers (blocks)", val);
                    a->attn_n = (int)n;
                } else if ((a->layer = seq_recurrent_layer(st->net, (int)n)) < 0)
                    return fail("--layer %s: the model has fewer recurrent layers (rnn/lstm/gru)", val);
            } else {
                if (!cli_parse_int(val, 1, 100000, &n)) return fail("--unit needs a positive integer (1-based), got '%s'", val);
                a->unit = (int)n - 1;
            }
            continue;
        }
        if (cli_is_option(s)) {
            int r = cli_train_option(argc, argv, &i, &a->o, &a->mask);
            if (r < 0) return 1;
            if (r) continue;
        }
        return fail("unexpected '%s' (for a text model: trace --text \"some text\" or --sample N --data FILE)", s);
    }
    if (a->text) {
        uint32_t *cp = NULL;
        size_t m = 0, bad = 0, k;
        if (nmz_utf8_decode(a->text, strlen(a->text), &cp, &m, &bad) != NMZ_OK) return lib_fail("--text");
        m = nmz_text_normalize(cp, m, v->normalize); /* the model's normalisation (e.g. no tashkeel) */
        if (m < 2 || m > 10000) {
            free(cp);
            return fail("--text needs at least 2 characters (the net predicts each next one)%s", NULL);
        }
        a->T = (int)m - 1;
        a->ids = malloc(m * sizeof *a->ids);
        a->tgt = malloc(m * sizeof *a->tgt);
        if (!a->ids || !a->tgt) {
            free(cp);
            return fail("out of memory%s", NULL);
        }
        for (k = 0; k < m; k++) {
            int id = nmz_vocab_index(v, cp[k]);
            if (id < 0) {
                char lbl[24];
                fprintf(stderr, "error: '%s' (U+%04X) is not in the model's vocabulary (`show vocab` lists it)\n",
                        cli_char_label(cp[k], lbl, sizeof lbl), (unsigned)cp[k]);
                free(cp);
                return 1;
            }
            if (k + 1 < m) a->ids[k] = id;
            if (k > 0) a->tgt[k - 1] = id;
        }
        free(cp);
    } else if (a->sample) {
        nmz_dataset *ds = NULL;
        int t;
        if (!a->data) return fail("--sample N needs --data FILE (the text to take sequence N from)%s", NULL);
        if (cli_load_data(st, a->data, 0, (int)a->sample, -1, a->o.seq_len, &ds)) return 1;
        if (a->sample > ds->n_samples) {
            fprintf(stderr, "error: sequence %ld is out of range (1..%d)\n", a->sample, ds->n_samples);
            nmz_dataset_free(ds);
            return 1;
        }
        a->T = ds->time_steps;
        a->ids = malloc((size_t)a->T * sizeof *a->ids);
        a->tgt = malloc((size_t)a->T * sizeof *a->tgt);
        if (!a->ids || !a->tgt) {
            nmz_dataset_free(ds);
            return fail("out of memory%s", NULL);
        }
        for (t = 0; t < a->T; t++) {
            a->ids[t] = (int)ds->x[(size_t)(a->sample - 1) * a->T + t];
            a->tgt[t] = (int)ds->y[(size_t)(a->sample - 1) * a->T + t];
        }
        nmz_dataset_free(ds);
    } else {
        return fail("give a sequence: trace --text \"some text\" (or --sample N --data FILE)%s", NULL);
    }
    if (a->pos >= a->T) {
        fprintf(stderr, "error: --pos %d: the text has positions 0..%d\n", a->pos, a->T - 1);
        return 1;
    }
    {
        int ctx = nmz_net_context_length(st->net);
        if (ctx > 0 && a->T > ctx) {
            fprintf(stderr, "error: the text has %d positions but the model's context window is %d characters (use a "
                            "shorter --text)\n", a->T, ctx);
            return 1;
        }
    }
    a->po.full = a->full;
    a->po.max_rows = a->full ? 0 : 24;
    a->po.max_terms = a->full ? 0 : 6;
    a->po.at_set = a->unit >= 0;
    return 0;
}

static int seq_tensors(const seq_args *a, int V, int last_only, nmz_tensor *x, nmz_tensor *t) {
    int xs[2], ts[3], k;
    xs[0] = ts[0] = 1;
    xs[1] = ts[1] = a->T;
    ts[2] = V;
    if (nmz_tensor_reshape(x, 2, xs) != NMZ_OK || nmz_tensor_reshape(t, 3, ts) != NMZ_OK) return 1;
    nmz_tensor_zero(t);
    for (k = 0; k < a->T; k++) {
        x->data[k] = (float)a->ids[k];
        if (!last_only || k == a->T - 1) t->data[(size_t)k * V + a->tgt[k]] = 1.0f;
    }
    return 0;
}

static int run_trace_seq(cli_state *st, int argc, char **argv, int apply) {
    seq_args a;
    nmz_trace_recorder *rec = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_vocab *v = nmz_net_vocab(st->net);
    seq_survival sv;
    double L = 0, *grad_e = NULL;
    int rc = 1, V = nmz_net_output_size(st->net);
    memset(&sv, 0, sizeof sv);
    if (parse_seq_args(st, argc, argv, &a)) goto out;
    if (!v || v->size != V) {
        fail("this sequence model has no matching vocabulary%s", NULL);
        goto out;
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) goto lib;
    /* 1. the loss of the last step alone, followed back through time */
    if (seq_tensors(&a, V, 1, &x, &t)) goto lib;
    nmz_net_set_trace(st->net, nmz_trace_recorder_fn, rec);
    if (nmz_net_forward_mode(st->net, &x, 0, NULL) != NMZ_OK || nmz_net_backward(st->net, &t, NULL) != NMZ_OK) goto lib;
    if (seq_survival_collect(rec, a.layer, a.T, &sv)) seq_survival_free(&sv); /* (no recurrent layer: no view) */
    if (net_has_attention(st->net)) { /* |dL/dx_t| at the embedding output */
        size_t i;
        free(grad_e);
        grad_e = calloc((size_t)a.T, sizeof *grad_e);
        for (i = 0; grad_e && i < nmz_trace_recorder_count(rec); i++) {
            const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
            const nmz_tensor *de = nmz_trace_find(ev, "dL/de");
            int k, d;
            if (ev->phase != NMZ_TRACE_BACKWARD || strcmp(ev->layer_type, "embedding") || !de || de->rank != 3) continue;
            for (k = 0; k < a.T; k++) {
                double sq = 0;
                for (d = 0; d < de->shape[2]; d++) sq += (double)de->data[(size_t)k * de->shape[2] + d] * de->data[(size_t)k * de->shape[2] + d];
                grad_e[k] = sqrt(sq);
            }
        }
    }
    nmz_trace_recorder_clear(rec);
    /* 2. the real pass: every step's loss */
    if (seq_tensors(&a, V, 0, &x, &t)) goto lib;
    if (nmz_net_forward_mode(st->net, &x, apply, NULL) != NMZ_OK || nmz_net_backward(st->net, &t, &L) != NMZ_OK) goto lib;
    if (a.o.clip_norm > 0 && nmz_net_clip_gradients(st->net, a.o.clip_norm, NULL, NULL) != NMZ_OK) goto lib;
    if (apply ? nmz_net_optimizer_step(st->net, &a.o, a.o.learning_rate) != NMZ_OK
              : nmz_net_optimizer_preview(st->net, &a.o, a.o.learning_rate) != NMZ_OK)
        goto lib;
    nmz_net_set_trace(st->net, NULL, NULL);
    if (nmz_trace_recorder_status(rec) != NMZ_OK) {
        fail("out of memory while recording the trace%s", NULL);
        goto out;
    }
    if (net_has_attention(st->net)) {
        printf("%s of one sequence (%d positions) through a Transformer: attention step by step\n",
               apply ? "STEP" : "TRACE", a.T);
        print_attn_trace(rec, v, &a.po, a.pos, a.attn_n, a.head, grad_e, st->net);
        print_update_section(rec, &a.po, apply);
    } else {
        printf("%s of one sequence (%d steps): every value of the forward and backward pass, unrolled through time\n",
               apply ? "STEP" : "TRACE", a.T);
        print_seq_trace(rec, v, &a.po, apply, a.unit, a.layer, &sv);
    }
    printf("\n");
    print_rule();
    if (apply) {
        printf("Weights updated (training step %ld). Loss before the step: %.6g\n", nmz_net_step(st->net), L);
        st->dirty = 1;
    } else {
        printf("Loss %.6g (perplexity %.3f). Nothing was changed; `step` with the same arguments applies the update.\n", L,
               exp(L));
    }
    if (a.json && write_json(rec, a.json)) goto out;
    rc = 0;
    goto out;
lib:
    nmz_net_set_trace(st->net, NULL, NULL);
    lib_fail(apply ? "step" : "trace");
out:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    seq_survival_free(&sv);
    free(grad_e);
    free(a.ids);
    free(a.tgt);
    return rc;
}

static int run_trace(cli_state *st, int argc, char **argv, int apply) {
    sample_args a;
    nmz_trace_recorder *rec = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int rc = 1;
    double L;
    if (!need_net(st)) return 1;
    if (nmz_net_layer_count(st->net) == 0) return fail("the network has no layers%s", NULL);
    if (nmz_net_is_sequence(st->net)) return run_trace_seq(st, argc, argv, apply);
    if (parse_sample(st, argc, argv, &a, 1, 1)) goto out;
    if (sample_tensors(st, &a, &x, &t)) goto lib;
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) goto lib;
    nmz_net_set_trace(st->net, nmz_trace_recorder_fn, rec);
    /* trace = evaluation-mode pass + preview (changes nothing); step = a real training step */
    if (nmz_net_forward_mode(st->net, &x, apply, NULL) != NMZ_OK || nmz_net_backward(st->net, &t, &L) != NMZ_OK)
        goto lib;
    if (a.o.clip_norm > 0 && nmz_net_clip_gradients(st->net, a.o.clip_norm, NULL, NULL) != NMZ_OK) goto lib;
    if (apply ? nmz_net_optimizer_step(st->net, &a.o, a.o.learning_rate) != NMZ_OK
              : nmz_net_optimizer_preview(st->net, &a.o, a.o.learning_rate) != NMZ_OK)
        goto lib;
    nmz_net_set_trace(st->net, NULL, NULL);
    if (nmz_trace_recorder_status(rec) != NMZ_OK) {
        fail("out of memory while recording the trace%s", NULL);
        goto out;
    }
    printf("%s for one sample%s: every value of the forward and backward pass\n", apply ? "STEP" : "TRACE",
           a.sample ? "" : "");
    if (a.sample) printf("(sample %ld of %s)\n", a.sample, a.data);
    print_trace_all(rec, &a.po, apply);
    printf("\n");
    print_rule();
    if (apply) {
        printf("Weights updated (training step %ld). Loss before the step: %.6g\n", nmz_net_step(st->net), L);
        st->dirty = 1;
    } else {
        printf("Loss %.6g. Nothing was changed; run `step` with the same arguments to apply this update.\n", L);
    }
    if (a.json && write_json(rec, a.json)) goto out;
    rc = 0;
    goto out;
lib:
    nmz_net_set_trace(st->net, NULL, NULL);
    lib_fail(apply ? "step" : "trace");
out:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    sample_free(&a);
    return rc;
}

static int cmd_trace_fwd(cli_state *st, int argc, char **argv) { return run_trace(st, argc, argv, 0); }
static int cmd_step_fwd(cli_state *st, int argc, char **argv) { return run_trace(st, argc, argv, 1); }

static int cmd_gradcheck(cli_state *st, int argc, char **argv) {
    sample_args a;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result r;
    int rc = 1;
    if (!need_net(st)) return 1;
    memset(&a, 0, sizeof a);
    if (nmz_net_is_sequence(st->net)) {
        seq_args sa;
        int ok = !parse_seq_args(st, argc, argv, &sa) && !seq_tensors(&sa, nmz_net_output_size(st->net), 0, &x, &t);
        free(sa.ids);
        free(sa.tgt);
        if (!ok) goto out;
    } else {
        if (parse_sample(st, argc, argv, &a, 0, 1)) goto out;
        if (sample_tensors(st, &a, &x, &t)) goto out;
    }
    if (nmz_net_gradcheck_mode(st->net, &x, &t, 1e-3, 0, 0, 0, &r) != NMZ_OK) {
        lib_fail("gradcheck");
        goto out;
    }
    printf("Numerical gradient check: %zu gradients compared with (L(w+e) - L(w-e)) / 2e, e = 0.001\n", r.checked);
    printf("  max |backprop - numeric| = %.3g\n", r.max_abs_err);
    printf("  largest mismatch: %s of %s %d, index %zu: backprop %.6g vs numeric %.6g\n", r.worst_param,
           r.worst_layer < 0 ? "input" : "layer", r.worst_layer < 0 ? 0 : r.worst_layer, r.worst_index,
           r.worst_analytic, r.worst_numeric);
    if (r.kinks)
        printf("  skipped %zu check(s) where a relu changed side or a max-pool winner changed within +-e:\n"
               "  the loss has a kink there, so (L(w+e) - L(w-e)) / 2e is not a derivative\n", r.kinks);
    if (r.failures == 0)
        printf("PASS: backpropagation agrees with the numerical derivative\n");
    else
        printf("FAIL: %zu gradient(s) differ\n", r.failures);
    rc = r.failures ? 1 : 0;
out:
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    sample_free(&a);
    return rc;
}

/* ------------------------------------------------------------- save/load */

static int cmd_save(cli_state *st, int argc, char **argv) {
    const char *path = NULL;
    unsigned flags = 0;
    int i;
    if (!need_net(st)) return 1;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-optimizer"))
            flags |= NMZ_SAVE_NO_OPTIMIZER;
        else if (!path && !cli_is_option(argv[i]))
            path = argv[i];
        else
            return fail("usage: save [FILE] [--no-optimizer]%s", NULL);
    }
    if (!path) path = st->path;
    if (!path) return fail("no file name yet: use `save FILE`%s", NULL);
    if (nmz_net_save_ex(st->net, path, flags) != NMZ_OK) return lib_fail("save");
    cli_timing("%s: model written", path);
    if (path != st->path) cli_set_path(st, path);
    st->dirty = 0;
    printf("Saved to %s\n", st->path);
    return 0;
}

static int cmd_load(cli_state *st, int argc, char **argv) {
    nmz_net *net = NULL;
    if (argc != 2) return fail("usage: load FILE%s", NULL);
    if (nmz_net_load(&net, argv[1]) != NMZ_OK) return lib_fail("load");
    cli_timing("%s: model read", argv[1]);
    cli_replace_net(st, net, argv[1]);
    if (st->oneshot) return 0; /* -m FILE: stay quiet */
    printf("Loaded %s: %d input(s) %s %d output(s), %zu parameters\n", argv[1], nmz_net_input_size(net),
           sym("→", "->"), nmz_net_output_size(net), nmz_net_param_count(net));
    return 0;
}

static void print_line(const char *line, void *user) {
    (void)user;
    printf("%s\n", line);
}

/* import-gpt2 DIR: a Hugging Face GPT-2 checkpoint as a NeuroMZ model (library decision 176) */
static int cmd_import_gpt2(cli_state *st, int argc, char **argv) {
    nmz_net *net = NULL;
    if (argc != 2) return fail("usage: import-gpt2 DIR   (config.json, model.safetensors, vocab.json, merges.txt)%s", NULL);
    if (nmz_import_gpt2(&net, argv[1], print_line, NULL) != NMZ_OK) return lib_fail("import-gpt2");
    cli_replace_net(st, net, NULL);
    printf("Imported %s: %zu parameters, context %d tokens%s\n", argv[1], nmz_net_param_count(net),
           nmz_net_context_length(net), st->output ? "" : " (save it with `save FILE` or -o FILE)");
    return 0;
}

static int cmd_clear(cli_state *st, int argc, char **argv) {
    (void)argv;
    if (argc != 1) return fail("clear takes no arguments%s", NULL);
    if (!st->net) {
        printf("(no network loaded)\n");
        return 0;
    }
    cli_replace_net(st, NULL, NULL);
    st->dirty = 0;
    printf("Network cleared.\n");
    return 0;
}

/* set --device D: the session's device, checked now (no network needed) */
static int set_device(cli_state *st, const char *d) {
    char old[sizeof st->device], value[16], why[320];
    const char *tag;
    int old_set = st->device_set;
    snprintf(old, sizeof old, "%s", st->device);
    if (cli_device_set(st, d, 1)) return 1;
    if (cli_device_apply(st)) { /* keep the device that worked */
        snprintf(st->device, sizeof st->device, "%s", old);
        st->device_set = old_set;
        st->device_ready = 0;
        return 1;
    }
    cli_device_describe(st, value, sizeof value, &tag, why, sizeof why);
    printf("Device: %s %s %s\n", value, tag, why);
    return 0;
}

static int cmd_set(cli_state *st, int argc, char **argv) {
    nmz_train_opts o;
    unsigned mask = 0;
    int i, others = 0;
    if (argc < 2) return fail("usage: set OPTION VALUE ... (see `help set`)%s", NULL);
    for (i = 1; i < argc; i++) { /* the device first: it needs no network */
        const char *d = NULL;
        int r = device_option(argc, argv, &i, &d);
        if (r < 0 || (r > 0 && set_device(st, d))) return 1;
        if (r == 0) others = 1;
    }
    if (!others) return 0;
    if (!need_net(st)) return 1;
    o = *nmz_net_train_config(st->net);
    for (i = 1; i < argc; i++) {
        int r;
        const char *d;
        if (device_option(argc, argv, &i, &d)) continue;
        if (!strcmp(argv[i], "--normalize")) {
            nmz_norm n;
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || nmz_norm_parse(v, &n) != NMZ_OK) return v ? lib_fail("--normalize") : 1;
            if (nmz_net_set_normalization(st->net, n) != NMZ_OK) return lib_fail("--normalize");
            printf("Normalization: %s%s\n", nmz_norm_name(n), n ? " (fitted at the next train)" : "");
            continue;
        }
        r = cli_train_option(argc, argv, &i, &o, &mask);
        if (r < 0) return 1;
        if (r == 0) return fail("unknown setting '%s' (see `help set`)", argv[i]);
    }
    *nmz_net_train_config(st->net) = o;
    st->dirty = 1;
    printf("Training config: ");
    cli_print_train_config(&o);
    return 0;
}

static int cmd_reinit(cli_state *st, int argc, char **argv) {
    uint64_t seed = 42u;
    if (!need_net(st)) return 1;
    if (argc > 2 || (argc == 2 && !cli_parse_u64(argv[1], &seed))) return fail("usage: reinit [SEED]%s", NULL);
    if (nmz_net_reinit(st->net, seed) != NMZ_OK) return lib_fail("reinit");
    st->dirty = 1;
    printf("New random weights (seed %llu); training steps and optimizer state reset.\n", (unsigned long long)seed);
    return 0;
}

/* ------------------------------------------------------------------ help */

typedef struct cmd {
    const char *name;
    int (*fn)(cli_state *, int, char **);
    const char *usage;
    const char *help;
} cmd;

static int cmd_help(cli_state *st, int argc, char **argv);
static int cmd_quit(cli_state *st, int argc, char **argv) {
    (void)argc;
    (void)argv;
    st->quit = 1;
    return 0;
}

static const cmd k_cmds[] = {
    {"new", cmd_new, "new INPUT LAYER... [options]  |  new --preset NAME",
     "Create a network. INPUT is a size (784) or an image shape (1x28x28, or 28x28).\n"
     "  Layers (each one argument):\n"
     "    N[:ACT][:INIT]                     dense layer, e.g. 64:relu, 10:softmax, 4:tanh:xavier\n"
     "    conv:F:K[:ACT][:INIT][:stride=S][:pad=P|same]   e.g. conv:8:3:relu, conv:16:5:relu:pad=same\n"
     "    pool:K[:stride=S]                  max pooling, e.g. pool:2\n"
     "    flatten | dropout:RATE             (a flatten is inserted automatically before dense layers)\n"
     "  activations: linear sigmoid tanh relu leaky_relu[=ALPHA] softmax    inits: auto xavier he\n"
     "  Text models: INPUT `text` with --data FILE (builds the character vocabulary), then\n"
     "    embed:D  rnn:H  lstm:H[:forget_bias=F]  gru:H  (inits: auto = orthogonal, xavier, he)  vocab\n"
     "    e.g. new text embed:32 lstm:64 dropout:0.2 lstm:64 vocab --data FILE   (stacked)\n"
     "    --items/--no-items, --strip-diacritics (Arabic tashkeel + tatweel), --unify-alef (أ إ آ -> ا)\n"
     "  Transformers (decoder-only, GPT-style), text input:\n"
     "    pos:learned:CTX | pos:sin:CTX     position encoding; CTX = the context window\n"
     "    block[:heads=H][:head_dim=K][:ff=F][:gelu|relu][:dropout=R]   pre-LN block (H=4, K=D/H, F=4D)\n"
     "    attn[:heads=H][:head_dim=K]  ffn[:F][:gelu|relu]  ln          the parts on their own\n"
     "    vocab:tied                        output = the embedding matrix, transposed (weight tying)\n"
     "    e.g. new text embed:64 pos:learned:128 block:heads=4 block:heads=4 ln vocab:tied --data FILE\n"
     "    defaults: AdamW (weight decay 0.1 on weight matrices), warm-up + cosine per batch, clip 1\n"
     "  Quick mode: new 2 4 1   (defaults chosen and explained).\n"
     "  Presets: mnist-cnn mnist-mlp cifar10-cnn cifar10-vgg names char-rnn names-lstm char-lstm\n"
     "           arabic-text names-gpt char-gpt arabic-gpt\n"
     "  options: --loss mse|ce --normalize none|minmax|zscore --seed N\n"
     "           --optimizer sgd|adam|adamw --lr X --momentum X --beta1 X --beta2 X --eps X\n"
     "           --weight-decay X --decay-all --warmup N (batches)\n"
     "           --schedule constant|step|cosine|warmup-cosine --step-size N --gamma X --min-lr X\n"
     "           --batch N --epochs N --target-loss X --no-shuffle --device auto|cpu|cuda"},
    {"show", cmd_show, "show [weights [--full] [--csv FILE] | filters | vocab | params | device | gates [--text T | --data FILE] | attention [--text T | --data FILE] | sample N [--data SPEC] | importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N]]",
     "Describe the network; `weights` prints the parameters, the first 12 columns of each matrix (--full: every\n"
     "  column, in blocks of 12; --csv FILE writes every parameter as layer,tensor,shape,index,value with 9\n"
     "  significant digits), `filters` draws the conv kernels as\n"
     "  ASCII heatmaps, `sample N` draws sample N (default from mnist:test) with the prediction,\n"
     "  `vocab` lists a text model's characters. `gates` runs a text (--text, or --data FILE with\n"
     "  --from K --chars N, default 20000 characters) through an LSTM/GRU model and summarises its\n"
     "  gates: means, how often they are near 0 or 1, the forget/update gate per unit, memory half-lives.\n"
     "  `attention` (Transformers): a heatmap of query x key positions for --layer N --head H (1-based,\n"
     "  default 1 1; --full: all positions), and for every head what it mostly attends to (previous\n"
     "  character, itself, start of the word, ...) - measured over the text (default 4000 characters of\n"
     "  --data), in windows of the context length. Without --text/--data, gates and attention use the\n"
     "  first 2000 characters of the file the model was trained on. `params`: parameters per layer and\n"
     "  per component. `device`: where networks compute (CPU or GPU), why, the GPU's memory, and which\n"
     "  devices this build can use (no network needed). `importance`: permutation importance of the inputs on\n"
     "  --data FILE, ranked with 95% intervals and the first layer's weights; --groups inputs|features|ages[:N]|\n"
     "  NAME=COLS;NAME=COLS or @FILE (one NAME=COLS per line); groups may overlap, each is permuted on its own\n"
     "  pass; repeat r uses seed --seed + r (printed), and with several targets the increase of each target's own\n"
     "  loss term is shown (remotely: a job on the server; --detach, --queue-batch B)."},
    {"train", cmd_train, "train DATA... [options]",
     "Train. DATA is a CSV file (first INPUTS columns are inputs, the rest targets; a text label column\n"
     "  is one-hot encoded), a .nmzd file (`pack`), `mnist` (the training set, after `cmake --build build --target data`)\n"
     "  or an IDX images file. Several files, a glob ('m*.csv') or @LIST (a file of paths) are one run: each epoch\n"
     "  goes through them in turn (--shuffle-files --seed N: a new order every epoch), with one schedule, one\n"
     "  validation and one early stopping; the best epoch is kept. --lr-steps 1e-3x3,3e-4x3: a rate per run of\n"
     "  epochs. Columns: --inputs/--targets SPEC (index, A-B, NAME, NAME..NAME). Windows of a series: --window N\n"
     "  [--stride S] [--horizon H] [--series COL] [--window-scale none|minmax|zscore|last] [--scale-columns SPEC]\n"
     "  [--scale-ref COL] [--scale-targets none|same|diff, or one per target: diff,diff,none] [--window-scale\n"
     "  minmax:LO,HI] [--scale-only COLS: divided by the window's scale, not shifted] [--window-rows COL: only rows\n"
     "  where COL is nonzero end a window]. --shuffle-files-from N: the listed order for the epochs before N, then\n"
     "  a new order every epoch. Normalisation: --normalize-from FILE, --normalize-groups\n"
     "  feature|channel (a warning when it was fitted on few rows). Remotely: --detach (print the job and\n"
     "  return; `jobs wait ID`), --queue-batch B (the job joins batch B, `help batch`).\n"
     "  Options override the stored config for this run only (use `set` to change it):\n"
     "  --limit N (first N samples) --epochs N --batch N --lr X --optimizer sgd|adam --schedule ...\n"
     "  --every N --quiet --header/--no-header. A live progress line is shown on terminals.\n"
     "  Validation: --val F (the last fraction F of DATA) or --val-file FILE (a separate set; then all\n"
     "  of DATA trains). Text models: --seq-len N --carry/--no-carry --clip X --patience N.\n"
     "  AdamW: --weight-decay X --decay-all; per-batch schedule: --schedule warmup-cosine --warmup N.\n"
     "  --device auto|cpu|cuda: where this run computes (default: the session's, see `show device`); on a\n"
     "  GPU the line after training reports the GPU memory used. Out of GPU memory: try a smaller --batch."},
    {"test", cmd_test, "test DATA [--limit N] [--out FILE.csv] [--inputs/--targets/--window ...] [--detach] [--queue-batch B]",
     "Loss and accuracy on a dataset (`mnist` = the 10 000 test images), a confusion matrix for a classifier,\n"
     "  each head's loss for a heads model; --out FILE: every row's predictions beside its targets (%.9g).\n"
     "  Remotely --detach makes it a job and returns (`jobs wait ID` prints the loss)."},
    {"predict", cmd_predict, "predict X1 ... Xn  |  predict --rows FILE|-  |  predict --sample N [--data SPEC]  |  predict --data FILE [--out FILE.csv] [--limit N]",
     "Run one sample forward and print the outputs; --rows FILE (- = standard input): one sample per line,\n"
     "  printed as single predictions are (remotely in as few requests as the server's max_frame allows);\n"
     "  with --data FILE (and no --sample): every row of the file, one line each with 9 significant digits,\n"
     "  to --out FILE or standard output (remotely: a job on the server; --detach, --queue-batch B).\n"
     "  Remotely the first prediction of a session says where it was computed (--quiet before the command: never)."},
    {"trace", cmd_trace_fwd, "trace (X1 ... Xn --target T... | --sample N [--data SPEC] | --text TEXT) [--at F,Y,X] [--unit J] [--json FILE] [--full]",
     "Run ONE sample forward and backward and print every value with its formula; conv layers show\n"
     "  the receptive-field patch, the kernel, the products and the sum at one output position\n"
     "  (--at FILTER,ROW,COL, 1-based; default: filter 1 at the centre), max-pool shows the window and\n"
     "  its winner. Nothing is changed (evaluation mode; the update is only previewed).\n"
     "  --target may be a class name; with --sample the dataset label is the target.\n"
     "  Text models: trace --text \"Alice was\" (or --sample N --data FILE) shows the recurrent layer\n"
     "  unrolled through time for unit --unit J: rnn h_t = tanh(...); lstm every gate i f g o, c_t and\n"
     "  h_t with bars; gru z, r, h~ and h_t. Then heatmaps over time (all hidden units, or the gates of\n"
     "  one cell and the forget/update gate of every cell), backpropagation through time and how the\n"
     "  gradient of the last character vanishes (along h, and along the LSTM cell state c).\n"
     "  Stacked models: --layer N shows the N-th recurrent layer.\n"
     "  Transformers: one query position (--pos P, 0-based; default the last) in one layer and head\n"
     "  (--layer N, --head H; default layer 1 and its most decisive head): q, every k, the raw scores,\n"
     "  the causal mask, the softmax weights as bars with the characters, why the winner wins, the\n"
     "  weighted sum of the values; then all heads at that position, a heatmap, what each head\n"
     "  attends to, the residual stream, the prediction and the direct gradient path."},
    {"step", cmd_step_fwd, "step (same arguments as trace) [--lr X] [--optimizer ...]",
     "Like trace, but in training mode and the weight update is applied: one step you can follow."},
    {"generate", cmd_generate,
     "generate [--prime TEXT | --prime-file FILE] [--length N] [--temperature X] [--top-k K] [--top-p P] [--repetition-penalty R] [--seed N] [--count N] [--data FILE] [--new-only] [--context N] [--no-cache] [--stop TEXT ...] [--end] [--continuation]",
     "Sample text from a character model. Line-per-item models (names) print --count distinct items\n"
     "  (default 10), each ended by the end-of-item token; items that occur in the training data are\n"
     "  marked and --new-only skips them (the model stores its training file's path and a hash of each\n"
     "  item; --data FILE checks another list). Running-text models print --length characters (300).\n"
     "  --temperature < 1 is safer/more repetitive, > 1 wilder; --top-k K samples among the K most\n"
     "  likely characters only; the same --seed gives the same text.\n"
     "  Transformers use a KV cache (one new position per step); past the context window the newest half\n"
     "  is kept and re-encoded. --context N uses a smaller window; --no-cache recomputes the whole window\n"
     "  at every step (same text, slower: the reference the cache is tested against).\n"
     "  Models with a BPE tokenizer count --length in tokens; --stop TEXT ends the output where TEXT appears\n"
     "  (\\n for a newline; repeatable: the first of them ends it, and none is printed), --end at\n"
     "  <|endoftext|>. --top-p P samples among the most likely tokens whose probabilities add up to P\n"
     "  (nucleus; after --top-k); --repetition-penalty R (> 1) makes tokens already in the text less likely.\n"
     "  One running text is printed as it is generated (also from a server with generate-stream);\n"
     "  --continuation prints the generated text only, --prime-file FILE takes a prime with newlines.\n"
     "  In the shell the model stays loaded and a Transformer's cache is kept between generates: a prime\n"
     "  that extends the previous text (prime and output) encodes only its new part (a chat's history).\n"
     "  A program driving the shell: `neuromz --marker TEXT` prints TEXT after each command."},
    {"chat", cmd_chat, "chat [--say TEXT ...] [--length N] [--temperature X] [--top-k K] [--seed S]",
     "A conversation with a text model that has a BPE tokenizer (a dialogue fine-tune, or an imported GPT-2):\n"
     "  each line you type is a turn; the model answers in the format it was trained on\n"
     "  (\"User: ...\" / \"Assistant: ...\", conversations separated by <|endoftext|>) and stops at the end of\n"
     "  its turn (the next \"User:\", <|endoftext|>, or --length tokens, default 200). The history keeps the\n"
     "  newest turns that fit the context window. --say TEXT (repeatable) plays scripted turns instead of\n"
     "  reading them; /reset starts over, /quit ends. Defaults: temperature 0.8, top-k 40."},
    {"compare", cmd_compare, "compare MODEL.nmz [MODEL.nmz ...] (--text TEXT | --data FILE [--from K] [--chars N]) [--layer N] [--full]",
     "Gradient survival side by side: for each trained text model (e.g. an rnn, an lstm and a gru\n"
     "  trained on the same data), how much of the LAST character's loss gradient reaches the step k\n"
     "  characters back - along h, along an LSTM's cell state c, and the product of the forget (LSTM)\n"
     "  or update (GRU) gates. With --data the text is --chars characters (default 65) from offset --from.\n"
     "  Transformers are compared at the input of their first block: attention reaches every earlier\n"
     "  position directly (the text must fit the context window)."},
    {"gradcheck", cmd_gradcheck, "gradcheck (X1 ... Xn --target T... | --sample N [--data SPEC] | --text TEXT)",
     "Compare every backprop gradient with a numerical derivative (L(w+e)-L(w-e))/2e."},
    {"pack", cmd_pack, "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto]",
     "Convert a CSV file to .nmzd (binary float32 with the shape and column names, docs/DESIGN.md of the\n"
     "  library section 7.1): read in a fraction of the time, smaller than long decimals, and uploaded as it\n"
     "  is in remote mode. A column of labels keeps its class names. The header is decided as `train`\n"
     "  decides it unless --header/--no-header. Default output: FILE.nmzd beside FILE.csv.\n"
     "  --f64-columns SPEC keeps those columns as float64 (names, indices or ranges, as --inputs), and\n"
     "  --f64-columns auto every column float32 cannot hold exactly (prices such as 2650.123): windows are\n"
     "  then scaled from the exact values, as from the CSV. Such a file is .nmzd version 2, which NeuroMZ\n"
     "  before 2.0.0's float64 columns (and a server without capability nmzd-f64) refuses."},
    {"save", cmd_save, "save [FILE] [--no-optimizer]",
     "Save (portable .nmz). Optimizer state is included so training can resume; --no-optimizer omits it."},
    {"load", cmd_load, "load FILE", "Load a .nmz model (format 2 or 3)."},
    {"import-gpt2", cmd_import_gpt2, "import-gpt2 DIR",
     "Import a Hugging Face GPT-2 checkpoint (e.g. openai-community/gpt2: config.json, model.safetensors,\n"
     "  vocab.json, merges.txt in DIR) as a NeuroMZ model: embedding, learned positions, pre-LN blocks with\n"
     "  gelu_tanh, the tied LM head without bias, GPT-2's BPE tokenizer. Then generate, chat, train, save."},
    {"set", cmd_set, "set OPTION VALUE ...",
     "Change the stored training configuration (--lr, --optimizer, --schedule, --batch, --epochs, ...)\n"
     "  or the input normalization (--normalize none|minmax|zscore; refitted at the next train).\n"
     "  set --device auto|cpu|cuda: where this session's networks compute from now on (no network needed;\n"
     "  not stored in the model: model files are the same on every device)."},
    {"reinit", cmd_reinit, "reinit [SEED]", "Start over with new random weights (default seed 42)."},
    {"clear", cmd_clear, "clear", "Unload the current network."},
    {"help", cmd_help, "help [COMMAND]", "Show help."},
    {"quit", cmd_quit, "quit", "Leave the shell (also: exit, Ctrl-D)."},
    {"exit", cmd_quit, "exit", NULL},
};

/* the server's own commands (cmd_server.c), for `help TOPIC` (C20) */
static const struct {
    const char *name, *usage, *help;
} k_server_help[] = {
    {"jobs", "jobs list [--state S] [--queue-batch B] [--all-projects] [--limit N] | jobs show|wait|cancel|retry|delete ID... | jobs output ID [--out FILE]",
     "The jobs on the server (remote mode): training, predict (`predict --data`, `test --out`) and importance\n"
     "  jobs. `list` shows the newest first with their type, state and progress (mini-batches, rows or passes);\n"
     "  the count is of the jobs --state/--queue-batch let through. A job is queued, then preparing (reading\n"
     "  the model and the data, with the time so far), then running, then succeeded, failed or cancelled.\n"
     "  `show ID`: its record, the setup time and the result. `wait ID...`: follows each job to its end and\n"
     "  prints its outcome as the command that made it would (a training summary, a predict job's rows, an\n"
     "  importance ranking); the exit status is 0 only when every job succeeded. `output ID [--out FILE]`: a\n"
     "  predict job's rows (CSV, %.9g). `cancel` stops a queued or running job, `retry` runs a failed,\n"
     "  cancelled or interrupted one again, `delete` forgets finished jobs (a running one is refused: cancel\n"
     "  it first). A project's trainers act on their own jobs, its owners on every job; readers only look.\n"
     "  Submitting without waiting: `train ... --detach` (also test, predict --data, show importance) prints\n"
     "  the job id and returns at once; --json gives it as \"job\"."},
    {"datasets", "datasets list | datasets upload FILE... [--format csv|nmzd|text] | datasets delete NAME...",
     "The datasets on the server (remote mode). `upload` sends files without starting a job: a glob\n"
     "  ('m*.csv') or @LIST works, each dataset is named after its file and its SHA-256 (printed, and in\n"
     "  --json as \"datasets\": [{\"file\", \"name\"}]), and a file the server already has is not sent again\n"
     "  (the program remembers each file's hash; an upload cut off resumes where the server is). Job\n"
     "  commands take those names where they take a file: `train NAME`, `test NAME`, `predict --data NAME`,\n"
     "  `show importance --data NAME`, `--val-file NAME` (a local file of the same name wins). `list` shows\n"
     "  them, `delete` removes them (refused while a job reads one)."},
    {"batch", "batch create [LABEL] | batch list [--limit N] | batch show|cancel|delete B...",
     "Batches group jobs on the server (one per file of a study, say) and add up their progress. `create`\n"
     "  makes one and prints its id; `train ... --queue-batch B` (also test, predict --data, show importance)\n"
     "  puts a job into it; `list` and `show progress-status` show each batch's jobs and mini-batches; `show B`\n"
     "  lists its jobs; `cancel B` stops its queued and running jobs; `delete B` forgets a finished batch and\n"
     "  its jobs. (--batch N is something else: the mini-batch size of training.)"},
};

void cli_print_help(const char *topic) {
    size_t i;
    if (topic) {
        for (i = 0; i < sizeof k_cmds / sizeof k_cmds[0]; i++)
            if (!strcmp(k_cmds[i].name, topic) && k_cmds[i].help) {
                printf("usage: %s\n%s\n", k_cmds[i].usage, k_cmds[i].help);
                return;
            }
        for (i = 0; i < sizeof k_server_help / sizeof k_server_help[0]; i++)
            if (!strcmp(k_server_help[i].name, topic)) {
                printf("usage: %s\n%s\n", k_server_help[i].usage, k_server_help[i].help);
                return;
            }
        printf("No help for '%s'.\n", topic);
        return;
    }
    printf("NeuroMZ %s — an educational neural-network engine\n\n", NMZ_VERSION_STRING);
    printf("Commands:\n");
    for (i = 0; i < sizeof k_cmds / sizeof k_cmds[0]; i++)
        if (k_cmds[i].help) printf("  %s\n", k_cmds[i].usage);
    printf("\nOne-shot use from the shell:  neuromz [-m MODEL] COMMAND ARGS... [-o MODEL]\n"
           "  -m FILE  load a model before the command     -o FILE  save the model after it\n"
           "  --ascii  plain ASCII formulas (no Greek letters)\n"
           "  --json   one JSON object per command (stable fields, full precision; docs/USING-NEUROMZ.md section 8)\n"
           "  --echo   a piped shell prints each line it reads (\"> ...\"; by default it prints only the results)\n"
           "  --marker TEXT  a piped shell prints TEXT on its own line after each command (a program driving it\n"
           "           knows where a command's output ends, e.g. a streamed generate)\n"
           "  --keep-alive DURATION  remote: the server keeps its GPU loaded this long after each request (30s, 10m, 2h)\n"
           "  --device auto|cpu|cuda  where networks compute (auto: the GPU when this build has CUDA and one\n"
           "           is usable, else the CPU; `show device` says which and why)\n"
           "  --cpu-kernels fast|reference  the CPU code (fast by default; trace/step/gradcheck: reference)\n"
           "  --gpu-driver native|cudnn  the GPU code: native (default) or cuDNN for the convolutions, where it\n"
           "           is installed (cudnn_path in client.conf or NMZ_CUDNN_PATH); remotely sent with each request\n"
           "  --no-compress  remote: send dataset files as they are (by default zstd, when the server takes it;\n"
           "           compress = no and compress_level = 1..19 in client.conf)\n"
           "  --profile NAME  use a profile of client.conf (a neuromz-server, or mode = local)\n"
           "  --host HOST[:PORT] --token TOKEN   a neuromz-server without a profile\n"
           "  --user NAME  a password login (the password: password_command or password_env of the profile,\n"
           "           $NEUROMZ_PASSWORD, or asked; never in client.conf)   --project NAME  the project to act in\n"
           "  Remote mode: new, load FILE (upload), save FILE (download), train, test, predict, generate,\n"
           "  trace and show run against the server; local data files are uploaded when needed.\n"
           "  The server's own commands:\n"
           "    show server | show progress-status        jobs list|show|wait|output|cancel|retry|delete (help jobs)\n"
           "    batch create|list|show|cancel|delete (help batch)    models list|delete   datasets list|upload|delete\n"
           "    project create|list|show|delete|use       grant USER ROLE | revoke USER    (roles reader trainer owner)\n"
           "    user create|list|show|delete|passwd       token create|list|delete\n"
           "    quota show|set   retention show|set   settings show|set   (--user U | --project P | --system)\n"
           "    release (admin: give the server's GPU memory back now)\n"
           "  Every command names the server, the user and the project it acted on.\n"
           "Without a command, neuromz starts an interactive shell. `help COMMAND` for details.\n");
}

static int cmd_help(cli_state *st, int argc, char **argv) {
    (void)st;
    if (argc > 2) return fail("usage: help [COMMAND]%s", NULL);
    cli_print_help(argc == 2 ? argv[1] : NULL);
    return 0;
}

/* commands that compute select the device first (new and train do it
 * themselves, after their own --device; show for the views that compute) */
static int computes(const char *name) {
    static const char *const k[] = {"test", "predict", "trace", "step", "gradcheck", "generate", "compare"};
    size_t i;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strcmp(k[i], name)) return 1;
    return 0;
}

static int run_command(cli_state *st, int argc, char **argv);

/* --json: the command's output captured, then one JSON object (json.c) */
int cli_run(cli_state *st, int argc, char **argv) {
    static int depth;
    char *out = NULL, *err = NULL;
    int rc;
    if (argc < 1) return 0;
    if (!cli_json_enabled() || depth > 0) return run_command(st, argc, argv);
    depth++;
    cli_json_reset();
    if (cli_capture_begin() != 0) {
        depth--;
        return run_command(st, argc, argv);
    }
    rc = run_command(st, argc, argv);
    cli_capture_end(&out, &err);
    cli_json_emit(argv[0], rc, out, err);
    free(out);
    free(err);
    depth--;
    return rc;
}

static int run_command(cli_state *st, int argc, char **argv) {
    size_t i;
    if (argc < 1) return 0;
    if (st->remote.active) { /* the same commands on the server (remote.c) */
        int handled = 0, r = cli_remote_run(st, argc, argv, &handled);
        if (handled) return r;
    } else { /* the server's own commands (users, projects, jobs, ...) need a server */
        int handled = 0, r = cmd_server_local(st, argc, argv, &handled), k;
        if (handled) return r;
        for (k = 1; k < argc; k++) /* the job options (C20): a local command runs to its end here */
            if (!strcmp(argv[k], "--detach") || !strncmp(argv[k], "--queue-batch", 13))
                return fail("%s is for jobs on a neuromz-server; in local mode a command runs here, to its end (use "
                            "--profile NAME with a host, or --host HOST)", argv[k]);
    }
    /* the generation session's cache is the net's state: any other command may use the net or change it (C37) */
    if (strcmp(argv[0], "generate")) cli_gen_session_drop(st);
    for (i = 0; i < sizeof k_cmds / sizeof k_cmds[0]; i++)
        if (!strcmp(k_cmds[i].name, argv[0])) {
            int rc, ref = !strcmp(argv[0], "trace") || !strcmp(argv[0], "step") || !strcmp(argv[0], "gradcheck") ||
                          !strcmp(argv[0], "compare");
            if (!st->remote.active && computes(argv[0]) && cli_device_apply(st)) return 1;
            /* the teaching views compute with the reference loops, whatever --cpu-kernels says (C30) */
            if (ref) nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE);
            rc = k_cmds[i].fn(st, argc, argv);
            if (ref) nmz_cpu_kernels_set_thread(-1);
            return rc;
        }
    fprintf(stderr, "error: unknown command '%s' (type `help`)\n", argv[0]);
    return 1;
}
