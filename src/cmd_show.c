/* cmd_show.c — `show` and `pack` (commands.c has the other commands). */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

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
    float *xrow = NULL;
    int i;
    if (cli_load_data(st, spec, 1, (int)idx, header, 0, &ds)) return 1;
    if (idx < 1 || idx > ds->n_samples) {
        fprintf(stderr, "error: sample %ld is out of range (1..%d)\n", idx, ds->n_samples);
        nmz_dataset_free(ds);
        return 1;
    }
    if (!(xrow = malloc((size_t)ds->n_inputs * sizeof *xrow + 1)) || nmz_dataset_inputs(ds, NULL, (int)(idx - 1), 1, xrow) != NMZ_OK) {
        free(xrow);
        nmz_dataset_free(ds);
        return fail("out of memory%s", NULL);
    }
    x = xrow; /* (cut now from lazy windows) */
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
        /* a server's model is its structure here (C42): the server predicts */
        int ok = y && (nmz_net_is_structure_only(st->net) && st->remote.active
                           ? remote_predict_one(st, x, ds->n_inputs, y, n) == 0
                           : nmz_net_predict(st->net, x, y) == NMZ_OK),
            classes = nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY;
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
    free(xrow);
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
int cmd_pack(cli_state *st, int argc, char **argv) {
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

int cmd_show(cli_state *st, int argc, char **argv) {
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
