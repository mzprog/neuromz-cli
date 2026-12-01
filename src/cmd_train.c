/* cmd_train.c — `train` and `test`, and their progress lines. */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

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
int device_option(int argc, char **argv, int *i, const char **out) {
    if (!strncmp(argv[*i], "--device=", 9)) {
        *out = argv[*i] + 9;
        return 1;
    }
    if (strcmp(argv[*i], "--device")) return 0;
    return (*out = cli_opt_value(argc, argv, i)) ? 1 : -1;
}

static int train_body(cli_state *st, int argc, char **argv);

/* train ... --device D: D for this run only, then the session's device again */
int cmd_train(cli_state *st, int argc, char **argv) {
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
        cli_timing("%s: read and parsed (%d sample%s)", files[k], parts[k]->n_samples, CLI_S(parts[k]->n_samples));
        total += parts[k]->n_samples;
    }
    if (d.val_rows && !val_file) {
        fail("--val-window-rows is for the validation file: give it with --val-file FILE (it may be the same file)%s", NULL);
        goto out;
    }
    if (d.val_rows && !d.windowed) {
        fail("--val-window-rows is for windows: give --window N too%s", NULL);
        goto out;
    }
    if (val_file) {
        cli_data_opts dv = d;
        dv.limit = 0;
        if (d.val_rows) dv.win.rows = d.val_rows; /* the validation file's own window ends (C43) */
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
        printf("Validating on %s: %d sample%s (all of %s is used for training)\n", val_file, vds->n_samples, CLI_S(vds->n_samples),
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

int cmd_test(cli_state *st, int argc, char **argv) {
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
    printf("Tested on %s: %d sample%s (%.1fs)\n  loss %.6g   ", spec, ds->n_samples, CLI_S(ds->n_samples), cli_now() - t0, loss);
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
        float *xr = malloc((size_t)ds->n_inputs * sizeof *xr + 1); /* a row (cut now from lazy windows) */
        if (cm && xr) {
            for (r = 0; r < ds->n_samples; r++) {
                if (nmz_dataset_inputs(ds, NULL, r, 1, xr) != NMZ_OK || nmz_net_predict(st->net, xr, y) != NMZ_OK) break;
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
            free(xr);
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
        if (!y || cli_predict_dataset(st->net, ds, y) != 0) {
            lib_fail("test --out");
            goto out;
        }
        if (cli_write_predictions(st, out_path, ds, y, 1, 1)) goto out;
        if (strcmp(out_path, "-")) printf("  per-row predictions and targets: %s (%d row%s)\n", out_path, ds->n_samples, CLI_S(ds->n_samples));
        cli_json_str("out", out_path);
    }
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* predict --data FILE [--out FILE.csv] [--limit N]: every row (DESIGN C15) */
int predict_file(cli_state *st, int argc, char **argv) {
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
    if (!y || cli_predict_dataset(st->net, ds, y) != 0) {
        lib_fail("predict");
        goto out;
    }
    if (cli_write_predictions(st, out_path ? out_path : "-", ds, y, header, 0)) goto out; /* targets: test --out */
    if (out_path) {
        double dt = cli_now() - t0;
        printf("Predicted %d row%s of %s into %s (%.2fs, %.0f rows/s)\n", ds->n_samples, CLI_S(ds->n_samples), data, out_path, dt,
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
int read_numbers(int argc, char **argv, int *i, float *out, int n, const char *what) {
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
