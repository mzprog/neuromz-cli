/* cmd_train.c — `train` and `test`, and their progress lines. */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

/* ----------------------------------------------------------------- train */

void cli_print_acc(double acc) {
    if (isnan(acc))
        printf("accuracy n/a");
    else
        printf("accuracy %5.1f%%", 100.0 * acc);
}
#define print_acc cli_print_acc

/* one epoch line (--verbose: local training, and remote training from the server's events) */
void cli_print_epoch(const nmz_epoch_info *info, int ce, int has_val, double t0) {
    printf("  epoch %6d   loss %-10.5g", info->epoch, info->loss);
    if (ce) printf(" (ppl %6.2f)", exp(info->loss));
    if (has_val) {
        printf("  val %-9.5g", info->val_loss);
        if (ce) printf(" (ppl %6.2f)", exp(info->val_loss));
        printf(info->improved ? " *" : "  ");
    }
    printf("  %s ", has_val ? "val" : "train");
    if (!isnan(info->psnr)) printf("PSNR %5.2f dB", has_val ? info->val_psnr : info->psnr); /* an image output's */
    else cli_print_acc(has_val ? info->val_accuracy : info->accuracy);
    if (info->clipped_batches) printf("  clipped %d", info->clipped_batches);
    printf("   lr %-8.3g %8s\n", (double)info->learning_rate, CLI_DUR(cli_now() - t0));
    fflush(stdout);
}

/* ------------------------------------------------- the progress line
 *
 * On a terminal: one line updated in place (epoch, loss, val, time; within
 * an epoch how far it is), erased at the end for the summary. Without a
 * terminal: nothing until the summary. --verbose: a line per epoch as well
 * (every --every epochs; every epoch with validation). The line is written
 * with \r and spaces only, never wider than the terminal: the same on a
 * Windows console as on a POSIX terminal. */

void cli_prog_init(cli_prog *p, int max_epochs, int every, int has_val, int ce, int quiet) {
    memset(p, 0, sizeof *p);
    p->max_epochs = max_epochs;
    p->every = every > 0 ? every : 1;
    p->has_val = has_val;
    p->ce = ce;
    p->quiet = quiet;
    p->tty = cli_stdout_is_tty() && !cli_json_enabled();
    p->width = p->tty ? cli_term_width() : 80;
    p->t0 = cli_now();
    p->loss = p->val = NAN;
    p->after = -1;
}

static void prog_clear(cli_prog *p) {
    if (p->tty && p->drawn > 0) {
        printf("\r%*s\r", p->drawn, "");
        fflush(stdout); /* before a warning on stderr */
    }
    p->drawn = 0;
}

/* the line in place of the one drawn, cut to the terminal's width */
static void prog_put(cli_prog *p, char *line) {
    int n = (int)strlen(line);
    if (n > p->width - 1) n = p->width - 1; /* ASCII only, so bytes = columns */
    line[n] = '\0';
    printf("\r%s", line);
    if (p->drawn > n) printf("%*s\r%s", p->drawn - n, "", line); /* a shorter line: blank the old tail */
    p->drawn = n;
    fflush(stdout);
}

/* the time left at the pace so far: once a little of the run is done (none before: a guess) */
double cli_prog_left(const cli_prog *p) {
    double el = cli_now() - p->t0;
    return p->frac >= 0.02 && p->frac < 1 && el >= 0.5 ? el * (1 - p->frac) / p->frac : -1;
}

/* the line: how much of the run is done (it never goes back), the epoch, what it is at (its phase, with its own
 * percentage), the losses, the time and the time left; at most 10 a second, but every change of phase at once */
static void prog_draw(cli_prog *p, int now_) {
    char line[320];
    int n = 0;
    double now = cli_now(), left = cli_prog_left(p);
    if (p->quiet || !p->tty) return;
    if (!now_ && now - p->last_draw < 0.1) return;
    p->last_draw = now;
    n += snprintf(line + n, sizeof line - (size_t)n, "  %s", p->lead);
    if (p->max_epochs > 0) n += snprintf(line + n, sizeof line - (size_t)n, "%d%%  epoch %ld/%d", (int)(100 * p->frac),
                                         p->epoch, p->max_epochs);
    else n += snprintf(line + n, sizeof line - (size_t)n, "epoch %ld", p->epoch);
    if (p->phase[0]) n += snprintf(line + n, sizeof line - (size_t)n, "  %s", p->phase);
    if (p->lead[0] && left >= 0) { /* a plan's stage: its time left, then the plan's (before the losses, which its
                                    * stage's own line gives too, so a narrow terminal cuts those) */
        n += snprintf(line + n, sizeof line - (size_t)n, "  %s left", CLI_DUR(left));
        if (p->after >= 0) n += snprintf(line + n, sizeof line - (size_t)n, ", plan %s", CLI_DUR(left + p->after));
    }
    if (!isnan(p->loss) && n < (int)sizeof line) n += snprintf(line + n, sizeof line - (size_t)n, "  loss %.5g", p->loss);
    if (!isnan(p->val) && n < (int)sizeof line) n += snprintf(line + n, sizeof line - (size_t)n, "  val %.5g", p->val);
    if (!p->lead[0] && n < (int)sizeof line) { /* the run's time so far and left */
        n += snprintf(line + n, sizeof line - (size_t)n, "  %s", CLI_DUR(now - p->t0));
        if (left >= 0 && n < (int)sizeof line) snprintf(line + n, sizeof line - (size_t)n, ", %s left", CLI_DUR(left));
    }
    prog_put(p, line);
}

void cli_prog_text(cli_prog *p, const char *text, int timed) {
    char line[320];
    if (p->quiet || !p->tty) return;
    if (timed) snprintf(line, sizeof line, "  %s%s  %s", p->lead, text, CLI_DUR(cli_now() - p->t0));
    else snprintf(line, sizeof line, "  %s%s", p->lead, text);
    prog_put(p, line);
}

/* where the run is: EPOCH (the one running, 1-based) and the part F of it done; neither goes back (a status or an
 * event late, or a replayed one, never moves the line backwards) */
static void prog_at(cli_prog *p, long epoch, double f) {
    double frac;
    if (p->max_epochs > 0 && epoch > p->max_epochs) epoch = p->max_epochs;
    if (epoch > p->epoch) p->epoch = epoch;
    if (p->max_epochs > 0) {
        frac = ((double)(epoch - 1) + (f < 0 ? 0 : f > 1 ? 1 : f)) / p->max_epochs;
        if (frac > p->frac) p->frac = frac;
    }
}

void cli_prog_batch(cli_prog *p, long epoch, long batch, long n_batches) {
    if (epoch < p->epoch) return; /* (an epoch done already) */
    prog_at(p, epoch, n_batches > 0 ? (double)batch / (double)n_batches : 0);
    if (n_batches > 0) snprintf(p->phase, sizeof p->phase, "training %d%%", (int)(100 * batch / n_batches));
    else snprintf(p->phase, sizeof p->phase, "training");
    prog_draw(p, 0);
}

void cli_prog_phase(cli_prog *p, long epoch, const char *what, long long done, long long total) {
    char was[sizeof p->phase];
    if (epoch < p->epoch) return;
    snprintf(was, sizeof was, "%s", p->phase);
    prog_at(p, epoch, 1); /* the epoch's mini-batches are done */
    if (total > 0) snprintf(p->phase, sizeof p->phase, "%s %d%%", what, (int)(100 * done / total));
    else snprintf(p->phase, sizeof p->phase, "%s", what);
    prog_draw(p, strncmp(was, p->phase, strlen(what)) != 0); /* a new phase: drawn at once */
}

void cli_prog_epoch(cli_prog *p, const nmz_epoch_info *info) {
    if (info->epoch < p->epoch) return; /* (replayed) */
    prog_at(p, info->epoch, 1);
    p->loss = info->loss;
    p->val = p->has_val ? info->val_loss : NAN;
    if (p->quiet) return;
    if (cli_verbose() && (info->epoch == 1 || info->epoch % (p->every > 0 ? p->every : 1) == 0 ||
                          info->epoch == p->max_epochs || p->has_val)) {
        prog_clear(p);
        cli_print_epoch(info, p->ce, p->has_val, p->t0);
    }
    p->phase[0] = '\0';
    prog_draw(p, 1);
}

void cli_prog_end(cli_prog *p) { prog_clear(p); }

/* the summary in one line: how it ended, the losses, the accuracy, the time; --verbose: today's lines */
/* --accumulate: the samples of an update, the batch it acts as */
static void print_update(const cli_train_end *e) {
    if (e->accumulate > 1 && e->batch > 0)
        printf(", batch %d x %d = %ld an update", e->batch, e->accumulate, (long)e->batch * e->accumulate);
}

void cli_print_train_summary(const cli_train_end *e) {
    if (e->accumulate > 1 && e->batch > 0) { /* --json: the effective batch */
        cli_json_int("batch", e->batch);
        cli_json_int("accumulate", e->accumulate);
    }
    if (cli_verbose()) {
        cli_print_train_head(e->cancelled, e->converged, e->early, e->epochs, e->best, e->loss, e->target);
        if (!isnan(e->psnr)) printf("PSNR %.2f dB", e->psnr);
        else print_acc(e->acc);
        printf(" on the training set%s", e->in_training                        ? ", measured as it trained"
                                         : e->best > 0 && e->best < e->epochs ? " (as at that epoch)"
                                                                              : "");
        print_update(e);
        printf(", %s%s\n", CLI_DUR(e->secs), e->where);
        if (!isnan(e->vloss)) {
            printf("  validation%s: loss %.6g", e->val_what, e->vloss);
            if (e->ce) printf(", perplexity %.3f", exp(e->vloss));
            if (!isnan(e->vacc)) printf(", accuracy %.1f%%", 100.0 * e->vacc);
            if (!isnan(e->vpsnr)) printf(", PSNR %.2f dB", e->vpsnr);
            printf("\n");
        }
    } else {
        char kept[48] = ""; /* a validation set: the epoch whose weights the model has (the best validation loss's) */
        if (e->best > 0) snprintf(kept, sizeof kept, " (kept epoch %ld)", e->best);
        if (e->cancelled) printf("Cancelled after %ld epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        else if (e->converged) printf("Converged after %ld epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        else if (e->early) printf("Early stop after %ld epochs%s: ", e->epochs, kept);
        else printf("Trained %ld epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        printf("loss %.6g", e->loss);
        if (e->in_training) printf(" (during training)"); /* (2.3.0) a run of one epoch: no pass after it */
        if (e->converged && e->target > 0) printf(" <= %g", e->target);
        else if (!e->cancelled && !e->early && e->target > 0 && !kept[0]) printf(" (target %g not reached)", e->target);
        if (!isnan(e->vloss)) printf(", val %.6g", e->vloss);
        if (!isnan(e->psnr)) printf(", PSNR %.2f dB", e->psnr);
        if (!isnan(e->vloss) && !isnan(e->vpsnr)) printf(", val PSNR %.2f dB", e->vpsnr);
        if (!isnan(e->vloss) && !isnan(e->vacc)) printf(", val accuracy %.1f%%", 100.0 * e->vacc);
        else if (!isnan(e->acc)) printf(", accuracy %.1f%%", 100.0 * e->acc);
        print_update(e);
        printf(", %s\n", CLI_DUR(e->secs));
    }
    if (cli_explain() && !e->converged && !e->cancelled && e->target > 0)
        printf("  Not at the target loss: more epochs (--epochs), another learning rate (--lr), more hidden units, or "
               "a looser --target-loss.\n");
}

typedef struct progress {
    cli_prog line;
    cli_state *st;          /* the checkpoints: the session's net */
    char ckpt[1100];        /* their file ("" = none) */
    long ckpt_epochs;       /* every N epochs (0 = none) */
    double ckpt_minutes;    /* and every N minutes, within an epoch too (0 = none) */
    double ckpt_t;          /* the last one (or the start) */
    int ckpt_said;          /* the first one was said */
    double auc[64], acc[64]; /* the kept epoch's AUC and accuracy per output (validation) */
    int n_auc;
    int n_batches;  /* an epoch's (the batch callback's) */
    nmz_net *net;          /* the health checks (NULL: none) */
    const nmz_dataset *ds; /* their rows: the first ones of the training data */
    int rows, every, warned;
    const char *sample; /* --sample TEXT: its continuation after each epoch (NULL: none) */
    long sample_length;
} progress;

/* --sample: the model's continuation of the text now, after an epoch (the same draw each time: seed 1) */
static void print_sample(progress *p, int epoch) {
    nmz_gen_opts g = nmz_net_gen_opts(p->st->net);
    char *text = NULL;
    g.prime = p->sample;
    g.length = (int)p->sample_length;
    g.seed = 1;
    if (nmz_net_generate(p->st->net, &g, &text, NULL) != NMZ_OK) {
        fprintf(stderr, "warning: --sample after epoch %d: %s\n", epoch, nmz_last_error());
        return;
    }
    if (!cli_json_enabled()) printf("  sample after epoch %d: %s%s\n", epoch, p->sample, text);
    free(text);
    fflush(stdout);
}

/* one collapse warning on stderr (local training, and a server job's): bit 1 dead units (a of b, from
 * layer), 2 a constant output, 4 a pre-activation of v (layer); layer is 1-based */
void cli_warn_collapse(int bit, int a, int b, int layer, double v, int epoch) {
    if (bit == 1)
        fprintf(stderr, "warning: %d of %d relu units output 0 for every sample (dead; from layer %d, epoch %d): a lower "
                        "--lr, or leaky_relu, keeps them alive\n",
                a, b, layer, epoch);
    else if (bit == 2)
        fprintf(stderr, "warning: the output is the same for every sample (epoch %d): the net has collapsed to a "
                        "constant; a lower --lr helps, or inputs on a smaller scale\n",
                epoch);
    else if (bit == 4)
        fprintf(stderr, "warning: a pre-activation reaches %.3g (layer %d, epoch %d): the inputs or the weights are very "
                        "large; normalize the inputs or lower --lr\n",
                v, layer, epoch);
}

/* dead units, a constant output, huge pre-activations: one line each, once per run */
static void health_check(progress *p, int epoch) {
    nmz_health h;
    if (!p->net || !p->ds || p->warned == 7 || (epoch != 1 && epoch % p->every)) return;
    if (nmz_net_health(p->net, p->ds, p->rows, &h) != NMZ_OK) return;
    if (!(p->warned & 1) && h.dead_units >= 2 && h.dead_units * 2 >= h.relu_units) {
        cli_prog_end(&p->line);
        cli_warn_collapse(1, h.dead_units, h.relu_units, h.dead_layer + 1, 0, epoch);
        p->warned |= 1;
    }
    if (!(p->warned & 2) && epoch >= 2 && h.outputs > 0 && h.const_outputs == h.outputs) {
        cli_prog_end(&p->line);
        cli_warn_collapse(2, 0, 0, 0, 0, epoch);
        p->warned |= 2;
    }
    if (!(p->warned & 4) && h.max_preact > 1e3) {
        cli_prog_end(&p->line);
        cli_warn_collapse(4, 0, 0, h.preact_layer + 1, h.max_preact, epoch);
        p->warned |= 4;
    }
}

/* Ctrl-C while the model trains here: the first stops the run after the batch running (the callbacks ask the
 * library to stop) with the model as it is: saved to -o FILE (one command) or kept in the shell's session; the
 * handler puts the default back, so a second Ctrl-C ends the program at once (Windows puts it back itself) */
static volatile sig_atomic_t g_train_stop;

static void train_on_int(int sig) {
    g_train_stop = 1;
    signal(sig, SIG_DFL);
}

/* the net as it is now to the checkpoint file (written beside it, then put in its place: a crash while it is written
 * leaves the one before); said once */
static void checkpoint(progress *p, int epoch, int batch, int n_batches) {
    char tmp[1200];
    p->ckpt_t = cli_now();
    snprintf(tmp, sizeof tmp, "%s.tmp", p->ckpt);
    if (nmz_net_save(p->st->net, tmp) != NMZ_OK || cli_replace_file(tmp, p->ckpt)) {
        cli_prog_end(&p->line);
        fprintf(stderr, "warning: the checkpoint %s was not written: %s (training goes on)\n", p->ckpt, nmz_last_error());
        remove(tmp);
        return;
    }
    if (!p->ckpt_said) {
        char every[64] = "";
        cli_prog_end(&p->line);
        if (p->ckpt_epochs > 0) snprintf(every, sizeof every, "%ld epoch%s", p->ckpt_epochs, p->ckpt_epochs == 1 ? "" : "s");
        if (p->ckpt_minutes > 0)
            snprintf(every + strlen(every), sizeof every - strlen(every), "%s%g minute%s", every[0] ? " and " : "",
                     p->ckpt_minutes, p->ckpt_minutes == 1 ? "" : "s");
        printf("  checkpoint: %s, the model at batch %d of %d in epoch %d (written again every %s; --checkpoint-every)\n",
               p->ckpt, batch, n_batches, epoch, every);
        p->ckpt_said = 1;
    }
}

static int checkpoint_due(const progress *p) {
    return p->ckpt[0] && p->ckpt_minutes > 0 && cli_now() - p->ckpt_t >= p->ckpt_minutes * 60.0;
}

static int on_batch(const nmz_batch_info *b, void *user) {
    progress *p = user;
    p->n_batches = b->n_batches;
    cli_prog_batch(&p->line, b->epoch, b->batch, b->n_batches);
    if (!g_train_stop && checkpoint_due(p) && b->batch < b->n_batches) /* (an epoch's last: at its end) */
        checkpoint(p, b->epoch, b->batch, b->n_batches);
    return g_train_stop != 0;
}

/* the passes that measure an epoch, on the progress line */
static int on_phase(const nmz_phase_info *ph, void *user) {
    progress *p = user;
    cli_prog_phase(&p->line, ph->epoch, ph->phase == NMZ_PHASE_VALIDATING ? "validating" : "evaluating", ph->done,
                   ph->total);
    return g_train_stop != 0;
}

static int on_epoch(const nmz_epoch_info *info, void *user) {
    progress *p = user;
    cli_json_epoch(info);
    cli_prog_epoch(&p->line, info);
    health_check(p, info->epoch); /* the collapse warnings */
    cli_keep_output_metrics(info, p->auc, p->acc, &p->n_auc);
    if (!g_train_stop && p->ckpt[0] && ((p->ckpt_epochs > 0 && info->epoch % p->ckpt_epochs == 0) || checkpoint_due(p)))
        checkpoint(p, info->epoch, p->n_batches, p->n_batches);
    if (!g_train_stop && p->sample) print_sample(p, info->epoch);
    return g_train_stop != 0;
}

/* a run stopped by Ctrl-C after `steps` batches: where, and the model as it is: saved to -o FILE (one command), or
 * kept in the shell's session; one line. 0, or 1 when the save failed */
static int stopped_by_ctrl_c(cli_state *st, long steps, int n_batches, int best) {
    char where[160];
    if (n_batches > 0 && steps > 0)
        snprintf(where, sizeof where, "after batch %ld of %d in epoch %ld", (steps - 1) % n_batches + 1, n_batches,
                 (steps - 1) / n_batches + 1);
    else
        snprintf(where, sizeof where, "after %ld batch%s", steps, steps == 1 ? "" : "es");
    if (best > 0) /* a validation set: the weights of its best epoch, not the stopped batch's */
        snprintf(where + strlen(where), sizeof where - strlen(where), " (kept epoch %d, the best validation loss)", best);
    cli_json_bool("interrupted", 1);
    if (st->oneshot && st->output) { /* saved here, so that one line says so */
        if (nmz_net_save(st->net, st->output) != NMZ_OK) return lib_fail("save");
        cli_set_path(st, st->output);
        st->dirty = 0;
        st->output = NULL; /* (saved) */
        printf("Stopped (Ctrl-C) %s: the model as it is saved to %s\n", where, st->path);
        cli_json_file(st->path);
    } else if (st->oneshot) {
        printf("Stopped (Ctrl-C) %s: the model as it is, not saved (no -o FILE)\n", where);
    } else {
        printf("Stopped (Ctrl-C) %s: the model as it is, in this session (`save FILE` keeps it)\n", where);
    }
    return 0;
}

/* the bce outputs' validation AUC and accuracy of the epoch whose weights are kept (the best validation loss: the
 * last epoch that improved), as the history has them */
void cli_keep_output_metrics(const nmz_epoch_info *info, double *auc, double *acc, int *n) {
    int k;
    if (!info->val_auc || info->n_val_auc < 1 || !info->improved) return;
    *n = info->n_val_auc < 64 ? info->n_val_auc : 64;
    for (k = 0; k < *n; k++) {
        auc[k] = info->val_auc[k];
        acc[k] = info->val_output_accuracy ? info->val_output_accuracy[k] : NAN;
    }
}

/* several bce outputs each decide: their accuracy one by one (`what`: the data), the accuracy shown is their mean */
void cli_print_output_accuracy(const char *what, const char *key, const double *acc, int n) {
    int q, shown = 0;
    for (q = 0; q < n; q++) shown += !isnan(acc[q]);
    if (shown < 2) return;
    printf("  accuracy per output (p >= 0.5, %s):", what);
    for (q = 0; q < n; q++)
        if (!isnan(acc[q])) printf(" %d %.1f%%", q + 1, 100.0 * acc[q]);
    printf("; their mean is the accuracy\n");
    cli_json_begin_arr(key);
    for (q = 0; q < n; q++) cli_json_num(NULL, acc[q]);
    cli_json_end_arr();
}

void cli_print_output_metrics(const double *auc, const double *acc, int n) {
    int q, shown = 0;
    cli_print_output_accuracy("validation", "val_output_accuracy", acc, n);
    for (q = 0; q < n; q++) shown += !isnan(auc[q]);
    if (!shown) return;
    printf("  AUC per output (validation):");
    for (q = 0; q < n; q++)
        if (!isnan(auc[q])) printf(" %d %.3f", q + 1, auc[q]);
    printf("\n");
    cli_json_begin_arr("output_auc");
    for (q = 0; q < n; q++) cli_json_num(NULL, auc[q]);
    cli_json_end_arr();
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
        if (i && (!strcmp(argv[i], "--as") || !strcmp(argv[i], "--label"))) { /* server options */
            free(av);
            return fail(!strcmp(argv[i], "--as") ? "--as NAME trains a copy of a server's model, named NAME; here, -o "
                                                   "FILE (or `save FILE` after) writes the trained model to FILE%s"
                                                 : "--label saves a read-only version on a server, MODEL@LABEL; here, "
                                                   "`save FILE` keeps the model%s",
                        "");
        }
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
    const char *val_files[16]; /* --val-file, repeated */
    int n_val_files = 0;
    char val_names[400] = "";
    char **specs = NULL, **files = NULL;
    cli_data_opts d;
    nmz_parts_opts po;
    unsigned mask = 0;
    int i, k, n_specs = 0, n_files = 0, fitted_before = 0, fitted_after = 0, rc = 1, total = 0, quiet = 0, verbose;
    int interrupted = 0;
    long every = 0, step0 = 0, ckpt_minutes = CLI_CHECKPOINT_MINUTES;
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
                quiet = 1;
            } else if (!strcmp(argv[i], "--limit")) {
                if (!parse_limit(argc, argv, &i, &d.limit)) goto out;
            } else if (!strcmp(argv[i], "--val-file")) {
                if (n_val_files == 16) {
                    fail("at most 16 --val-file%s", "");
                    goto out;
                }
                if (!(val_files[n_val_files] = cli_opt_value(argc, argv, &i))) goto out;
                val_file = val_files[0];
                snprintf(val_names + strlen(val_names), sizeof val_names - strlen(val_names), "%s%s", n_val_files ? ", " : "",
                         val_files[n_val_files]);
                n_val_files++;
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
            } else if (!strcmp(argv[i], "--shuffle-files-from")) { /* a curriculum, then shuffled epochs */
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
            } else if (!strcmp(argv[i], "--checkpoint-every")) {
                const char *v = cli_opt_value(argc, argv, &i);
                long ep, mins;
                if (!v || cli_checkpoint_arg(v, &ep, &mins)) goto out;
                if (ep >= 0) pr.ckpt_epochs = ep;
                if (mins >= 0) ckpt_minutes = mins;
            } else if (!strcmp(argv[i], "--every")) {
                const char *v = cli_opt_value(argc, argv, &i);
                if (!v || !cli_parse_int(v, 1, 1000000000L, &every)) {
                    if (v) fail("--every needs a positive integer, got '%s'", v);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--sample")) {
                if (!(pr.sample = cli_opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(argv[i], "--sample-length")) {
                const char *v = cli_opt_value(argc, argv, &i);
                if (!v || !cli_parse_int(v, 1, CLI_SAMPLE_MAX, &pr.sample_length)) {
                    if (v) fail("--sample-length needs 1 to 4000 characters, got '%s'", v);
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
    if (pr.sample_length && !pr.sample) {
        fail("--sample-length goes with --sample TEXT (the text it continues)%s", NULL);
        goto out;
    }
    if (!pr.sample_length) pr.sample_length = CLI_SAMPLE_LENGTH;
    if (pr.sample && (!nmz_net_is_sequence(st->net) || (!nmz_net_vocab(st->net) && !nmz_net_tokenizer(st->net)))) {
        fail("--sample: this is not a text model (it has no vocabulary to write with)%s", NULL);
        goto out;
    }
    if (pr.sample && nmz_net_generate_check(st->net) != NMZ_OK) {
        fail("--sample: %s", nmz_last_error());
        goto out;
    }
    if (groups && nmz_net_set_normalization_groups(st->net, !strcmp(groups, "feature") ? NMZ_NORM_GROUPS_FEATURE
                                                                                       : NMZ_NORM_GROUPS_CHANNEL) != NMZ_OK) {
        lib_fail("--normalize-groups");
        goto out;
    }
    if (!(parts = calloc((size_t)n_files, sizeof *parts))) {
        fail("out of memory%s", NULL);
        goto out;
    }
    if (nmz_net_image_output(st->net, NULL, NULL, NULL) && !nmz_net_diffusion(st->net, NULL) && !(d.noise > 0)) {
        fail("an image-output model trains on noisy copies of its images: give --noise N (sigma on 0..255, e.g. 25)%s",
             "");
        goto out;
    }
    d.noise_seed = seed;
    d.seq_len = o.seq_len;
    d.learn_classes = 1; /* the training files: a new model takes their labels as its classes, in the files' order */
    for (k = 0; k < n_files; k++) {
        if (cli_load_data_ex(st, files[k], 0, &d, &parts[k])) goto out;
        cli_timing("%s: read and parsed (%d sample%s)", files[k], parts[k]->n_samples, CLI_S(parts[k]->n_samples));
        total += parts[k]->n_samples;
    }
    if (d.val_rows && !val_file) {
        fail("--val-window-rows is for the validation file: give it with --val-file FILE (it may be the same file)%s", NULL);
        goto out;
    }
    if (val_file) {
        cli_data_opts dv = d;
        dv.limit = 0;
        dv.noise_seed = seed ^ 0x76616cULL; /* ("val") its own noise */
        dv.learn_classes = 0; /* a label the training files did not have: an error */
        if (d.val_rows) dv.win.rows = d.val_rows; /* the validation file's own window ends */
        if (n_val_files == 1) {
            if (cli_load_data_ex(st, val_file, 1, &dv, &vds)) goto out;
        } else { /* several files validate as one */
            nmz_dataset *vs[16];
            int q, bad = 0;
            memset(vs, 0, sizeof vs);
            for (q = 0; q < n_val_files && !bad; q++) bad = cli_load_data_ex(st, val_files[q], 1, &dv, &vs[q]) != 0;
            if (!bad && (s = nmz_dataset_concat(&vds, (const nmz_dataset *const *)vs, n_val_files)) != NMZ_OK) {
                lib_fail("--val-file");
                bad = 1;
            }
            for (q = 0; q < n_val_files; q++) nmz_dataset_free(vs[q]);
            if (bad) goto out;
            val_file = val_names;
        }
    }
    if (norm_from) { /* fitted on a file you choose, before the run */
        nmz_dataset *nd = NULL;
        cli_data_opts dn = d;
        dn.limit = 0;
        dn.learn_classes = 0; /* its inputs fit the normalization: not training data */
        if (nmz_net_normalization(st->net, NULL, NULL, NULL, NULL) == NMZ_NORM_NONE) {
            fail("--normalize-from: this model has no input normalization (set normalize zscore or minmax)%s", NULL);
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
    cli_prog_init(&pr.line, o.max_epochs, every ? (int)every : (o.max_epochs >= 20 ? o.max_epochs / 20 : 1),
                  o.val_fraction > 0 || vds, nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY, quiet);
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.on_phase = on_phase;
    o.user = &pr;
    pr.st = st;
    pr.ckpt_minutes = (double)ckpt_minutes;
    if (pr.ckpt_epochs > 0 || ckpt_minutes > 0) /* beside the file the model goes to (-o, else its own), else here */
        cli_checkpoint_path(st->oneshot && st->output ? st->output : st->path, pr.ckpt, sizeof pr.ckpt);
    o.output_metrics = 1; /* the bce outputs' AUC on the validation split (nothing for other losses) */
    if (n_files == 1 && parts[0]->time_steps == 0 && !nmz_net_is_sequence(st->net)) { /* the collapse checks */
        pr.net = st->net;
        pr.ds = parts[0];
        pr.rows = o.batch_size > 0 && o.batch_size < 256 ? o.batch_size : 256; /* the training batch's buffers serve */
        pr.every = o.max_epochs >= 10 ? o.max_epochs / 10 : 1;
    }
    nmz_net_normalization(st->net, &fitted_before, NULL, NULL, NULL);
    verbose = cli_verbose(); /* what goes in, the device and the settings: --verbose */
    if (verbose && n_files == 1) {
        printf("Training on %s: %d samples%s, %d input(s), %d output(s)", spec, parts[0]->n_samples,
               d.limit ? " (--limit)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    } else if (verbose) {
        printf("Training on %d files: %d samples%s, %d input(s), %d output(s)", n_files, total,
               d.limit ? " (--limit per file)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    }
    if (verbose && d.windowed)
        printf(" (windows of %d rows x %d features, stride %d)", d.win.window, parts[0]->sample_shape[1], d.win.stride);
    if (verbose) printf("\n");
    if (verbose && n_files > 1) {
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
    } else if (po.shuffle_parts && n_files == 1) {
        printf("note: --shuffle-files with one file: nothing to shuffle\n");
    }
    if (verbose && vds)
        printf("Validating on %s: %d sample%s (all of %s is used for training)\n", val_file, vds->n_samples, CLI_S(vds->n_samples),
               n_files == 1 ? spec : "the files");
    if (verbose || cli_explain()) { /* --explain: what the run will do (the device, the schedule it follows) */
        char value[16], why[320];
        const char *tag;
        cli_device_describe(st, value, sizeof value, &tag, why, sizeof why);
        printf("  device: %s %s %s\n", value, tag, why);
        if (strcmp(value, "cpu") && nmz_net_param_count(st->net) < 5000)
            printf("  (a network this small usually trains faster on the CPU: every GPU operation costs a launch "
                   "that its arithmetic does not repay; --device cpu)\n");
        printf("  ");
        cli_print_train_config(&o, nmz_train_batches(&o, (const nmz_dataset *const *)parts, n_files, vds));
        if (n_files == 1 && o.batch_size > parts[0]->n_samples)
            printf("  (batch %d > %d samples: using the full dataset as one batch)\n", o.batch_size, parts[0]->n_samples);
        if (!quiet)
            printf("  (each epoch line: the whole %s re-evaluated after the epoch's updates)\n",
                   pr.line.has_val ? "training set (loss) and validation set (val)" : "training set");
    }
    if (parts[0]->items) { /* how many rows train and validate, always said */
        int nv = 0, csv = cli_is_csv(files[0]);
        const char *what = csv ? "rows" : "lines";
        for (k = 0; !vds && o.val_fraction > 0 && k < n_files; k++) nv += (int)((double)parts[k]->n_samples * o.val_fraction);
        if (vds)
            printf("%d %s train; %d validate (%s)\n", total, what, vds->n_samples, val_file);
        else if (nv)
            printf("%d %s: %d train, %d validate (taken at random; --val 0: all of them train)\n", total, what, total - nv,
                   nv);
        else
            printf("%d %s, all of them train\n", total, what);
        if (csv && verbose)
            printf("  each row is one sequence from position 0: input + output, and only the output is counted in the "
                   "loss\n");
    }
    cli_json_begin_arr("history"); /* --json: every epoch (on_epoch) */
    step0 = nmz_net_step(st->net);
    g_train_stop = 0;
    pr.ckpt_t = cli_now(); /* the checkpoints' minutes count from here */
    cli_on_sigint(train_on_int); /* Ctrl-C: stop after the batch (a second one: the program ends) */
    cli_timing("training starts");
    if (n_files == 1 && !po.shuffle_parts)
        s = nmz_net_train_val(st->net, parts[0], vds, &o, &res);
    else
        s = nmz_net_train_parts(st->net, (const nmz_dataset *const *)parts, n_files, vds, &o, &po, &res);
    cli_on_sigint(NULL);
    interrupted = g_train_stop && res.stopped;
    cli_timing("training done (%d epoch(s))", res.epochs);
    cli_json_end_arr();
    cli_prog_end(&pr.line);
    st->dirty = 1;
    if (s == NMZ_OK) remember_data_source(st, spec);
    nmz_net_normalization(st->net, &fitted_after, NULL, NULL, NULL);
    if (!fitted_before && fitted_after && verbose) {
        if (n_files == 1)
            printf("  (input normalization was fitted on this data and is now part of the model)\n");
        else
            printf("  (input normalization was fitted on the %d training rows of all %d files and is now part of the "
                   "model)\n", res.norm_fit_rows, n_files);
    }
    if (!fitted_before && fitted_after && res.norm_fit_rows > 0 && res.norm_fit_rows < 1000)
        fprintf(stderr, "note: normalization fitted on %d rows only; --normalize-from FILE fits it on more\n",
                res.norm_fit_rows);
    if (s != NMZ_OK) {
        lib_fail("training stopped");
        goto out;
    }
    if (interrupted) {
        rc = stopped_by_ctrl_c(st, nmz_net_step(st->net) - step0, pr.n_batches, res.best_epoch);
        goto out;
    }
    {
        cli_train_end e;
        memset(&e, 0, sizeof e);
        e.converged = res.converged;
        e.early = res.early_stopped;
        e.in_training = res.measured_in_training;
        e.epochs = res.epochs;
        e.best = res.best_epoch;
        e.loss = res.loss;
        e.target = o.target_loss;
        e.acc = res.accuracy;
        e.vloss = vds || o.val_fraction > 0 ? res.val_loss : NAN;
        e.vacc = res.val_accuracy;
        e.psnr = res.psnr;
        e.vpsnr = vds || o.val_fraction > 0 ? res.val_psnr : NAN;
        e.ce = pr.line.ce;
        e.secs = cli_now() - pr.line.t0;
        e.batch = o.batch_size;
        e.accumulate = o.accumulate;
        if (vds) snprintf(e.val_what, sizeof e.val_what, " (%s)", val_file);
        else if (res.val_random) snprintf(e.val_what, sizeof e.val_what, " (%d %s taken at random)", res.n_val,
                                          cli_is_csv(files[0]) ? "rows" : "lines");
        else if (n_files > 1) snprintf(e.val_what, sizeof e.val_what, " (last %g%% of each file)", 100.0 * o.val_fraction);
        else snprintf(e.val_what, sizeof e.val_what, " (last %g%% of the data)", 100.0 * o.val_fraction);
        cli_print_train_summary(&e);
    }
    { /* a bce head's outputs each decide: their accuracy one by one (the summary's is their mean) */
        double acc[64];
        int n = n_files == 1 ? nmz_net_output_accuracy(st->net, parts[0], acc, 64) : 0;
        cli_print_output_accuracy("training set", "output_accuracy", acc, n < 64 ? n : 64);
    }
    cli_print_output_metrics(pr.auc, pr.acc, pr.n_auc);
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
 * %.9g, which a float reads back exactly. path "-" = stdout. */
int cli_write_predictions(cli_state *st, const char *path, const nmz_dataset *ds, const float *y, int header,
                          int with_targets) {
    FILE *f;
    int n_out = nmz_net_output_size(st->net), r, k, nt = with_targets ? ds->n_outputs : 0;
    char nm[96];
    size_t pl = strlen(path);
    if (pl > 5 && !strcmp(path + pl - 5, ".nmzd")) { /* binary float32, the columns named as in the CSV */
        int cols = n_out + nt;
        float *v = malloc((size_t)ds->n_samples * (size_t)cols * sizeof *v + 1);
        char **names = calloc((size_t)cols, sizeof *names);
        nmz_table *t = NULL;
        int rc = 0;
        for (k = 0; v && names && k < cols; k++) {
            if (k < n_out) output_name(st, k, nm, sizeof nm);
            else snprintf(nm, sizeof nm, "target%d", k - n_out);
            names[k] = cli_strdup(nm);
        }
        for (r = 0; v && names && r < ds->n_samples; r++) {
            for (k = 0; k < n_out; k++) v[(size_t)r * cols + k] = y[(size_t)r * n_out + k];
            for (k = 0; k < nt; k++) v[(size_t)r * cols + n_out + k] = ds->y[(size_t)r * nt + k];
        }
        if (!v || !names) rc = fail("out of memory%s", NULL);
        else if (nmz_table_create(&t, ds->n_samples, cols, v, (const char *const *)names) != NMZ_OK ||
                 nmz_table_save_nmzd(t, 1, path) != NMZ_OK)
            rc = lib_fail("writing the predictions");
        nmz_table_free(t);
        for (k = 0; names && k < cols; k++) free(names[k]);
        free(names);
        free(v);
        return rc;
    }
    f = !strcmp(path, "-") ? stdout : cli_fopen(path, "wb");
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

/* test of an image-output model: --noise's noisy images in, the clean ones the targets */
static int test_images(cli_state *st, const char *spec, cli_data_opts *d, int batch, int out_path_given) {
    nmz_dataset *ds = NULL;
    double loss, psnr, in_psnr, t0;
    if (out_path_given) return fail("--out: test of an image-output model gives its metrics; generate --image writes an image%s", "");
    if (!(d->noise > 0)) return fail("test of an image-output model needs --noise N, the noise it removes (sigma on 0..255)%s", "");
    if (cli_load_data_ex(st, spec, 1, d, &ds)) return 1;
    t0 = cli_now();
    if (nmz_net_evaluate_image(st->net, ds, batch, &loss, &psnr, &in_psnr) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    printf("Tested on %s: %d image%s, noise %g (%s)\n  L1 %.6g   PSNR %.2f dB (the noisy input: %.2f dB)\n", spec,
           ds->n_samples, CLI_S(ds->n_samples), d->noise, CLI_DUR(cli_now() - t0), loss, psnr, in_psnr);
    cli_json_int("samples", ds->n_samples);
    cli_json_num("loss", loss);
    cli_json_num("psnr", psnr);
    cli_json_num("input_psnr", in_psnr);
    nmz_dataset_free(ds);
    return 0;
}

/* test of a diffusion model: the mse of the noise it predicts, each row at its own fixed timestep and noise (--seed) */
static int test_diffusion(cli_state *st, const char *spec, cli_data_opts *d, int batch, int out_path_given) {
    nmz_dataset *ds = NULL;
    double loss, acc, t0;
    if (out_path_given) return fail("--out: test of a diffusion model gives its mse; generate \"TEXT\" --out FILE.png writes an image%s", "");
    if (cli_load_data_ex(st, spec, 1, d, &ds)) return 1;
    t0 = cli_now();
    if (nmz_net_evaluate_batch(st->net, ds, batch, &loss, &acc, NULL, NULL) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    printf("Tested on %s: %d image%s (%s)\n  mse %.6g (the predicted noise, seed %llu)\n", spec, ds->n_samples,
           CLI_S(ds->n_samples), CLI_DUR(cli_now() - t0), loss, (unsigned long long)d->noise_seed);
    cli_json_int("samples", ds->n_samples);
    cli_json_num("loss", loss);
    nmz_dataset_free(ds);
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
    long batch = 0; /* --batch N: the rows (sequences) of a pass; 0 = the library's */
    float *y = NULL;
    cli_data_opts d;
    cli_data_defaults(&d);
    if (!need_net(st)) return 1;
    for (i = 1; i < argc; i++) {
        int r;
        if (parse_header_opt(argv[i], &d.header)) continue;
        if (!strcmp(argv[i], "--batch")) {
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_int(v, 1, 1000000, &batch))
                return v ? fail("--batch needs 1 to 1000000 rows (sequences) a pass, got '%s'", v) : 1;
            continue;
        }
        if (!strcmp(argv[i], "--limit")) {
            if (!parse_limit(argc, argv, &i, &d.limit)) return 1;
            continue;
        }
        if (!strcmp(argv[i], "--out")) {
            if (!(out_path = cli_opt_value(argc, argv, &i))) return 1;
            continue;
        }
        if (!strcmp(argv[i], "--seed")) { /* --noise's */
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_u64(v, &d.noise_seed)) return v ? fail("--seed needs a whole number >= 0, got '%s'", v) : 1;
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
        return fail("usage: test DATA [--limit N] [--batch N] [--out FILE.csv]   DATA = FILE.csv, FILE.nmzd, mnist (= test "
                    "set), or an IDX file%s", NULL);
    if (nmz_net_diffusion(st->net, NULL)) return test_diffusion(st, spec, &d, (int)batch, out_path != NULL);
    if (nmz_net_image_output(st->net, NULL, NULL, NULL)) return test_images(st, spec, &d, (int)batch, out_path != NULL);
    if (cli_load_data_ex(st, spec, 1, &d, &ds)) return 1;
    t0 = cli_now();
    if (nmz_net_evaluate_batch(st->net, ds, (int)batch, &loss, &acc, NULL, NULL) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    printf("Tested on %s: %d sample%s (%s)\n  loss %.6g   ", spec, ds->n_samples, CLI_S(ds->n_samples), CLI_DUR(cli_now() - t0),
           loss);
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
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_HEADS) { /* each head on its own: accuracy and metrics per head */
        int nh = nmz_net_loss_head_count(st->net), h;
        double hl[NMZ_MAX_LOSS_HEADS], ha[NMZ_MAX_LOSS_HEADS], L, A;
        if (nmz_net_evaluate_batch(st->net, ds, (int)batch, &L, &A, hl, ha) == NMZ_OK) {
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
        {
            double oa[64];
            int no = nmz_net_output_accuracy(st->net, ds, oa, 64);
            cli_print_output_accuracy(spec, "output_accuracy", oa, no < 64 ? no : 64);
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
        if (strcmp(out_path, "-")) cli_wrote_file("test", out_path); /* the rows: one line */
    }
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* predict --data FILE [--out FILE.csv] [--limit N]: every row */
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
    if (out_path && cli_verbose()) {
        double dt = cli_now() - t0;
        printf("Predicted %d row%s of %s into %s (%s, %.0f rows/s)\n", ds->n_samples, CLI_S(ds->n_samples), data, out_path, CLI_DUR(dt),
               dt > 0 ? ds->n_samples / dt : 0.0);
        cli_json_file(out_path);
    } else if (out_path) {
        cli_wrote_file("predict", out_path); /* one line */
    }
    cli_json_int("rows", ds->n_samples);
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
