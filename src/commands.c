/* commands.c — the neuromz commands (except `new`, see cmd_new.c). Every
 * command validates its input and works (or fails with a message) whether
 * or not a network is loaded. */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"


void cli_state_free(cli_state *st) {
    cli_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = NULL;
    cli_set_path(st, NULL);
}

int argmax(const float *v, int n) {
    int i, b = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

int parse_header_opt(const char *a, int *header) {
    if (!strcmp(a, "--header")) *header = 1;
    else if (!strcmp(a, "--no-header")) *header = 0;
    else return 0;
    return 1;
}

/* --limit N */
int parse_limit(int argc, char **argv, int *i, int *limit) {
    long n;
    const char *v = cli_opt_value(argc, argv, i);
    if (!v) return 0;
    if (!cli_parse_int(v, 1, 1000000000L, &n)) return !fail("--limit needs a positive integer, got '%s'", v);
    *limit = (int)n;
    return 1;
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
        nmz_dataset_inputs(ds, NULL, (int)(a->sample - 1), 1, a->x); /* (cut now from lazy windows) */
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
     "  activations: linear sigmoid tanh relu leaky_relu[=ALPHA] softmax gelu gelu_tanh\n"
     "  inits: auto xavier he (orthogonal: recurrent layers)\n"
     "  More layers: pool:KxL | avgpool:K[xL] [:stride=SxT]   bn[:momentum=M][:eps=E]   'res(SPEC,...)' (y = x + f(x))\n"
     "    numeric sequences: INPUT STEPSxFEATURES (e.g. 500x4) with rnn/lstm/gru:H or proj:D [pos, block],\n"
     "    then last | tmean (one vector per sequence) before a dense head\n"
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
     "    tokens: --bpe N (a byte-level BPE of N tokens trained on --data) or --tokenizer DIR|FILE.nmz (GPT-2's)\n"
     "  Quick mode: new 2 4 1   (defaults chosen and explained).\n"
     "  Presets: mnist-cnn mnist-mlp cifar10-cnn cifar10-vgg names char-rnn names-lstm char-lstm\n"
     "           arabic-text names-gpt char-gpt arabic-gpt\n"
     "  options: --loss mse|ce|huber[:delta=D]|gauss|bce|heads (e.g. mse:0-1,bce:2) --normalize none|minmax|zscore\n"
     "           --seed N; remotely --name NAME --overwrite (the model's name on the server)\n"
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
     "  where COL is nonzero end a window] [--val-window-rows COL: those of the --val-file, which may be the same\n"
     "  file; default the --window-rows column]. Windows are cut from the series when each batch needs them:\n"
     "  memory is the series, not the windows. --shuffle-files-from N: the listed order for the epochs before N, then\n"
     "  a new order every epoch. Normalisation: --normalize-from FILE, --normalize-groups\n"
     "  feature|channel (a warning when it was fitted on few rows). Remotely: --detach (print the job and\n"
     "  return; `jobs wait ID`), --queue-batch B (the job joins batch B, `help batch`).\n"
     "  Options override the stored config for this run only (use `set` to change it):\n"
     "  --limit N (first N samples) --epochs N --batch N --lr X --optimizer sgd|adam|adamw --schedule ...\n"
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
    {"trace", cmd_trace_fwd, "trace (X1 ... Xn --target T... | --sample N [--data SPEC] | --text TEXT) [--at F,Y,X] [--unit J] [--layer N] [--head H] [--pos P] [--json FILE] [--full]",
     "Run ONE sample forward and backward and print every value with its formula; conv layers show\n"
     "  the receptive-field patch, the kernel, the products and the sum at one output position\n"
     "  (--at FILTER,ROW,COL, 1-based; default: filter 1 where it responds most), max-pool shows the window and\n"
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
    {"models", "models list | models delete NAME...",
     "The models on the server (remote mode), in the current project: `list` shows each one's version,\n"
     "  size, owner and storage (server, or client: kept until downloaded, then by retention); `delete`\n"
     "  removes them (refused while a job trains one). Use one with -m NAME or `load NAME`; `save FILE`\n"
     "  downloads it (the only command that does: `show` describes it without the weights)."},
    {"project", "project create NAME [--owner USER] | project list | project show [NAME] | project delete NAME [--force] | project use NAME|-",
     "Projects group a server's models and datasets (users mode). `create` makes one (you, or --owner USER, own\n"
     "  it); `list` and `show` give its members and their roles; `delete` removes an empty one (--force: with\n"
     "  its models and datasets). `use NAME` remembers the project for this profile (client.state), `use -`\n"
     "  goes back to the user's default; --project NAME or NEUROMZ_PROJECT picks one for a command. Members:\n"
     "  `help grant`."},
    {"grant", "grant USER reader|trainer|owner [--project P]",
     "Gives USER a role in the project (its owners or an admin): reader (looks at models, datasets and\n"
     "  jobs, predicts), trainer (also creates, uploads and trains; acts on its own jobs), owner (also\n"
     "  manages the members and every job). `revoke USER` takes the role back."},
    {"revoke", "revoke USER [--project P]",
     "Takes USER's role in the project back (its owners or an admin). The user's jobs and models stay."},
    {"user", "user create NAME [--admin] [--password-stdin | --no-password] | user list | user show [NAME] | user delete NAME | user passwd [NAME] [--password-stdin]",
     "The server's users (users mode; an admin, except `passwd` of yourself and `show` of yourself).\n"
     "  `create` asks for a password twice on a terminal (--password-stdin: one line of standard input;\n"
     "  --no-password: none yet, only API tokens); --admin makes an administrator. `passwd` changes a\n"
     "  password (yours, or NAME's as an admin). Passwords never go into client.conf: a profile names the\n"
     "  user and password_env or password_command."},
    {"token", "token create NAME [--scope read|train|admin] [--expires-hours H] [--user U] | token list [--all] | token delete NAME",
     "API tokens for scripts (users mode): `create` prints a token once (the server keeps only its hash),\n"
     "  with your rights or fewer (--scope), valid for H hours (--expires-hours) or until deleted; an admin\n"
     "  makes one for another user with --user. A profile uses it as `token =`. `list` (--all: every user's,\n"
     "  an admin) shows names, scopes and expiry, never the tokens; `delete` revokes one."},
    {"quota", "quota show | quota set MB|unlimited|inherit [--user U | --project P]",
     "The storage of models and datasets, in MiB, at a level: the system (an admin, --system), a user\n"
     "  (--user U) or a project (--project P). A lower level may only tighten the level above; inherit\n"
     "  removes its own value. `show` prints the effective values and where each comes from."},
    {"retention", "retention show | retention set datasets|models|client-models POLICY|inherit [--user U | --project P]",
     "When the server deletes data by itself. POLICY is keep, or any of these, comma-separated, each of\n"
     "  which deletes: delete_after_training (datasets), downloaded (models), ttl:HOURS (unused that long),\n"
     "  e.g. downloaded,ttl:12. A lower level keeps every condition of the level above (a ttl as short or\n"
     "  shorter): a refused setting says why. `show` gives the effective policies and their sources."},
    {"settings", "settings show [--user U | --project P | --system] | settings set KEY VALUE|inherit [--user U | --project P | --system]",
     "Every setting at a level, effective values and their sources: quota_mb, max_concurrent_jobs,\n"
     "  max_queued_jobs, max_epochs, max_upload_mb, gpu_minutes_per_day, max_keep_alive_minutes and the\n"
     "  three retentions (`help quota`, `help retention`). The system level is an admin's; a lower level\n"
     "  may only tighten the one above."},
    {"release", "release",
     "An admin's: the server gives its GPU memory back now (the cached models' device copies, then the\n"
     "  CUDA context), as it does by itself after its idle minutes; the next GPU request starts it again.\n"
     "  It prints what was freed. `show device` then says the GPU was released and why."},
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
           "  --device auto|cpu|cuda  where networks compute (auto: the GPU when the CUDA module and a GPU\n"
           "           are there, else the CPU; `show device` says which, why, and what is missing)\n"
           "  --cpu-kernels fast|reference  the CPU code (fast by default; trace/step/gradcheck/compare: reference)\n"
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
