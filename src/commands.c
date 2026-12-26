/* commands.c — the neuromz commands (except `new`, see cmd_new.c). Every
 * command validates its input and works (or fails with a message) whether
 * or not a network is loaded. */
#include "cli.h"
#include "remote.h"
#include "nmzp.h"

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
    const char *out; /* --out FILE.json: the trace as one JSON object */
    print_opts po;
    nmz_train_opts o;
    unsigned mask;
} sample_args;

static void sample_free(sample_args *a) {
    free(a->x);
    free(a->t);
    a->x = a->t = NULL;
}

/* x1 .. xn | --sample N [--data SPEC]   [--target T.. | CLASS]  [--out F] [--at F,Y,X] [train opts] (--full: global) */
static int parse_sample(cli_state *st, int argc, char **argv, sample_args *a, int allow_train_opts, int need_target) {
    /* n_out: the targets the loss reads (a gauss loss reads one per mean) */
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
        } else if (!strcmp(s, "--out")) {
            if (!(a->out = cli_opt_value(argc, argv, &i))) return 1;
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
    a->po.full = cli_full();
    a->po.max_rows = a->po.full ? 0 : 12;
    a->po.max_terms = a->po.full ? 0 : 6;
    return 0;
}

/* one sample's outputs, as `predict` prints them (local and remote alike) */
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

/* predict --rows FILE|-: every line a sample */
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

static void put_num(FILE *f, double v) {
    if (isfinite(v)) fprintf(f, "%.9g", v);
    else fputs("null", f);
}

static void put_jstr(FILE *f, const char *s) {
    const unsigned char *p = (const unsigned char *)(s ? s : "");
    fputc('"', f);
    for (; *p; p++) {
        if (*p == '"' || *p == '\\') fprintf(f, "\\%c", *p);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

/* trace/step --out FILE --no-weights: the file without the layers' parameters, their gradients and the
 * update's other tensors (only each update's delta stays). The names come from the model in use. */
static const cli_state *g_trace_no_weights; /* set: --no-weights, with the session whose model names them */

static int is_param_item(const nmz_trace_event *ev, const char *item) {
    nmz_layer *l;
    int i;
    if (ev->phase == NMZ_TRACE_UPDATE) return strcmp(item, "delta") != 0;
    if (!g_trace_no_weights->net || ev->layer < 0 || ev->layer >= nmz_net_layer_count(g_trace_no_weights->net)) return 0;
    l = nmz_net_layer(g_trace_no_weights->net, ev->layer);
    if (!strncmp(item, "dL/d", 4)) item += 4;
    for (i = 0; i < nmz_layer_param_count(l); i++)
        if (!strcmp(nmz_layer_param_name(l, i), item)) return 1;
    return 0;
}

static nmz_status write_event(const nmz_trace_event *ev, FILE *f) {
    nmz_trace_event e;
    int i;
    if (!g_trace_no_weights) return nmz_trace_event_write_json_obj(ev, f);
    e = *ev;
    e.n_items = 0;
    for (i = 0; i < ev->n_items; i++)
        if (!is_param_item(ev, ev->items[i].name)) e.items[e.n_items++] = ev->items[i];
    return nmz_trace_event_write_json_obj(&e, f);
}

/* the trace as one JSON object: what went in, then the events by phase; one loss event is an object */
int cli_write_trace(const char *path, const nmz_trace_recorder *rec, const char *model, const float *x, int nx,
                    const char *text, const float *t, int nt) {
    static const struct {
        nmz_trace_phase ph;
        const char *key;
    } k_phases[] = {{NMZ_TRACE_FORWARD, "forward"}, {NMZ_TRACE_LOSS, "loss"}, {NMZ_TRACE_BACKWARD, "backward"},
                    {NMZ_TRACE_UPDATE, "update"}};
    FILE *f = cli_fopen(path, "wb");
    size_t i, k, n = nmz_trace_recorder_count(rec);
    int j;
    if (!f) return fail("cannot write %s", path);
    fputs("{\"model\": ", f);
    if (model) put_jstr(f, model);
    else fputs("null", f);
    fputs(", \"input\": ", f);
    if (text) {
        put_jstr(f, text);
    } else {
        fputc('[', f);
        for (j = 0; j < nx; j++) {
            if (j) fputs(", ", f);
            put_num(f, x[j]);
        }
        fputc(']', f);
    }
    fputs(", \"target\": [", f);
    for (j = 0; j < nt; j++) {
        if (j) fputs(", ", f);
        put_num(f, t[j]);
    }
    fputc(']', f);
    for (k = 0; k < sizeof k_phases / sizeof k_phases[0]; k++) {
        size_t count = 0, done = 0;
        int one;
        for (i = 0; i < n; i++) count += nmz_trace_recorder_get(rec, i)->phase == k_phases[k].ph;
        if (!count) continue; /* a phase the pass did not have */
        one = k_phases[k].ph == NMZ_TRACE_LOSS && count == 1;
        fprintf(f, ",\n\"%s\": %s", k_phases[k].key, one ? "" : "[");
        for (i = 0; i < n; i++) {
            const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
            if (ev->phase != k_phases[k].ph) continue;
            if (done++) fputs(",\n ", f);
            if (write_event(ev, f) != NMZ_OK) break;
        }
        if (!one) fputc(']', f);
    }
    fputs("}\n", f);
    if (fclose(f) != 0) return fail("cannot write %s", path);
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
    int *ids, *tgt, T, unit, layer, pos, head, attn_n;
    float *image;  /* a join model's (--image FILE, or the --sample's row): npx values, P positions before the text */
    int npx, P;
    long sample;
    const char *data, *out, *text;
    print_opts po;
    nmz_train_opts o;
    unsigned mask;
} seq_args;

static int parse_seq_args(cli_state *st, int argc, char **argv, seq_args *a) {
    int i;
    long n;
    int c, h, w;
    const char *image = NULL;
    memset(a, 0, sizeof *a); /* first: the callers free a->ids, a->tgt and a->image even when this fails */
    if (nmz_net_diffusion(st->net, NULL)) /* its rows (a noisy image, a step) are made as it trains */
        return fail("a diffusion model has no trace of a text: use train, test and generate%s", "");
    a->o = *nmz_net_train_config(st->net);
    a->unit = -1;
    a->layer = -1;
    a->pos = -1;
    a->head = -1;
    a->attn_n = 1;
    for (i = 1; i < argc; i++) {
        const char *s = argv[i], *val;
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
        if (!strcmp(s, "--text") || !strcmp(s, "--sample") || !strcmp(s, "--data") || !strcmp(s, "--out") ||
            !strcmp(s, "--unit") || !strcmp(s, "--layer") || !strcmp(s, "--image")) {
            if (!(val = cli_opt_value(argc, argv, &i))) return 1;
            if (!strcmp(s, "--text")) a->text = val;
            else if (!strcmp(s, "--image")) image = val;
            else if (!strcmp(s, "--data")) a->data = val;
            else if (!strcmp(s, "--out")) a->out = val;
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
    if (nmz_net_image_input(st->net, &c, &h, &w, &a->P)) { /* a join model's image: --image FILE with --text */
        a->npx = c * h * w;
        if (a->text && !image) return fail("an image model's text is about an image: --image FILE --text \"TEXT\"%s", "");
        if (!(a->image = malloc((size_t)a->npx * sizeof *a->image))) return fail("out of memory%s", "");
        if (image && nmz_image_load(image, c, h, w, 0, a->image) != NMZ_OK) return lib_fail("--image");
    } else if (image) {
        return fail("--image: this model reads no image%s", "");
    }
    if (a->text) { /* in the model's units: its characters (normalised as it was trained, e.g. no tashkeel), tokens */
        int *u = NULL, m = 0, k;
        uint32_t bad = 0;
        if (!nmz_net_unit_count(st->net) || nmz_net_unit_count(st->net) != nmz_net_output_size(st->net))
            return fail("--text needs a text model (a vocabulary or tokenizer of its output's size)%s", NULL);
        if (nmz_net_encode(st->net, a->text, strlen(a->text), &u, &m, &bad) != NMZ_OK) {
            char lbl[24];
            if (!bad) return lib_fail("--text");
            fprintf(stderr, "error: '%s' (U+%04X) is not in the model's vocabulary (`show vocab` lists it)\n",
                    cli_char_label(bad, lbl, sizeof lbl), (unsigned)bad);
            return 1;
        }
        if (m < 2 || m > 10000) {
            free(u);
            fprintf(stderr, "error: --text has %d %s; it needs %s %s (the net predicts each next one)\n", m,
                    nmz_net_unit_name(st->net, m != 1), m < 2 ? "at least 2" : "at most 10000", nmz_net_unit_name(st->net, 1));
            return 1;
        }
        a->T = m - 1;
        a->ids = malloc((size_t)m * sizeof *a->ids);
        a->tgt = malloc((size_t)m * sizeof *a->tgt);
        if (!a->ids || !a->tgt) {
            free(u);
            return fail("out of memory%s", NULL);
        }
        for (k = 0; k < m; k++) {
            if (k + 1 < m) a->ids[k] = u[k];
            if (k > 0) a->tgt[k - 1] = u[k];
        }
        free(u);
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
        a->T = ds->time_steps - a->P; /* (a join's row: its image's values, then the text) */
        a->ids = malloc((size_t)a->T * sizeof *a->ids);
        a->tgt = malloc((size_t)a->T * sizeof *a->tgt);
        if (!a->ids || !a->tgt) {
            nmz_dataset_free(ds);
            return fail("out of memory%s", NULL);
        }
        if (a->npx) memcpy(a->image, ds->x + (size_t)(a->sample - 1) * ds->n_inputs, (size_t)a->npx * sizeof *a->image);
        for (t = 0; t < a->T; t++) {
            a->ids[t] = (int)ds->x[(size_t)(a->sample - 1) * ds->n_inputs + a->npx + t];
            a->tgt[t] = (int)ds->y[(size_t)(a->sample - 1) * ds->time_steps + a->P + t];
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
            fprintf(stderr, "error: the text has %d positions but the model's context window is %d %s (use a "
                            "shorter --text)\n", a->T, ctx, nmz_net_unit_name(st->net, 1));
            return 1;
        }
    }
    a->po.full = cli_full();
    a->po.max_rows = a->po.full ? 0 : 24;
    a->po.max_terms = a->po.full ? 0 : 6;
    a->po.at_set = a->unit >= 0;
    return 0;
}

/* the sample's ids [1, T] and (t not NULL) its next ids one-hot [1, T, V]; a join model's: its image's values
 * first [1, npx + T], and P positions without targets [1, P + T, V] */
static int seq_tensors(const seq_args *a, int V, int last_only, nmz_tensor *x, nmz_tensor *t) {
    int xs[2], ts[3], k;
    xs[0] = ts[0] = 1;
    xs[1] = a->npx + a->T;
    ts[1] = a->P + a->T;
    ts[2] = V;
    if (nmz_tensor_reshape(x, 2, xs) != NMZ_OK || (t && nmz_tensor_reshape(t, 3, ts) != NMZ_OK)) return 1;
    if (t) nmz_tensor_zero(t);
    if (a->npx) memcpy(x->data, a->image, (size_t)a->npx * sizeof *x->data);
    for (k = 0; k < a->T; k++) {
        x->data[a->npx + k] = (float)a->ids[k];
        if (t && (!last_only || k == a->T - 1)) t->data[(size_t)(a->P + k) * V + a->tgt[k]] = 1.0f;
    }
    return 0;
}

/* every parameter after the other (a host copy): the size of a step's update */
static float *params_copy(nmz_net *net) {
    size_t n = nmz_net_param_count(net), at = 0;
    float *p = malloc((n ? n : 1) * sizeof *p);
    int i, j;
    for (i = 0; p && i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *v = nmz_layer_param_value(l, j);
            if (at + v->size > n) break;
            memcpy(p + at, v->data, v->size * sizeof *p);
            at += v->size;
        }
    }
    return p;
}

/* step without --verbose: one line, the step, its time, the loss before and after it; --json also has the
 * update's size */
static void step_summary(nmz_net *net, const float *before, double L, double L_after, double secs) {
    float *after = params_copy(net);
    size_t i, n = nmz_net_param_count(net);
    double sq = 0, mx = 0;
    for (i = 0; before && after && i < n; i++) {
        double d = fabs((double)after[i] - before[i]);
        sq += d * d;
        if (d > mx) mx = d;
    }
    free(after);
    printf("step %ld done in %s, loss %.4g -> %.4g\n", nmz_net_step(net), CLI_DUR(secs), L, L_after);
    cli_json_int("step", nmz_net_step(net));
    cli_json_num("loss_after", L_after);
    cli_json_num("update_norm", sqrt(sq));
    cli_json_num("update_max", mx);
}

/* a server's model: its structure is here, the pass and its view are made there */
static int on_server(const cli_state *st) { return st->remote.active && nmz_net_is_structure_only(st->net); }

/* the view's choices: the command's rows and terms, --ascii, --explain, --full */
static nmz_explain_opts view_opts(const print_opts *po) {
    nmz_explain_opts o = *po;
    o.ascii = print_is_ascii();
    o.legend = cli_explain();
    return o;
}

static void seq_header(cli_state *st, int apply, int T) {
    if (nmz_net_image_input(st->net, NULL, NULL, NULL, NULL))
        printf("%s of one image and its text (%d position%s after the image's): every value of the forward and "
               "backward pass\n", apply ? "STEP" : "TRACE", T, T == 1 ? "" : "s");
    else if (net_has_attention(st->net))
        printf("%s of one sequence (%d position%s) through a Transformer: attention step by step\n",
               apply ? "STEP" : "TRACE", T, T == 1 ? "" : "s");
    else
        printf("%s of one sequence (%d step%s): every value of the forward and backward pass, unrolled through time\n",
               apply ? "STEP" : "TRACE", T, T == 1 ? "" : "s");
}

static void sample_header(int apply, const sample_args *a) {
    printf("%s for one sample: every value of the forward and backward pass\n", apply ? "STEP" : "TRACE");
    if (a->sample) printf("(sample %ld of %s)\n", a->sample, a->data);
}

/* after a printed view: the step's or the trace's last line */
static void view_end(int apply, int seq, long step, double L) {
    printf("\n");
    print_rule();
    if (apply) printf("Weights updated (step %ld). Loss before: %.6g\n", step, L);
    else if (seq) printf("Loss %.6g (perplexity %.3f). Nothing changed; `step` applies the update.\n", L, exp(L));
    else printf("Loss %.6g. Nothing changed; `step` applies the update.\n", L);
}

static int run_trace_seq(cli_state *st, int argc, char **argv, int apply) {
    seq_args a;
    nmz_trace_pass p;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_explain_opts eo;
    nmz_explain_seq seq;
    double L = 0, L_after = 0, t0 = cli_now();
    float *before = NULL;
    long step = 0;
    int rc = 1, V = nmz_net_output_size(st->net), print, remote = on_server(st), ids;
    memset(&p, 0, sizeof p);
    if (parse_seq_args(st, argc, argv, &a)) goto out;
    if (nmz_net_unit_count(st->net) != V) {
        fail("this sequence model has no vocabulary or tokenizer of its output's size%s", NULL);
        goto out;
    }
    /* the whole trace on the screen: trace without --out, step with --verbose */
    print = apply ? cli_verbose() || cli_full() : !a.out || cli_verbose();
    ids = remote && !a.npx; /* a server takes the targets as ids (a join's: one-hot, its image's positions have none) */
    if (seq_tensors(&a, V, 0, &x, ids ? NULL : &t)) goto lib;
    eo = view_opts(&a.po);
    memset(&seq, 0, sizeof seq);
    seq.unit = a.unit;
    seq.layer = a.layer;
    seq.pos = a.pos;
    seq.head = a.head;
    seq.attn_n = a.attn_n;
    if (remote) { /* (remote mode hands over only a printed view: --out and a step's two lines are its own) */
        char *lines = NULL;
        size_t n = 0;
        if (cli_remote_view(st, apply, &x, ids ? NULL : &t, ids ? a.tgt : NULL, argc, argv, &eo, &seq, &L, &step, &lines, &n))
            goto out;
        seq_header(st, apply, a.T);
        fwrite(lines ? lines : "", 1, n, stdout);
        free(lines);
        view_end(apply, 1, step, L);
        cli_json_num("loss", L);
        cli_json_bool("applied", apply);
        rc = 0;
        goto out;
    }
    if (apply && !print && !(before = params_copy(st->net))) goto lib;
    /* the pass (a trace previews the update, a step applies it), and when printed first the last step's loss
     * alone, followed back through time: the library's, as a server makes it. Printed, it records what the view
     * shows; --out records all of it. */
    if ((print && !a.out ? nmz_net_trace_view(st->net, &x, &t, &a.o, apply, &eo, &seq, &p)
                         : nmz_net_trace_pass(st->net, &x, &t, &a.o, apply,
                                              (a.out ? NMZ_PASS_RECORD : 0u) | (print ? NMZ_PASS_VIEWS : 0u), a.layer,
                                              &p)) != NMZ_OK)
        goto lib;
    L = p.loss;
    seq.sv = p.sv.T ? &p.sv : NULL;
    seq.grad_e = p.grad_e;
    if (print) seq_header(st, apply, a.T);
    if (print && nmz_explain_trace(p.rec, st->net, &eo, apply, &seq, cli_print_line, NULL) != NMZ_OK) goto lib;
    if (apply) st->dirty = 1;
    if (a.out) {
        float *xf = malloc(sizeof(float) * (size_t)a.T), *tf = malloc(sizeof(float) * (size_t)a.T);
        int k, w;
        for (k = 0; xf && tf && k < a.T; k++) {
            xf[k] = (float)a.ids[k];
            tf[k] = (float)a.tgt[k];
        }
        if (print) {
            printf("\n");
            print_rule();
        }
        w = xf && tf ? cli_write_trace(a.out, p.rec, st->path, xf, a.T, a.text, tf, a.T) : fail("out of memory%s", NULL);
        free(xf);
        free(tf);
        if (w) goto out;
        if (!cli_verbose()) cli_wrote_file(apply ? "step" : "trace", a.out);
        if (print) {
            if (apply) printf("Weights updated (step %ld). Loss before: %.6g\n", nmz_net_step(st->net), L);
            else printf("Loss %.6g (perplexity %.3f). Nothing changed; `step` applies the update.\n", L, exp(L));
        }
    } else if (print) {
        view_end(apply, 1, nmz_net_step(st->net), L);
    }
    if (apply && !print) { /* the step in two lines */
        if (nmz_net_forward_mode(st->net, &x, 0, NULL) != NMZ_OK || nmz_net_compute_loss(st->net, &t, &L_after) != NMZ_OK)
            goto lib;
        step_summary(st->net, before, L, L_after, cli_now() - t0);
    }
    cli_json_num("loss", L);
    cli_json_bool("applied", apply);
    rc = 0;
    goto out;
lib:
    lib_fail(apply ? "step" : "trace");
out:
    nmz_trace_pass_free(&p);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    free(before);
    free(a.ids);
    free(a.tgt);
    free(a.image);
    return rc;
}

static int run_trace(cli_state *st, int argc, char **argv, int apply) {
    sample_args a;
    nmz_trace_pass p;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_explain_opts eo;
    int rc = 1, print;
    double L = 0, L_after = 0, t0 = cli_now();
    float *before = NULL;
    long step = 0;
    memset(&p, 0, sizeof p);
    if (!need_net(st)) return 1;
    if (nmz_net_layer_count(st->net) == 0) return fail("the network has no layers%s", NULL);
    if (nmz_net_is_sequence(st->net)) return run_trace_seq(st, argc, argv, apply);
    if (parse_sample(st, argc, argv, &a, 1, 1)) goto out;
    print = apply ? cli_verbose() || cli_full() : !a.out || cli_verbose(); /* step: two lines unless --verbose */
    if (sample_tensors(st, &a, &x, &t)) goto lib;
    eo = view_opts(&a.po);
    if (on_server(st)) { /* (remote mode hands over only a printed view) */
        char *lines = NULL;
        size_t n = 0;
        if (cli_remote_view(st, apply, &x, &t, NULL, argc, argv, &eo, NULL, &L, &step, &lines, &n)) goto out;
        sample_header(apply, &a);
        fwrite(lines ? lines : "", 1, n, stdout);
        free(lines);
        view_end(apply, 0, step, L);
        cli_json_num("loss", L);
        cli_json_bool("applied", apply);
        rc = 0;
        goto out;
    }
    if (apply && !print && !(before = params_copy(st->net))) goto lib;
    /* trace = evaluation-mode pass + preview (changes nothing); step = a real training step. Printed, it records
     * what the view shows; --out records all of it. */
    if ((print && !a.out ? nmz_net_trace_view(st->net, &x, &t, &a.o, apply, &eo, NULL, &p)
                         : nmz_net_trace_pass(st->net, &x, &t, &a.o, apply, a.out ? NMZ_PASS_RECORD : 0u, -1, &p)) !=
        NMZ_OK)
        goto lib;
    L = p.loss;
    if (print) sample_header(apply, &a);
    if (print && nmz_explain_trace(p.rec, st->net, &eo, apply, NULL, cli_print_line, NULL) != NMZ_OK) goto lib;
    if (apply) st->dirty = 1;
    if (a.out) {
        if (print) {
            printf("\n");
            print_rule();
        }
        if (cli_write_trace(a.out, p.rec, st->path, a.x, nmz_net_input_size(st->net), NULL, a.t,
                            nmz_net_target_size(st->net)))
            goto out;
        if (!cli_verbose()) cli_wrote_file(apply ? "step" : "trace", a.out);
        if (print) {
            if (apply) printf("Weights updated (step %ld). Loss before: %.6g\n", nmz_net_step(st->net), L);
            else printf("Loss %.6g. Nothing changed; `step` applies the update.\n", L);
        }
    } else if (print) {
        view_end(apply, 0, nmz_net_step(st->net), L);
    }
    if (apply && !print) { /* the step in two lines */
        if (nmz_net_forward_mode(st->net, &x, 0, NULL) != NMZ_OK || nmz_net_compute_loss(st->net, &t, &L_after) != NMZ_OK)
            goto lib;
        step_summary(st->net, before, L, L_after, cli_now() - t0);
    }
    cli_json_num("loss", L);
    cli_json_bool("applied", apply);
    rc = 0;
    goto out;
lib:
    lib_fail(apply ? "step" : "trace");
out:
    nmz_trace_pass_free(&p);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    sample_free(&a);
    free(before);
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
        free(sa.image);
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
        printf("  skipped %zu check(s) at kinks (a relu, a max-pool or an l1 residual switching within +-e)%s\n", r.kinks,
               cli_explain() ? ": there (L(w+e) - L(w-e)) / 2e is not a derivative" : "");
    cli_json_int("checked", (long long)r.checked);
    cli_json_int("failures", (long long)r.failures);
    cli_json_int("kinks", (long long)r.kinks);
    cli_json_num("max_abs_error", r.max_abs_err);
    cli_json_bool("passed", r.failures == 0);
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
    cli_json_file(st->path);
    cli_json_bool("optimizer", !(flags & NMZ_SAVE_NO_OPTIMIZER));
    return 0;
}

static int cmd_load(cli_state *st, int argc, char **argv) {
    nmz_net *net = NULL;
    if (argc != 2) return fail("usage: load FILE%s", NULL);
    if (nmz_net_load(&net, argv[1]) != NMZ_OK) return lib_fail("load");
    cli_timing("%s: model read", argv[1]);
    cli_replace_net(st, net, argv[1]);
    cli_json_str("file", argv[1]);
    cli_json_int("params", (long long)nmz_net_param_count(net));
    cli_json_int("inputs", nmz_net_input_size(net));
    cli_json_int("outputs", nmz_net_output_size(net));
    if (st->oneshot) return 0; /* -m FILE: stay quiet */
    printf("Loaded %s: %d input%s %s %d output%s, %zu parameters\n", argv[1], nmz_net_input_size(net),
           CLI_S(nmz_net_input_size(net)), sym("→", "->"), nmz_net_output_size(net), CLI_S(nmz_net_output_size(net)),
           nmz_net_param_count(net));
    return 0;
}

static void import_line(const char *line, void *user) {
    (void)user;
    if (cli_verbose()) printf("  %s\n", line); /* the format, the architecture, the steps: --verbose */
}

/* import FILE|DIR: a model made elsewhere (the library's registries of formats and architectures): the format is
 * detected, the architecture read from config.json */
static int cmd_import(cli_state *st, int argc, char **argv) {
    nmz_net *net = NULL;
    nmz_import_report rep;
    char size[32];
    if (argc != 2)
        return fail_hint("usage: import FILE|DIR%s", NULL,
                         "a checkpoint's directory (config.json and its weights) or its weights file (.safetensors, .gguf, "
                         ".bin, .onnx)");
    if (nmz_import_ex(&net, argv[1], import_line, NULL, &rep) != NMZ_OK) return lib_fail("import");
    cli_replace_net(st, net, NULL);
    printf("Imported %s: %s parameters, context %d tokens\n", argv[1],
           cli_fmt_count((long long)nmz_net_param_count(net), size, sizeof size), nmz_net_context_length(net));
    if (rep.dequantised[0]) /* a quantised GGUF file: said always, in one line */
        printf("Weights dequantised to float32 from %s.\n", rep.dequantised);
    cli_json_str("format", rep.format);
    if (rep.dequantised[0]) cli_json_str("dequantised", rep.dequantised);
    if (!st->output) printf("(not saved: `save FILE`, or -o FILE)\n");
    cli_json_int("params", (long long)nmz_net_param_count(net));
    cli_json_int("context", nmz_net_context_length(net));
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

/* set device D: the session's device, checked now (no network needed) */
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
    cli_json_str("device", value);
    return 0;
}

/* generation settings: length N, temperature X, end TEXT, chat-user TEXT, chat-agent TEXT ("none" clears a number,
 * "" a text). Returns 1 when
 * argv[*i] is one (*i at its value), 0 when not, -1 on a bad value (printed). */
int cli_gen_setting(int argc, char **argv, int *i, cli_gen_set *gs) {
    const char *a = argv[*i], *v;
    long n;
    double d;
    if (strcmp(a, "length") && strcmp(a, "temperature") && strcmp(a, "end") && strcmp(a, "chat-user") &&
        strcmp(a, "chat-agent"))
        return 0;
    if (*i + 1 >= argc) return cli_fail("set %s needs a value%s", a), -1;
    v = argv[++*i];
    if (!strcmp(a, "length")) {
        if (!strcmp(v, "none")) n = 0;
        else if (!cli_parse_int(v, 1, 100000000, &n))
            return cli_fail("set length needs the number of characters (tokens) to generate, or none; got '%s'", v), -1;
        gs->length = (int)n;
        gs->has_length = 1;
    } else if (!strcmp(a, "temperature")) {
        if (!strcmp(v, "none")) d = 0;
        else if (!cli_parse_double(v, &d) || !(d > 0) || d > 1000)
            return cli_fail("set temperature needs a number > 0 (0.7 is the default), or none; got '%s'", v), -1;
        gs->temperature = d;
        gs->has_temperature = 1;
    } else {
        cli_unescape((char *)v); /* \n and \\, as in every text option */
        if (!strcmp(a, "end")) {
            gs->end = v;
            gs->has_end = 1;
        } else if (!strcmp(a, "chat-user")) {
            gs->chat_user = v;
            gs->has_chat_user = 1;
        } else {
            gs->chat_agent = v;
            gs->has_chat_agent = 1;
        }
    }
    return 1;
}

/* a stored text in quotes, a newline as \n */
static void put_quoted(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '\n') fputs("\\n", stdout);
        else if (*s == '\\') fputs("\\\\", stdout);
        else putchar(*s);
    }
    putchar('"');
}

void cli_print_chat_format(const nmz_net *net) { cli_print_chat_text(nmz_net_chat_user(net), nmz_net_chat_agent(net)); }

void cli_print_chat_text(const char *u, const char *a) {
    if (!u && !a) {
        printf("none (set chat-user TEXT and chat-agent TEXT)\n");
    } else {
        printf("user ");
        if (u) put_quoted(u);
        else printf("none");
        printf(", agent ");
        if (a) put_quoted(a);
        else printf("none");
        printf("\n");
    }
    cli_json_begin_obj("chat");
    cli_json_str("user", u ? u : "");
    cli_json_str("agent", a ? a : "");
    cli_json_end_obj();
}

/* --json: "generate": {"length" (0: none), "temperature" (the one used), "end" ("": none)} */
void cli_json_gen(int length, double temperature, const char *end) {
    char t[32];
    snprintf(t, sizeof t, "%g", temperature > 0 ? temperature : (double)NMZ_GEN_TEMPERATURE);
    cli_json_begin_obj("generate");
    cli_json_int("length", length);
    cli_json_num("temperature", atof(t));
    cli_json_str("end", end ? end : "");
    cli_json_end_obj();
}

/* "length 150, temperature 0.7 (default), end "_done_"" */
void cli_print_gen_settings(int length, double temperature, const char *end) {
    char t[32];
    if (length > 0) printf("length %d", length);
    else printf("length none (generate --length N, or set length N)");
    snprintf(t, sizeof t, "%g", temperature > 0 ? temperature : (double)NMZ_GEN_TEMPERATURE);
    printf(", temperature %s%s, end ", t, temperature > 0 ? "" : " (default)");
    if (end && *end) {
        const char *p;
        putchar('"');
        for (p = end; *p; p++) {
            if (*p == '\n') fputs("\\n", stdout);
            else if (*p == '\\') fputs("\\\\", stdout);
            else putchar(*p);
        }
        printf("\"\n");
    } else {
        printf("none\n");
    }
}

/* set NAME VALUE ...: a setting is a word and its value. "-" before a name: said with the word to write */
int cli_set_pairs(int argc, char **argv) {
    int i;
    if (argc < 2) return cli_fail("usage: set NAME VALUE ... (see `help set`)%s", NULL);
    for (i = 1; i < argc; i += 2) {
        if (argv[i][0] == '-') {
            char msg[300];
            snprintf(msg, sizeof msg, "'%.60s' is not a setting: a setting is a word and its value, e.g. set %.60s VALUE "
                                      "(see `help set`)",
                     argv[i], argv[i] + strspn(argv[i], "-"));
            return cli_fail("%s", msg);
        }
        if (i + 1 >= argc) return cli_fail("set %s needs a value (see `help set`)", argv[i]);
    }
    return 0;
}

/* the training settings, as `set` writes them: the main ones on one line, or (all) one per line */
void cli_print_train_settings(const nmz_net *net, int all) {
    int i, n = nmz_train_setting_count(), first = 1;
    char v[256];
    for (i = 0; i < n; i++) {
        if (!all && !nmz_train_setting_main(i)) continue;
        nmz_net_train_setting(net, i, v, sizeof v);
        if (all) printf("%s%-13s %s\n", first ? "" : "               ", nmz_train_setting_name(i), v);
        else printf("%s%s %s", first ? "" : ", ", nmz_train_setting_name(i), v);
        first = 0;
    }
    if (!all) printf("\n               (--full: all %d; `set NAME VALUE` changes one)\n", n);
    cli_json_train_settings(net);
}

/* --json: "training", every setting as `set` takes it */
void cli_json_train_settings(const nmz_net *net) {
    int i;
    char v[256];
    cli_json_begin_obj("training");
    for (i = 0; i < nmz_train_setting_count(); i++) {
        nmz_net_train_setting(net, i, v, sizeof v);
        cli_json_str(nmz_train_setting_name(i), v);
    }
    cli_json_end_obj();
}

/* set NAME VALUE ...: a text model's generation settings and chat format, the training settings and the input
 * normalization (stored with the model), and the session's device. Nothing changes when one is refused. */
static int cmd_set(cli_state *st, int argc, char **argv) {
    nmz_train_opts old;
    char old_loss[256], changed[600] = "";
    int i, others = 0, gen = 0, loss_set = 0;
    size_t w = 0;
    const char *norm = NULL;
    nmz_norm nk = NMZ_NORM_NONE;
    cli_gen_set gs;
    memset(&gs, 0, sizeof gs);
    if (cli_set_pairs(argc, argv)) return 1;
    for (i = 1; i < argc; i += 2) { /* the device first: it needs no network */
        if (!strcmp(argv[i], "device")) {
            if (set_device(st, argv[i + 1])) return 1;
        } else {
            others = 1;
        }
    }
    if (!others) return 0;
    if (!need_net(st)) return 1;
    old = *nmz_net_train_config(st->net);
    nmz_net_loss_spec(st->net, old_loss, sizeof old_loss);
    for (i = 1; i < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        int j = i, r;
        if (!strcmp(a, "device")) continue;
        if ((r = cli_gen_setting(argc, argv, &j, &gs)) < 0) goto undo;
        if (r > 0) {
            gen = 1;
            continue;
        }
        if (!strcmp(a, "normalize")) {
            if (nmz_norm_parse(v, &nk) != NMZ_OK) {
                lib_fail("set normalize");
                goto undo;
            }
            norm = v;
            continue;
        }
        if (nmz_train_setting_index(a) < 0) {
            fail("unknown setting '%s' (see `help set`)", a);
            goto undo;
        }
        if (nmz_net_set_train_setting(st->net, a, v) != NMZ_OK) {
            lib_fail("set");
            goto undo;
        }
        loss_set |= !strcmp(a, "loss");
        if (w < sizeof changed)
            w += (size_t)snprintf(changed + w, sizeof changed - w, "%s%s %s", w ? ", " : "", a, v);
    }
    if (gen && !nmz_net_vocab(st->net) && !nmz_net_tokenizer(st->net)) {
        fail("length, temperature, end, chat-user and chat-agent are a text model's generation settings%s", NULL);
        goto undo;
    }
    if (gen && ((gs.has_length && nmz_net_set_gen_length(st->net, gs.length) != NMZ_OK) ||
                (gs.has_temperature && nmz_net_set_gen_temperature(st->net, (float)gs.temperature) != NMZ_OK) ||
                (gs.has_end && nmz_net_set_gen_end(st->net, gs.end) != NMZ_OK) ||
                (gs.has_chat_user && nmz_net_set_chat_user(st->net, gs.chat_user) != NMZ_OK) ||
                (gs.has_chat_agent && nmz_net_set_chat_agent(st->net, gs.chat_agent) != NMZ_OK))) {
        lib_fail("set");
        goto undo;
    }
    if (norm && nmz_net_set_normalization(st->net, nk) != NMZ_OK) {
        lib_fail("set normalize");
        goto undo;
    }
    st->dirty = 1;
    if (norm) printf("Normalization: %s%s\n", nmz_norm_name(nk), nk ? " (fitted at the next train)" : "");
    if (gs.has_length || gs.has_temperature || gs.has_end) {
        printf("Generation: ");
        cli_print_gen_settings(nmz_net_gen_length(st->net), nmz_net_gen_temperature(st->net), nmz_net_gen_end(st->net));
        cli_json_gen(nmz_net_gen_length(st->net), nmz_net_gen_temperature(st->net), nmz_net_gen_end(st->net));
    }
    if (gs.has_chat_user || gs.has_chat_agent) {
        printf("Chat: ");
        cli_print_chat_format(st->net);
    }
    if (w) {
        printf("Training: %s (stored with the model; `train --NAME VALUE` changes one run only)\n", changed);
        cli_json_train_settings(st->net);
    }
    return 0;
undo: /* as it was */
    *nmz_net_train_config(st->net) = old;
    if (loss_set) nmz_net_set_loss_spec(st->net, old_loss);
    return 1;
}

static int cmd_reinit(cli_state *st, int argc, char **argv) {
    uint64_t seed = nmz_random_seed(); /* without SEED: new weights each time */
    if (!need_net(st)) return 1;
    if (argc > 2 || (argc == 2 && !cli_parse_u64(argv[1], &seed))) return fail("usage: reinit [SEED]%s", NULL);
    if (nmz_net_reinit(st->net, seed) != NMZ_OK) return lib_fail("reinit");
    st->dirty = 1;
    printf("New random weights (seed %llu); training steps and optimizer state reset.\n", (unsigned long long)seed);
    cli_json_int("seed", (long long)seed);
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

/* options: the global options (as `help options`) */
static int cmd_options(cli_state *st, int argc, char **argv) {
    (void)st;
    (void)argv;
    if (argc > 1) return fail("usage: options  (the global options)%s", NULL);
    cli_print_help("options", NULL);
    return 0;
}

/* version: the program's version; --full: the builds, commits and dates of the program, library and protocol */
static int cmd_version(cli_state *st, int argc, char **argv) {
    (void)st;
    (void)argv;
    if (argc > 1) return fail("usage: version [--full]%s", NULL);
    if (cli_full())
        printf("neuromz-cli %s (build %s; library %s, build %s; protocol %s, build %s)\n", NMZ_CLI_VERSION,
               cli_build_id(), NMZ_VERSION_STRING, nmz_build_id(), NMZP_VERSION, nmzp_build_id());
    else
        printf("neuromz %s\n", NMZ_CLI_VERSION);
    cli_json_str("version", NMZ_CLI_VERSION);
    if (cli_full()) {
        cli_json_str("build", cli_build_id());
        cli_json_str("library", NMZ_VERSION_STRING);
        cli_json_str("library_build", nmz_build_id());
        cli_json_str("protocol", NMZP_VERSION);
        cli_json_str("protocol_build", nmzp_build_id());
    }
    return 0;
}
/* `! COMMAND` is a line of the shell (main.c runs it with the line as typed); a one-shot command has the
 * user's own shell around it */
static int cmd_shell_escape(cli_state *st, int argc, char **argv) {
    (void)st;
    (void)argc;
    (void)argv;
    return fail("`! COMMAND` is a line of the shell (start `neuromz`, then type it); outside it, your own shell runs "
                "commands%s", NULL);
}

static int cmd_quit(cli_state *st, int argc, char **argv) {
    (void)argc;
    (void)argv;
    st->quit = 1;
    return 0;
}

static const cmd k_cmds[] = {
    {"new", cmd_new, "new INPUT LAYER... [options]",
     "    new 2 4 1                                       numbers\n"
     "    new 28x28 8:conv:k=3 8:pool:k=2 10              image\n"
     "    new 12x5 32:proj 32 32:last 1                   series\n"
     "    new text 320 64:embed 64 96:out                 text\n"
     "    new 'join( image 3x32x32 64:patch:k=4 + text 40 64:embed )' 64:attn=prefix 96:out   text about an image\n"
     "    new 'join( text 40 64:embed + image 3x32x32 64:patch:k=4 )' 64:attn=full 3:unpatch:k=4 3:out --diffusion\n"
     "                                                    text to image\n"
     "  Types: numbers, image, series, text, join, diffusion\n"
     "  More: help new <type>"},
    {"show", cmd_show, "show [weights [--out FILE.csv] | filters | vocab | params | device | storage [--detail] [--user U] | gates [--text T | --data FILE] | attention [--text T | --data FILE] | sample N [--data SPEC] [--inputs SPEC] [--window W ...] | importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N] [--sample N]]",
     "Describe the network; `storage` (on a server) is what you keep there against your quota: models,\n"
     "  datasets and jobs (--detail: each one, largest first; an admin: --user U); nothing is deleted by itself.\n"
     "  `weights` prints the parameters, the first 12 columns of each matrix (--full: every\n"
     "  column, in blocks of 12; --out FILE.csv writes every parameter as layer,tensor,shape,index,value with 9\n"
     "  significant digits), `filters` draws the conv kernels as\n"
     "  ASCII heatmaps, `sample N` draws sample N (default from mnist:test) with the prediction; with a CSV's\n"
     "  column and window options (as train's) a window is printed raw, scaled and normalized, as the net sees it,\n"
     "  `vocab` lists a text model's characters. `gates` runs a text (--text, or --data FILE with\n"
     "  --from K --chars N, default 20000 characters) through an LSTM/GRU model and summarises its\n"
     "  gates: means, how often they are near 0 or 1, the forget/update gate per unit, memory half-lives.\n"
     "  `attention` (Transformers): a heatmap of query x key positions for --layer N --head H (1-based,\n"
     "  default 1 1; --full: all positions), and for every head what it mostly attends to (previous\n"
     "  character, itself, start of the word, ...) - measured over the text (default 4000 characters of\n"
     "  --data), in windows of the context length. Without --text/--data, gates and attention use the\n"
     "  first 2000 characters of the file the model was trained on. `params`: parameters per layer and\n"
     "  per component. `device`: where networks compute and whether it is ready (--full: why, the GPU's\n"
     "  memory, every device this build can use; no network needed). `importance`: permutation importance on\n"
     "  --data FILE, ranked with 95% intervals and the first layer's weights; --groups inputs|features|ages[:N]|\n"
     "  NAME=COLS;NAME=COLS or @FILE (one NAME=COLS per line); groups may overlap, each is permuted on its own\n"
     "  pass; repeat r uses seed --seed + r (printed), and with several targets the increase of each target's own\n"
     "  loss term is shown with its 95% interval (remotely: a job on the server; --detach, --queue-batch B).\n"
     "  --sample N: N rows at random (--limit N: the first N). A long run says its time after the first pass;\n"
     "  Ctrl-C (or `jobs cancel` of a job) keeps the groups finished by then (each with all its repeats)."},
    {"train", cmd_train, "train DATA... [options]",
     "Train. DATA is a CSV file (first INPUTS columns are inputs, the rest targets; a text label column\n"
     "  is one-hot encoded), a .nmzd file (`pack`), `mnist` (after `cmake --build build --target data`)\n"
     "  or an IDX images file. Several files, a glob ('m*.csv') or @LIST (a file of paths) are one run: each epoch\n"
     "  goes through them in turn (--shuffle-files --seed N: a new order every epoch), with one schedule, one\n"
     "  validation and one early stopping; the best epoch is kept. --lr-steps 1e-3x3,3e-4x3: a rate per run of\n"
     "  epochs. Columns: --inputs/--targets SPEC (index, A-B, NAME, NAME..NAME). Windows of a series: --window N\n"
     "  [--stride S] [--horizon H] [--series COL] [--window-scale none|minmax|zscore|last|minmax:LO,HI]\n"
     "  [--scale-columns SPEC] [--scale-ref COL] [--scale-targets none|same|diff, or one per target: diff,diff,none]\n"
     "  [--scale-only COLS: divided by the window's scale, not shifted] [--window-rows COL: only rows\n"
     "  where COL is nonzero end a window] [--val-window-rows COL: those of the --val-file, which may be the same\n"
     "  file; default the --window-rows column]. Windows are cut as batches need them (memory\n"
     "  holds the series, not the windows). --shuffle-files-from N: the listed order for the epochs before N, then\n"
     "  a new order every epoch. Normalisation: --normalize-from FILE, --normalize-groups\n"
     "  feature|channel (a warning on few rows). Remotely: --detach (print the job and\n"
     "  return), --queue-batch B, --stages or data too large: a plan (`help plans`), --as NAME (train a\n"
     "  copy), --label LABEL (also MODEL@LABEL). DATA: also a folder. --accumulate N: N batches an update.\n"
     "  --sample TEXT [--sample-length N]: a continuation each epoch.\n"
     "  --noise N: noise sigma 0..255 (C:out models).\n"
     "  --checkpoint-every N (epochs), Nm or Nh (default 30m, within an epoch too; 0m: none): MODEL@checkpoint,\n"
     "  here MODEL.checkpoint.nmz. With validation the best epoch's weights are kept; with bce outputs, the\n"
     "  AUC per output is printed.\n"
     "  Options override the stored config for this run only (use `set` to change it):\n"
     "  --limit N (first N samples) --epochs N --batch N --lr X --optimizer sgd|adam|adamw --schedule ...\n"
     "  --header/--no-header. On a terminal one progress line, then a summary line;\n"
     "  --verbose: what goes in, the settings, a line per epoch (--every N); --quiet: the summary only.\n"
     "  Warnings (once each): dead relu units, a constant output, huge pre-activations.\n"
     "  Validation: --val F (the last fraction F of DATA; of lines and CSV rows, F of them taken at random) or\n"
     "  --val-file FILE (a separate set, repeatable: the files join; then all of DATA trains). Text models: --seq-len N --carry/--no-carry\n"
     "  --clip X --patience N. A text model's DATA: running text (windows of --seq-len), one item per line (a\n"
     "  model made with --items: every line its own sequence) or a CSV of rows, each input + output from\n"
     "  position 0 with only the output counted in the loss: columns `input` and `output`, or --inputs NAME\n"
     "  --targets NAME (other columns ignored; a row longer than the context is refused).\n"
     "  AdamW: --weight-decay X --decay-all; per-batch schedule: --schedule warmup-cosine --warmup N|P%.\n"
     "  A warm-up and an end rate as P% follow the run (--lr X ends at P% of X); --verbose and --explain print\n"
     "  the schedule in batches and as a rate. --device auto|cpu|cuda: where this run computes (`show device`);\n"
     "  out of GPU memory, try a smaller --batch. Ctrl-C (training here) stops after the running batch and keeps\n"
     "  the model (-o FILE, or the session); a second Ctrl-C ends the program."},
    {"test", cmd_test, "test DATA [--limit N] [--batch N] [--out FILE.csv] [--inputs/--targets/--window ...] [--noise N [--seed N]] [--detach] [--queue-batch B]",
     "Loss and accuracy on a dataset (`mnist` = the 10 000 test images), a confusion matrix for a classifier,\n"
     "  each head's loss for a heads model; --out FILE: every row's predictions beside its targets (%.9g).\n"
     "  An image output (C:out): --noise N, the images with noise of sigma N in: L1, the model's PSNR and the\n"
     "  noisy input's PSNR (dB). A diffusion model: the mse of the predicted noise (--seed N: its draws).\n"
     "  --batch N: N rows (text: sequences) a pass, the memory of a pass grows with it (the same loss).\n"
     "  Remotely --detach makes it a job and returns (`jobs wait ID` prints the loss)."},
    {"predict", cmd_predict, "predict X1 ... Xn  |  predict --rows FILE|-  |  predict --sample N [--data SPEC]  |  predict --data FILE [--out FILE.csv] [--limit N]",
     "Run one sample forward and print the outputs; --rows FILE (- = standard input): one sample per line,\n"
     "  printed as single predictions are (remotely in as few requests as the server's frames allow);\n"
     "  with --data FILE (and no --sample): every row of the file, one line each with 9 significant digits,\n"
     "  to --out FILE or standard output (remotely: a job on the server; --detach, --queue-batch B)."},
    {"trace", cmd_trace_fwd, "trace (X1 ... Xn --target T... | --sample N [--data SPEC] | [--image FILE] --text TEXT) [--at F,Y,X] [--unit J] [--layer N] [--head H] [--pos P] [--out FILE.json [--no-weights]]",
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
     "  attends to, the residual stream, the prediction and the direct gradient path.\n"
     "  --out FILE.json: the whole trace as one JSON object {model, input, target, forward, loss, backward,\n"
     "  update}, and one line here (the printed trace with --verbose). --full: no row or term is left out.\n"
     "  An image model: --image FILE --text TEXT (or --sample N --data FILE.csv): every value, layer by layer."},
    {"step", cmd_step_fwd, "step (same arguments as trace) [--lr X] [--optimizer ...] [--out FILE.json [--no-weights]] [--verbose]",
     "One training step: one forward pass in training mode, one backward pass, one weight update. One line:\n"
     "  the step's number, its time, the loss before and after it on the same input (--json: also the update's size);\n"
     "  --verbose prints every value as trace does (--full: every row of it), --out FILE.json writes them as one\n"
     "  JSON object."},
    {"preset", cmd_preset, "preset list | preset show NAME | preset save NAME ARGS... | preset delete NAME | preset restore [NAME]",
     "Presets are files of `new`'s arguments, one per line ('#' lines are comments: what the preset is for and\n"
     "  why each choice), in the presets folder next to client.conf (presets/NAME.preset); `new --preset NAME\n"
     "  [more options]` builds one. The program ships six (mnist-mlp, mnist-cnn, cifar10-cnn, names-lstm,\n"
     "  char-gpt, arabic-gpt), copied into the folder the first time a preset is needed; from then on the folder\n"
     "  is yours: edit, delete or add presets. A shipped preset you did not edit follows a newer program (one\n"
     "  line says so); an edited one is kept, and `preset show`, `preset list` and `new --preset` say when the\n"
     "  program ships another version. `preset save NAME ARGS...` writes one (e.g. `preset save tiny 2 8:relu 1\n"
     "  --loss bce`); `preset restore [NAME]` writes the shipped ones (or one) again, replacing yours."},
    {"generate", cmd_generate,
     "generate [TEXT | --file FILE] [--image FILE [--resize]] [--length N] [--temperature X] [--end TEXT] [--stop TEXT ...] [--top-k K] [--top-p P] [--repetition-penalty R] [--seed N] [--count N] [--data FILE] [--new-only] [--context N] [--no-cache] [--continuation] [--escape] [--out FILE] [--run CMD]",
     "Continue TEXT (generate \"hello\"; --file FILE: the text of a file). The model stores its length,\n"
     "  temperature and end (new --length N --temperature X --end TEXT, or `set length N`, `set temperature X`,\n"
     "  `set end TEXT`); --length, --temperature and --end here apply to this run only. There is no default\n"
     "  length: without one, generate says so. The temperature is 0.7 unless the model has one; generation\n"
     "  stops when the model writes its end text, which is not printed (--end \"\" for none this run).\n"
     "  Line-per-item models (names) print --count distinct items\n"
     "  (default 10), each ended by the end-of-item token; items that occur in the training data are\n"
     "  marked and --new-only skips them (the model stores its training file's path and a hash of each\n"
     "  item; --data FILE checks another list).\n"
     "  --temperature < 1 is safer/more repetitive, > 1 wilder; --top-k K samples among the K most\n"
     "  likely characters only. Each run differs; --seed N gives the same text again (--verbose prints the seed).\n"
     "  Transformers use a KV cache (one new position per step); past the context window (said at the start)\n"
     "  the newest half is kept and re-encoded. Ctrl-C stops the generation and comes back to the shell.\n"
     "  --context N uses a smaller window; --no-cache recomputes the whole window\n"
     "  at every step (same text, slower: the reference the cache is tested against).\n"
     "  Models with a BPE tokenizer count --length in tokens (--end \"<|endoftext|>\" ends at that token);\n"
     "  --stop TEXT ends the output where TEXT appears too (\\n for a newline; repeatable: the first of\n"
     "  them ends it, and none is printed). --top-p P samples among the most likely tokens whose probabilities add up to P\n"
     "  (nucleus; after --top-k); --repetition-penalty R (> 1) makes tokens already in the text less likely.\n"
     "  One running text is printed as it is generated (also from a server with generate-stream);\n"
     "  --continuation prints the generated text only, --file FILE takes a text with newlines (or write\n"
     "  them in TEXT: \\n is a newline and \\\\ a backslash, as in every option that takes text: --text,\n"
     "  --stop, --end, --say); --escape prints the text on one line, a newline as \\n, ready for the next generate.\n"
     "  In the shell the model stays loaded and a Transformer's cache is kept between generates: a text\n"
     "  that extends the previous one (text and output) encodes only its new part (a chat's history).\n"
     "  A program driving the shell: `neuromz --marker TEXT` prints TEXT after each command.\n"
     "  --out FILE writes each result to FILE, not the screen (--continuation: what follows the prime);\n"
     "  --count N above 1 needs {n} in FILE, the result's number (--out data/table-{n}.txt). --run CMD runs\n"
     "  CMD after each result through this machine's shell, also for a server's model ({out}: its file, {n},\n"
     "  put in as written: quote it for paths with spaces, --run 'type \"{out}\"'); a failing CMD is reported\n"
     "  and the next result goes on. Neither is stored in the model or a setting.\n"
     "  An image model (`help new join`): --image FILE (a PNG) writes the text about it, from TEXT if given\n"
     "  (generate --image cat.png \"What color is the cat?\"), and stops at the text's end (not printed);\n"
     "  --resize: an image of another size is fitted (`help new join`).\n"
     "  An image output (C:out): generate --image IN.png --out OUT.png [--resize] writes the image it gives.\n"
     "  A diffusion model: generate \"TEXT\" --out img.png [--steps 50] [--guidance 3] [--seed N] [--count N]\n"
     "  (`help new diffusion`)."},
    {"chat", cmd_chat, "chat [--say TEXT ...] [--length N] [--temperature X] [--top-k K] [--seed S]",
     "A conversation with a text model (characters or BPE tokens) in the format it was trained on, stored with\n"
     "  the model: set chat-user \"User said:\\n\" chat-agent \"Agent said:\\n\" (or new ... --chat-user TEXT\n"
     "  --chat-agent TEXT); without both, chat says how to set them. Each line you type is a turn: chat writes\n"
     "  the history as user prefix + line + newline + agent prefix, and the model answers with its length and\n"
     "  temperature until its end text, the next user prefix, or the length (--length N; without one, chat\n"
     "  says so). The turns are printed as the model reads them. The history keeps the newest turns that fit\n"
     "  the context window. The answer is printed as it is generated; the model's attention cache is kept\n"
     "  between turns, so a turn encodes only its new text (on a server too: a chat session there, ended with\n"
     "  the chat). --say TEXT (repeatable) plays scripted turns instead of reading them; /reset starts over,\n"
     "  /quit ends. Defaults: the model's temperature (0.7 when it has none), top-k 40.\n"
     "  The agent prefix ends without a space: chat-agent \"Assistant:\", not \"Assistant: \". A BPE model\n"
     "  such as GPT-2 begins a word's token with its space; after a prompt ending in one its answers\n"
     "  degenerate (in other frameworks too). The model writes the space itself."},
    {"compare", cmd_compare, "compare MODEL.nmz [MODEL.nmz ...] (--text TEXT | --data FILE [--from K] [--chars N]) [--layer N] [--full]",
     "Gradient survival side by side: for each trained text model (e.g. an rnn, an lstm and a gru\n"
     "  trained on the same data), how much of the LAST character's loss gradient reaches the step k\n"
     "  characters back - along h, along an LSTM's cell state c, and the product of the forget (LSTM)\n"
     "  or update (GRU) gates. With --data the text is --chars characters (default 65) from offset --from.\n"
     "  Transformers are compared at the input of their first block: attention reaches every earlier\n"
     "  position directly (the text must fit the context window). Against a server the models are its models'\n"
     "  names (`compare a b --text \"...\"`)."},
    {"gradcheck", cmd_gradcheck, "gradcheck (X1 ... Xn --target T... | --sample N [--data SPEC] | --text TEXT)",
     "Compare every backprop gradient with a numerical derivative (L(w+e)-L(w-e))/2e."},
    {"pack", cmd_pack, "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto|digits]",
     "Convert a CSV file to .nmzd (binary float32 with the shape and column names; the layout is in the\n"
     "  library's docs/FORMATS.md): read in a fraction of the time, smaller than long decimals, and uploaded as it\n"
     "  is in remote mode. A column of labels keeps its class names. The header is decided as `train`\n"
     "  decides it unless --header/--no-header. Default output: FILE.nmzd beside FILE.csv.\n"
     "  --f64-columns SPEC keeps those columns as float64 (names, indices or ranges, as --inputs), and\n"
     "  --f64-columns auto every column float32 cannot hold exactly (prices such as 2650.123): windows are\n"
     "  then scaled from the exact values, as from the CSV. Such a file is .nmzd version 2, which NeuroMZ\n"
     "  before 2.0.0's float64 columns (and a server without capability nmzd-f64) refuses. --f64-columns digits\n"
     "  keeps float64 only for columns written with more than 7 significant digits (smaller, but windows of\n"
     "  differences of 7-digit prices then differ a little from the CSV's); --verbose says why for each column."},
    {"save", cmd_save, "save [FILE] [--no-optimizer]",
     "Save (portable .nmz). Optimizer state is included so training can resume; --no-optimizer omits it.\n"
     "  On a server, save downloads the model to FILE (default NAME.nmz): the one command that brings a\n"
     "  server's model here, to send it to someone or to move it to another server (`load FILE` there).\n"
     "  Every other command computes on the server and sends back only its result."},
    {"load", cmd_load, "load FILE", "Load a .nmz model (format 2 or 3)."},
    {"import", cmd_import, "import FILE|DIR [--name NAME] [--overwrite]",
     "Import a model made elsewhere: a checkpoint's directory or its weights file. The format is detected\n"
     "  (safetensors, GGUF, PyTorch .bin, ONNX; Keras files are refused, saying why). A quantised GGUF file\n"
     "  (Q4_0 ... Q8_0, Q2_K ... Q8_K, IQ4_NL, IQ4_XS) is dequantised to float32, and import says so;\n"
     "  the architecture is read from config.json beside the weights, or from the GGUF file; the model\n"
     "  gets the same arithmetic and its tokenizer. A .bin is read without running any of its code.\n"
     "  Then generate, chat, train, save. --verbose shows the format, the settings and each step.\n"
     "  On a server: the files the import reads (the weights, config.json, the tokenizer's files) are sent,\n"
     "  resuming after a lost connection and skipping what the server holds, and imported there into model\n"
     "  NAME (--name; default the folder's or file's name; --overwrite replaces one): the same model."},
    {"set", cmd_set, "set NAME VALUE [NAME VALUE ...]",
     "Change a setting stored with the model (save to keep it; on a server, in place). Every setting is a word\n"
     "  and its value:\n"
     "  training     optimizer sgd|adam|adamw, lr X, schedule constant|step|cosine|warmup-cosine|steps, batch N,\n"
     "               epochs N, loss mse|ce|huber|bce|...|SPEC (heads: mse:0-1,bce:2), and momentum, beta1, beta2,\n"
     "               eps, weight-decay, decay-all on|off, warmup N|P%, step-size N, gamma X, min-lr X|P%,\n"
     "               lr-steps 1e-3x3,3e-4, target-loss X, shuffle on|off, val F, patience N, clip X, seq-len N,\n"
     "               carry on|off. `show` lists the main ones (--full: all). `train ... --lr X` and the other\n"
     "               options of train change one run only.\n"
     "  generation   length N|none, temperature X|none, end TEXT (a text model; generate and chat use them)\n"
     "  chat         chat-user TEXT, chat-agent TEXT: chat's turn format (\\n is a newline; \"\" removes one)\n"
     "  normalize    none|minmax|zscore (refitted at the next train)\n"
     "  device       auto|cpu|cuda: where this session's networks compute from now on (no network needed;\n"
     "               not stored in the model; on a server, the device asked of it)\n"
     "  e.g. set lr 0.005 batch 16, set temperature 0.5 end \"_done_\"."},
    {"reinit", cmd_reinit, "reinit [SEED]", "Start over with new random weights (without SEED, a random seed; printed, so the weights can be made again)."},
    {"clear", cmd_clear, "clear", "Unload the current network."},
    {"help", cmd_help, "help [COMMAND]  |  help new TYPE", "Show help: the commands, one in full, or new's layers and options for a type of\n  network (numbers, image, series, text, join, diffusion)."},
    {"version", cmd_version, "version [--full]", "The program's version; --full: the builds of the program, library and protocol."},
    {"options", cmd_options, "options", "The global options (-m, -o, --json, --verbose, --profile, ...); the same as `help options`."},
    {"quit", cmd_quit, "quit", "Leave the shell (also: exit, Ctrl-D)."},
    {"!", cmd_shell_escape, "! COMMAND",
     "In the shell: run COMMAND through the system's shell (sh; cmd.exe on Windows) on this machine, also\n"
     "  when the model is on a server (never there), with the line as typed after the !. Its output shows as\n"
     "  it comes (--json: on standard error), then its exit code when it is not 0, which counts as a failed\n"
     "  command for a piped script's exit status. E.g. `! ls data`, `! python3 scripts/convert.py out.txt`."},
    {"exit", cmd_quit, "exit", NULL},
};

/* the server's own commands (cmd_server.c), for `help TOPIC` */
static const struct {
    const char *name, *usage, *help;
} k_server_help[] = {
    {"quoting", "\"words\" 'words' \\\" \\' \\# (in neuromz's shell)",
     "How neuromz's shell splits a line into words (the system's shell has its own rules for the command line).\n"
     "  Spaces separate words; \"double quotes\" and 'single quotes' group them (\"two words\" is one word).\n"
     "  In double quotes \\\" is a double quote; in single quotes everything is as written up to the next '.\n"
     "  Outside quotes \\\" \\' \\# and a backslash before a space are that character. # outside quotes starts\n"
     "  a comment. Every other backslash goes to the command as written: a text's \\n (a newline) and \\\\ (a\n"
     "  backslash) are the command's own escapes (generate, --text, --stop, --end, --say). The same on a server."},
    {"status", "status [MODEL]",
     "A model's jobs on the server, oldest first: each training stage's dataset and state, the progress of\n"
     "  the one running with the time left at its pace so far, and what the waiting ones wait for; a --sample's\n"
     "  newest text; a job resumed after a restart. Stages are a plan (`help plans`) or several `train ...\n"
     "  --detach`. Training always updates the model it trains, as a new version (save only places a new model:\n"
     "  `train --as NAME`). Each stage saves a read-only version, MODEL@stage1, MODEL@stage2 ...: test, predict,\n"
     "  show and save take NAME@VERSION while the next stage trains; `models delete NAME@VERSION` removes one,\n"
     "  `models delete --latest MODEL` goes back to the newest version."},
    {"plans", "train DATA... --stages | train BIG-FILE | train FOLDER [--no-split]",
     "A plan trains a model in stages on a server, each a job from the weights the one before left, as one\n"
     "  batch. `train A B C --stages`: a stage per file. Data larger than the server's limits (jobs.split_mb,\n"
     "  10 MiB, and jobs.split_rows, 10 000 CSV rows) is cut by the server into parts (text at line ends, CSV\n"
     "  rows with the header in each: datasets NAME.p01 ...) and trained as such a chain; a folder is its files.\n"
     "  --no-split trains the data as it is, in one job. The plan is summed up when queued: its stages, how the\n"
     "  data was cut, the validation (a --val-file is every stage's). The stages share one learning-rate\n"
     "  schedule: the warmup once at the start, the decay over all of them to the end of the last (--lr,\n"
     "  --min-lr, --warmup are the plan's). Each stage saves MODEL@stageN, N counting on from the model's last\n"
     "  (a second plan goes on at stage61 after stage60); `--label a,b,c` names them, one --label the last one.\n"
     "  A job running when the server stops goes on from its checkpoint (`--checkpoint-every`) when it\n"
     "  starts again, and the rest of the plan follows; `jobs show` says where it went on."},
    {"jobs", "jobs list [--state S] [--queue-batch B] [--tag T] [--all-projects] [--limit N] | jobs show ID [--follow] | jobs wait ID|MODEL... | jobs cancel|retry|delete ID... | jobs prune [--older-than AGE] [--model M] [--tag T] [--state S] [--dry-run] | jobs output ID [--out FILE] | jobs queue | jobs pause|resume ID | jobs move ID --first|--before ID2",
     "The jobs on the server (remote mode): training, predict (`predict --data`, `test --out`) and importance\n"
     "  jobs. A job command takes --tag T (repeatable, up to 4) and `jobs list --tag T` lists those; `jobs show\n"
     "  ID --follow` is `jobs wait ID`.\n"
     "  The queue: `jobs queue` lists the waiting jobs in the order they start; `jobs pause ID` holds a\n"
     "  waiting job back (it keeps its place, and its model's later jobs wait for it) until `jobs resume ID`;\n"
     "  `jobs move ID --first` or `--before ID2` changes its place. A running job is stopped with `jobs cancel`.\n"
     "  A 2.3 server pauses a stage of a plan itself when it fails or does not fit in memory, so the later\n"
     "  stages wait (`jobs show ID` gives why): `jobs resume ID` runs it again (from its last checkpoint),\n"
     "  `jobs cancel ID` cancels it and the stages after it.\n"
     "  cancel, retry and delete act on every ID given in turn (a job already cancelled counts as cancelled).\n"
     "  `list` shows the newest first, one line each: type, state, progress (45%, 1m 20s left; after j7:\n"
     "  the earlier job on its model; done in 2m 0s), model, dataset; the count is of the jobs\n"
     "  --state/--queue-batch let through. A job is queued, then preparing (reading\n"
     "  the model and the data, with the time so far), then running, then succeeded, failed or cancelled.\n"
     "  `show ID`: its record, the setup time and the result (a running importance job: the groups finished\n"
     "  so far, each with its loss increase and interval). `wait ID...`: follows each job to its end (on a\n"
     "  terminal with its progress line, updated in place: a training job's epoch, loss and time, a predict\n"
     "  job's rows, an importance job's passes; while it waits, why) and prints its outcome as the command that\n"
     "  made it would (a training summary, a predict job's rows, an importance ranking). `wait MODEL`: the model's\n"
     "  plan in one live line (stage 6/87, its progress and loss, the time left for it and the plan), a line a\n"
     "  stage as it ends. The exit status is 0\n"
     "  only when every job succeeded. `output ID [--out FILE]`: a predict job's rows (CSV, %.9g); an\n"
     "  importance job's ranking (running or cancelled: of the groups finished). `cancel`\n"
     "  stops queued or running jobs, every one given (the exit status is 0 only when each was), `retry` runs\n"
     "  a failed, cancelled or interrupted one again, `delete` forgets finished jobs (a running one is refused:\n"
     "  cancel it first). `prune` deletes now the finished jobs (succeeded, failed, cancelled) that\n"
     "  keep_finished_hours would delete later, and the batches they leave empty; --older-than 3d (s, m, h, d)\n"
     "  keeps the newer ones, --model M, --tag T and --state S choose, and --dry-run only lists them.\n"
     "  Queued, running and interrupted jobs are never pruned.\n"
     "  A project's trainers act on their own jobs, its owners on every job; readers only look.\n"
     "  Submitting without waiting: `train ... --detach` (also test, predict --data, show importance) prints\n"
     "  the job id and returns once the server has started the job, not its work (at once when it waits for\n"
     "  something the server names, such as a job ahead on its model); a job that fails while it prepares is\n"
     "  reported then with its reason, and the command fails. --json gives it as \"job\"."},
    {"datasets", "datasets list | datasets upload FILE... [--format csv|nmzd|text] | datasets derive NEW --from OLD --columns-file FILE | datasets delete NAME...",
     "The datasets on the server (remote mode). `upload` sends files without starting a job: a glob\n"
     "  ('m*.csv') or @LIST works, each dataset is named after its file and its SHA-256 (printed, and in\n"
     "  --json as \"datasets\": [{\"file\", \"name\"}]), and a file the server already has is not sent again\n"
     "  (the program remembers each file's hash; an upload cut off resumes where the server is); with an\n"
     "  image model (-m NAME) a CSV of images goes with the images the server lacks. Job\n"
     "  commands take those names where they take a file: `train NAME`, `test NAME`, `predict --data NAME`,\n"
     "  `show importance --data NAME`, `--val-file NAME` (a local file of the same name wins). `list` shows\n"
     "  them, `delete` removes them (refused while a job reads one). `derive NEW --from OLD --columns-file\n"
     "  FILE` makes a new dataset on the server: OLD (a CSV with a header) with each column of FILE (a CSV\n"
     "  with a header, the same number of rows) replacing the column of its name or added at the end; OLD\n"
     "  is not changed (--targets-file FILE is the same option)."},
    {"batch", "batch create [LABEL] [--jobs N] | batch list [--limit N] | batch show|cancel|delete B...",
     "Batches group jobs on the server (one per file of a study, say) and add up their progress. `create`\n"
     "  makes one and prints its id (--jobs N: the jobs it will have; when they do not all fit in the queue\n"
     "  and its held places, the batch is refused whole, saying how many fit); `train ... --queue-batch B`\n"
     "  (also test, predict --data, show importance) puts a job into it; `list` and `show progress-status` show each batch's jobs and mini-batches; `show B`\n"
     "  lists its jobs; `cancel B` stops its queued and running jobs; `delete B` forgets a finished batch and\n"
     "  its jobs; show, cancel and delete take several batches, each in turn. (--batch N is something else:\n"
     "  the mini-batch size of training.)"},
    {"models", "models list | models copy SRC DST [--overwrite] | models grow [NAME] --add N [--as NEW] | models rename OLD NEW | models delete [--latest] NAME...",
     "The models on the server (remote mode), in the current project: `list` shows each one's version,\n"
     "  size, owner and storage (server, or client: kept until downloaded, then by retention). `delete NAME`\n"
     "  removes the model and its saved versions (NAME@stage1, NAME@checkpoint ...); `delete NAME@LABEL` one\n"
     "  version; `delete --latest NAME` only the current model, which then continues from its newest version\n"
     "  (that version's weights, trainable again; the version stays; with no version left the model goes).\n"
     "  Each is refused while a job uses what it would delete. `rename OLD NEW` gives a model and its saved\n"
     "  versions the new name (OLD@stage1 becomes NEW@stage1) and keeps them in the server's store (a client\n"
     "  model becomes a named server model); refused while a job uses them or when NEW is taken. `copy SRC DST`\n"
     "  makes DST a new, trainable model from SRC, a model or a version (NAME@stage15); locally SRC and DST\n"
     "  are files. `grow NAME --add N` adds N Transformer blocks after the last, made as it is, each passing\n"
     "  its input through: the outputs stay the same and training goes on from where it was (the old weights\n"
     "  keep their optimizer state); a new version, or with --as NEW a new model. Locally NAME is a file (-m).\n"
     "  Use one with -m NAME or `load NAME`; `save FILE` downloads it (the only command that does: `show`\n"
     "  describes it without the weights)."},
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
    {"user", "user create NAME [--admin] [--password-stdin | --no-password] | user list | user show [NAME] | user delete NAME | user passwd [NAME] [--password-stdin] | user quota NAME [MB|unlimited|inherit]",
     "The server's users (users mode; an admin, except `passwd` of yourself and `show` of yourself).\n"
     "  `create` asks for a password twice on a terminal (--password-stdin: one line of standard input;\n"
     "  --no-password: none yet, only API tokens); --admin makes an administrator. `passwd` changes a\n"
     "  password (yours, or NAME's as an admin). Passwords never go into client.conf: a profile names the\n"
     "  user and password_env or password_command. `quota NAME MB` sets a user's storage quota (an admin;\n"
     "  `inherit`: the server's quota_per_user_mb again); `quota NAME` shows their storage (`show storage`)."},
    {"token", "token create NAME [--scope read|train|admin] [--expires-hours H] [--user U] | token list [--all] | token delete NAME",
     "API tokens for scripts (users mode): `create` prints a token once (the server keeps only its hash),\n"
     "  with your rights or fewer (--scope), valid for H hours (--expires-hours) or until deleted; an admin\n"
     "  makes one for another user with --user. A profile uses it as `token =`. `list` (--all: every user's,\n"
     "  an admin) shows names, scopes and expiry, never the tokens; `delete` revokes one."},
    {"quota", "quota show | quota set MB|unlimited|inherit [--user U | --project P]",
     "The storage quota, in MiB, at a level: the system (an admin, --system), a user (--user U) or a\n"
     "  project (--project P). It is the only limit on what is stored, and everything counts: models\n"
     "  with every version, datasets, jobs, unfinished uploads and the files kept for an import (`show\n"
     "  storage` lists them by kind); unlimited: the server's disk is the limit. A transfer that does not\n"
     "  fit is refused before it starts. A lower level may only tighten the level above; inherit removes\n"
     "  its own value. `show` prints the effective values and where each comes from."},
    {"retention", "retention show | retention set datasets|models|client-models POLICY|inherit [--user U | --project P]",
     "When the server deletes data by itself. POLICY is keep, or any of these, comma-separated, each of\n"
     "  which deletes: delete_after_training (datasets), downloaded (models), ttl:HOURS (unused that long),\n"
     "  e.g. downloaded,ttl:12. A lower level keeps every condition of the level above (a ttl as short or\n"
     "  shorter): a refused setting says why. `show` gives the effective policies and their sources."},
    {"settings", "settings show [--user U | --project P | --system] | settings set KEY VALUE|inherit [--user U | --project P | --system]",
     "Every setting at a level, effective values and their sources: quota_mb, max_concurrent_jobs,\n"
     "  max_queued_jobs, max_epochs, gpu_minutes_per_day, max_keep_alive_minutes and the\n"
     "  three retentions (`help quota`, `help retention`). The system level is an admin's; a lower level\n"
     "  may only tighten the one above."},
    {"release", "release",
     "An admin's: the server gives its GPU memory back now (the cached models' device copies, then the\n"
     "  CUDA context), as it does by itself after its idle minutes; the next GPU request starts it again.\n"
     "  It prints what was freed. `show device` then says the GPU was released and why."},
};

static int g_help_failed; /* `help NAME` of no command */

/* `help new TYPE`: a type's layers and options, then the options of every type */
static const struct {
    const char *name, *usage, *help;
} k_new_help[] = {
    {"numbers", "new SIZE LAYER... [options]",
     "A network on rows of numbers: SIZE inputs, then dense layers, the last one the output.\n"
     "    new 2 4 1                  quick mode: defaults chosen (--explain says why, one line per choice)\n"
     "    new 4 16:relu 3:softmax --loss ce\n"
     "  Every layer is one argument, NUMBER:type:option=value (only options have defaults):\n"
     "    N[:ACT][:INIT]             a dense layer of N units, e.g. 64:relu, 10:softmax, 4:tanh:xavier\n"
     "    W:bn[:momentum=M][:eps=E]  batch normalisation of the width W it receives\n"
     "    W:dropout:rate=R           zeroes the fraction R during training, e.g. 64:dropout:rate=0.25\n"
     "    res( LAYER ... )           y = x + f(x), f the layers in order (the last one linear by default;\n"
     "                               in a shell, quote it: 'res( ... )')\n"
     "  bn, dropout and res keep the width they receive (checked).\n"
     "  activations: linear sigmoid tanh relu leaky_relu[=ALPHA] softmax gelu gelu_tanh; inits: auto xavier he\n"
     "  Preset: mnist-mlp (new --preset NAME; `help preset`)"},
    {"image", "new CxHxW|HxW LAYER... [options]",
     "A network on images: CxHxW (channels x height x width, 3x32x32) or HxW (one channel, 28x28).\n"
     "    new 28x28 8:conv:k=3 8:pool:k=2 10\n"
     "    new 3x32x32 16:conv:k=3:relu 16:bn 16:pool:k=2 10:softmax\n"
     "    new 3x64x64 'res( 64:conv:k=3 64:conv:k=3 64:conv:k=3 3:conv:k=3 )' 3:out   an image out (denoising)\n"
     "    new 3x32x32 256:patch:k=16 256 256 10:softmax   squares, Transformer blocks\n"
     "  Every layer is one argument, NUMBER:type:option=value (only options have defaults):\n"
     "    F:conv:k=K[:stride=S][:pad=P|same][:ACT][:INIT]   F filters, K = 3 or 3x5, e.g. 8:conv:k=3:relu;\n"
     "                 pad=same by default for stride 1 and an odd K x K (zeros around: the size kept), pad=0 none\n"
     "    C:pool:k=K[:stride=S][:avg|:max]   pooling (max by default), K = 2 or 2x1; C = the channels in\n"
     "    W:bn, W:dropout:rate=R, res( LAYER ... )   as for numbers (`help new numbers`), W the channels\n"
     "    N[:ACT][:INIT]             dense layers last, the last one the output; a flatten comes before them\n"
     "    D:patch:k=K[:pos=...][:ACT]   first: KxK squares (H, W multiples of K), each to D numbers with a\n"
     "                 learned position; then blocks of D as in series (`help new series`); D:attn=full:\n"
     "                 each square sees every square (the default, causal: only the squares before it).\n"
     "                 Before the output, the mean over the squares (or D:mean|D:last, then dense layers)\n"
     "    C:out        last: the image the layer before gives, C its channels (no weights); loss l1, the mean\n"
     "                 |error| of its pixels 0..1. Data: a CSV with an image column; train and test add noise to\n"
     "                 the inputs (--noise N, sigma on 0..255: the clean image the target; PSNR in dB reported);\n"
     "                 generate --image IN.png --out OUT.png\n"
     "  activations: linear sigmoid tanh relu leaky_relu[=ALPHA] softmax gelu gelu_tanh; inits: auto xavier he\n"
     "  Presets: mnist-cnn cifar10-cnn (new --preset NAME; `help preset`)"},
    {"series", "new STEPSxFEATURES [W:proj] LAYER... W:last|W:mean HEAD... [options]",
     "A network on time series: STEPS steps of FEATURES numbers each, every layer written.\n"
     "    new 12x5 32:proj 32 32:last 1\n"
     "    new 64x4 32:lstm 32:last 16:relu 1:linear\n"
     "    32:proj      optional, first: each step's features become 32 numbers, the model's width, with\n"
     "                 their position [:pos=learned (the default with blocks) | :pos=sin | :pos=none] [:ACT]\n"
     "    32           a Transformer block (needs N:proj before it); its heads as in text models (`help new\n"
     "                 text`); :ff=F, gelu; :relu :gelu_tanh :dropout=R :attn=MODE\n"
     "    32:lstm      a recurrent layer (32:rnn, 32:lstm[:forget_bias=F], 32:gru): reads the features\n"
     "                 directly, no proj needed; res( LAYER ... ) takes blocks and recurrent layers\n"
     "    32:last      the last step (32:mean: the mean over the steps); the number = the width it receives\n"
     "    HEAD         then dense layers, as for numbers, e.g. 16:relu 1:linear"},
    {"text", "new text LENGTH WIDTH:embed LAYER... SIZE:out [options]",
     "A network on text (characters or BPE tokens), every layer written.\n"
     "    new text 320 64:embed 64 96:out\n"
     "    new text 320 64:embed 64 64 96:out --length 120 --end \"_agent_done_\"\n"
     "    320          the model's maximum text length (a Transformer's context; a recurrent model's\n"
     "                 training sequence)\n"
     "    64:embed     characters become 64 numbers, with their position: the model's width\n"
     "                 [:pos=learned (default) | :pos=sin] [:INIT]\n"
     "    64           a Transformer block (its own LayerNorms): one head per 64 of width; :heads=H, H heads\n"
     "                 of width/H; :head_dim=K, width/K heads of K; both: as written. :ff=F (4 x width),\n"
     "                 gelu; :relu :gelu_tanh :dropout=R; :attn=causal (the default: each position sees\n"
     "                 itself and those before it) | :attn=full (every position: no generate) | :attn=prefix\n"
     "                 (an image's squares see one another; with no image, causal)\n"
     "    64:lstm      a recurrent layer (64:rnn, 64:lstm[:forget_bias=F], 64:gru [:INIT]);\n"
     "                 64:dropout:rate=R between layers\n"
     "    96:out       the output: one score per character, the number = the vocabulary's size; the final\n"
     "                 LayerNorm, then embed's table read backwards (:untied: a table of its own; :nobias)\n"
     "  --vocab ascii (printable ASCII and newline, the default) | --vocab FILE (the characters of FILE)\n"
     "  --bpe N (a byte-level BPE of N tokens learned from --vocab FILE) | --tokenizer DIR|FILE.nmz\n"
     "  --length N, --temperature X (0.7), --end TEXT: stored with the model for generate (`set` changes them)\n"
     "  --chat-user TEXT, --chat-agent TEXT: chat's turn format, stored with the model (e.g. \"User said:\\n\")\n"
     "  --items/--no-items, --strip-diacritics (Arabic tashkeel + tatweel), --unify-alef (أ إ آ -> ا)\n"
     "  Transformer defaults: AdamW (weight decay 0.1 on matrices), warm-up 5% then cosine to 10%, clip 1\n"
     "  Presets: names-lstm char-gpt arabic-gpt (new --preset NAME; `help preset`)"},
    {"join", "new join( image CxHxW D:patch:k=K LAYER... + text LENGTH D:embed ) LAYER... SIZE:out [options]",
     "Text about an image (a caption, an answer): the image's squares, then the text, in one sequence.\n"
     "    new 'join( image 3x64x64 512:patch:k=8 512:attn=full + text 1024 512:embed )' 512:attn=prefix 96:out\n"
     "    image CxHxW  channels x height x width (1x...: grey); then D:patch:k=K and blocks of the image\n"
     "                 alone (`help new image`); it gets learned positions\n"
     "    text LEN     the longest text (with its start and end), then D:embed (`help new text`)\n"
     "    + )          the branches in order: the image's squares come first and are the prefix\n"
     "    after )      blocks reading both (write :attn=prefix: the text sees every square; the default stays\n"
     "                 causal), then SIZE:out: the text's next character. Every branch ends at the same width.\n"
     "  Data: a CSV with columns image (a PNG's path, from the CSV's folder, or absolute) and text; each text\n"
     "  starts and ends with a newline (<|endoftext|> with --bpe), the loss is on the text alone. An image of\n"
     "  another size is refused; with --resize (train, test, generate) it is scaled to fit, its aspect kept, the\n"
     "  rest its edge colour. generate --image FILE [TEXT] writes the text about FILE and stops at its end.\n"
     "  In a shell, quote the join (its parentheses); in neuromz's own shell, as you like."},
    {"diffusion", "new join( text LENGTH D:embed + image CxHxW D:patch:k=K ) LAYER... C:unpatch:k=K C:out --diffusion",
     "Text to image: the model learns to remove noise from an image, given its text.\n"
     "    new 'join( text 40 256:embed + image 3x32x32 256:patch:k=4 )' 256:attn=full 256:attn=full 3:unpatch:k=4 3:out --diffusion\n"
     "    join( ... )  the text and the image, in either order (`help new join`); --diffusion adds the timestep\n"
     "    LAYER...     blocks D:attn=full: every position sees the text, the image and the timestep\n"
     "    C:unpatch:k=K  the image's positions laid out as the image (K and C as the image's; the others dropped)\n"
     "    C:out        the image: the noise the model predicts (loss mse; --loss l1 too)\n"
     "  --diffusion stores 1000 steps, the cosine schedule and a 10% share of rows trained with an empty text.\n"
     "  Data: a CSV with columns text and image; each use of a row adds noise of a random step (--seed picks it;\n"
     "  test and the validation: the same noise each time) and the loss is the mse of the predicted noise.\n"
     "  generate \"TEXT\" --out img.png [--steps 50] [--guidance 3] [--seed N] [--count N, {n} in --out]: DDIM\n"
     "  from noise; --guidance G: empty + G*(text - empty) each step, 1 = the text's pass alone."},
};

static const char k_new_options_help[] =
    "  Options of every type:\n"
    "    --seed N (without it, new random weights each time)   --explain: one line per choice, with why\n"
    "    --name NAME [--overwrite]: locally written to NAME.nmz, on a server a model of its store (-o FILE: a file)\n"
    "    --loss mse|ce|huber[:delta=D]|gauss|bce|heads (e.g. mse:0-1,bce:2)|l1 (an image output's: l1 or mse)\n"
    "    --diffusion: a text-to-image model (`help new diffusion`)\n"
    "    --normalize none|minmax|zscore\n"
    "    --optimizer sgd|adam|adamw --lr X --momentum X --beta1 X --beta2 X --eps X\n"
    "    --weight-decay X --decay-all --warmup N (batches) | P% (of the run's updates)\n"
    "    --schedule constant|step|cosine|warmup-cosine --step-size N --gamma X --min-lr X | P%\n"
    "    --batch N --epochs N --target-loss X --no-shuffle --device auto|cpu|cuda\n"
    "    --preset NAME: a preset's arguments, then the ones after it (`help preset`)\n";

/* `help`: the commands by group, one line each; `help COMMAND`: its usage and details */
static const struct {
    const char *group, *name, *summary;
} k_index[] = {
    {"Models", "new", "create a network (new 2 4 1, new --preset mnist-cnn)"},
    {"Models", "load", "load a model file (on a server: upload it, or name a model there)"},
    {"Models", "save", "save the model to a file (on a server: download it)"},
    {"Models", "import", "import a model made elsewhere (a checkpoint's directory or weights file)"},
    {"Models", "show", "describe the model; its weights, filters, vocabulary, device, importance"},
    {"Models", "set", "change the training settings or the device"},
    {"Models", "reinit", "start again from new random weights"},
    {"Models", "clear", "unload the model"},
    {"Models", "preset", "presets: files of new's arguments (list, show, save, delete, restore)"},
    {"Training", "train", "train on data files"},
    {"Training", "test", "loss and accuracy on a dataset"},
    {"Training", "predict", "the outputs for one sample, or for every row of a file"},
    {"Training", "pack", "convert a CSV file to binary .nmzd"},
    {"Inside a model", "trace", "one sample forward and backward, every value with its formula"},
    {"Inside a model", "step", "like trace, and the update is applied"},
    {"Inside a model", "gradcheck", "backpropagation against numerical gradients"},
    {"Inside a model", "compare", "how far the gradient reaches back, model by model"},
    {"Text", "generate", "sample text from a text model"},
    {"Text", "chat", "a conversation with a text model, in its own turn format"},
    {"Server", "status", "a model's training stages: done, running (time left), waiting"},
    {"Server", "plans", "training in stages: --stages, data cut to the server's limits, one schedule"},
    {"Server", "jobs", "the server's jobs: list, show, wait, output, cancel, retry, delete"},
    {"Server", "datasets", "datasets on the server: list, upload, delete"},
    {"Server", "models", "models on the server: list, copy, grow, rename, delete"},
    {"Server", "batch", "groups of jobs: create, list, show, cancel, delete"},
    {"Server", "project", "projects: create, list, show, delete, use"},
    {"Server", "grant", "give a user a role in a project (revoke takes it back)"},
    {"Server", "user", "accounts: create, list, show, delete, passwd"},
    {"Server", "token", "API tokens: create, list, delete"},
    {"Server", "quota", "storage limits (also retention, settings)"},
    {"Server", "show server", "the server: version, your role and storage, your limits"},
    {"Server", "release", "an admin's: the server gives its GPU memory back"},
    {"Other", "options", "the global options (-m, --json, --verbose, --profile, ...)"},
    {"Other", "version", "the program's version (--full: the builds)"},
    {"Other", "quit", "leave the shell (also exit, Ctrl-D)"},
    {"Other", "!", "! COMMAND in the shell: COMMAND through the system's shell, on this machine"},
    {"Other", "quoting", "the shell's quotes and backslashes"},
};

static const char k_options_help[] =
    "usage: neuromz [OPTIONS] [COMMAND ARGS...]   (without a command: the shell)\n"
    "Global options go anywhere on the command line; `--` ends them.\n"
    "  -m FILE|NAME      load a model before the command (on a server: upload FILE, or use model NAME)\n"
    "  -o FILE           save the model after the command\n"
    "  --json            one JSON object for the whole run on standard output (docs/JSON.md)\n"
    "  --jsonl           one JSON object per step, each on its own line as it ends (a stream)\n"
    "  --verbose         the details: what goes in, the settings, every epoch, where it ran\n"
    "  --full            every row and column of a view (show, trace, show device, show server, version)\n"
    "  --explain         the reasons, where a command teaches something (new: one line per choice)\n"
    "  --profile NAME    a profile of client.conf (a neuromz-server, or mode = local; `local` always works)\n"
    "  --host HOST[:PORT] --token TOKEN   a neuromz-server without a profile\n"
    "  --user NAME       a password login (password_command, password_env, $NEUROMZ_PASSWORD, or asked)\n"
    "  --project NAME    the project to act in on a server\n"
    "  --device auto|cpu|cuda   where networks compute (`show device`)\n"
    "  --cpu-kernels fast|reference   --gpu-driver native|cudnn   the CPU and GPU code\n"
    "  --keep-alive DURATION   a server keeps its GPU loaded this long after each request (30s, 10m, 2h)\n"
    "  --no-compress     send dataset files as they are (client.conf: compress, compress_level)\n"
    "  --ascii           plain ASCII formulas      --quiet   no provenance line, no progress line\n"
    "  --echo            a piped shell prints each line it reads\n"
    "  --marker TEXT     a piped shell prints TEXT after each command (for a program driving it)\n"
    "In the shell: `load FILE` for -m, `save FILE` for -o, `project use NAME` for --project, `set device D`.\n";

void cli_print_help(const char *topic, const char *sub) {
    size_t i;
    const char *group = "";
    if (sub) { /* help new TYPE: the only command with pages of its own */
        for (i = 0; topic && !strcmp(topic, "new") && i < sizeof k_new_help / sizeof k_new_help[0]; i++)
            if (!strcmp(k_new_help[i].name, sub)) {
                printf("usage: %s\n%s\n%s", k_new_help[i].usage, k_new_help[i].help, k_new_options_help);
                cli_json_str("command", topic);
                cli_json_str("type", sub);
                cli_json_str("usage", k_new_help[i].usage);
                cli_json_str("details", k_new_help[i].help);
                cli_json_str("options", k_new_options_help);
                return;
            }
        if (topic && !strcmp(topic, "new"))
            fprintf(stderr, "error: no help for new '%s'\nhint: the types are numbers, image, series, text, join, diffusion\n", sub);
        else
            fprintf(stderr, "error: no help for '%s %s'\nhint: `help %s`\n", topic, sub, topic);
        g_help_failed = 1;
        return;
    }
    if (topic && (!strcmp(topic, "options") || !strcmp(topic, "global"))) {
        fputs(k_options_help, stdout);
        return;
    }
    if (topic && !strcmp(topic, "exit")) topic = "quit"; /* the same command */
    if (topic) {
        for (i = 0; i < sizeof k_cmds / sizeof k_cmds[0]; i++)
            if (!strcmp(k_cmds[i].name, topic) && k_cmds[i].help) {
                printf("usage: %s\n%s\n", k_cmds[i].usage, k_cmds[i].help);
                cli_json_str("command", topic);
                cli_json_str("usage", k_cmds[i].usage);
                cli_json_str("details", k_cmds[i].help);
                return;
            }
        for (i = 0; i < sizeof k_server_help / sizeof k_server_help[0]; i++)
            if (!strcmp(k_server_help[i].name, topic)) {
                printf("usage: %s\n%s\n", k_server_help[i].usage, k_server_help[i].help);
                cli_json_str("command", topic);
                cli_json_str("usage", k_server_help[i].usage);
                cli_json_str("details", k_server_help[i].help);
                return;
            }
        fprintf(stderr, "error: no help for '%s'\nhint: `help` lists the commands\n", topic);
        g_help_failed = 1;
        return;
    }
    printf("NeuroMZ %s: `help COMMAND` for one in full, `help options` for the global options.\n", NMZ_CLI_VERSION);
    cli_json_begin_arr("commands");
    for (i = 0; i < sizeof k_index / sizeof k_index[0]; i++) {
        if (strcmp(group, k_index[i].group)) {
            group = k_index[i].group;
            printf("%s\n", group);
        }
        printf("  %-10s %s\n", k_index[i].name, k_index[i].summary);
        cli_json_begin_obj(NULL);
        cli_json_str("group", k_index[i].group);
        cli_json_str("name", k_index[i].name);
        cli_json_str("summary", k_index[i].summary);
        cli_json_end_obj();
    }
    cli_json_end_arr();
}

static int cmd_help(cli_state *st, int argc, char **argv) {
    (void)st;
    if (argc > 3) return fail("usage: help [COMMAND]  |  help new TYPE%s", NULL);
    g_help_failed = 0;
    cli_print_help(argc >= 2 ? argv[1] : NULL, argc == 3 ? argv[2] : NULL);
    return g_help_failed;
}

/* commands that compute select the device first (new and train do it
 * themselves, after their own --device; show for the views that compute) */
static int computes(const char *name) {
    static const char *const k[] = {"test", "predict", "trace", "step", "gradcheck", "generate", "chat", "compare"};
    size_t i;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strcmp(k[i], name)) return 1;
    return 0;
}

static int run_command(cli_state *st, int argc, char **argv);

/* one command: its flags (--verbose --full --explain), and with --json its step of the run's object */
int cli_run(cli_state *st, int argc, char **argv) {
    static int depth;
    char *out = NULL, *err = NULL;
    int rc, captured = 0, json = cli_json_enabled();
    if (argc < 1) return 0;
    if (depth > 0) return run_command(st, argc, argv);
    depth++;
    if (json) {
        cli_json_reset();
        captured = cli_capture_begin() == 0;
    }
    if (!st->oneshot && cli_shell_refuses(argc, argv)) { /* -m on a shell line */
        rc = 1;
    } else {
        cli_take_flags(&argc, argv);
        rc = argc < 1 ? 0 : run_command(st, argc, argv);
    }
    if (json) {
        static const char *const with_sub[] = {"show", "jobs", "models", "datasets", "batch", "project", "user",
                                                "token", "quota", "retention", "settings", NULL};
        char name[96];
        int k, sub = 0;
        for (k = 0; with_sub[k]; k++) sub |= !strcmp(argv[0], with_sub[k]);
        if (sub && argc > 1 && argv[1][0] != '-') /* the step names its view: "show weights", "models list" */
            snprintf(name, sizeof name, "%s %s", argv[0], argv[1]);
        else
            snprintf(name, sizeof name, "%s", argv[0]);
        if (captured) cli_capture_end(&out, &err);
        cli_json_step(name, rc, err);
        free(out);
        free(err);
    }
    depth--;
    return rc;
}

static int run_command(cli_state *st, int argc, char **argv) {
    size_t i;
    if (argc < 1) return 0;
    cli_unescape_text_options(argc, argv); /* \n and \\ in --text, --stop, --say, --end */
    cli_text_escape(0);                    /* generate --escape is the command's own */
    g_trace_no_weights = NULL;
    if (!strcmp(argv[0], "trace") || !strcmp(argv[0], "step")) { /* --no-weights: read here, for both modes */
        int k, w;
        for (k = w = 1; k < argc; k++) {
            if (!strcmp(argv[k], "--no-weights")) {
                g_trace_no_weights = st; /* its model when the file is written (a server's: fetched by then) */
                continue;
            }
            argv[w++] = argv[k];
        }
        argc = w;
    }
    if (!strcmp(argv[0], "test") && cli_test_numbers(argc, argv)) return 1; /* `test 1 1`: test takes a data file */
    if (st->remote.active) { /* the same commands on the server (remote.c) */
        int handled = 0, r = cli_remote_run(st, argc, argv, &handled);
        if (handled) return r;
    } else { /* the server's own commands (users, projects, jobs, ...) need a server */
        int handled = 0, r = cmd_server_local(st, argc, argv, &handled), k;
        if (handled) return r;
        for (k = 1; k < argc; k++) /* the job options: a local command runs to its end here */
            if (!strcmp(argv[k], "--detach") || !strncmp(argv[k], "--queue-batch", 13))
                return fail("%s is for jobs on a neuromz-server; in local mode a command runs here, to its end (use "
                            "--profile NAME with a host, or --host HOST)", argv[k]);
    }
    /* the generation session's cache is the net's state: any other command may use the net or change it */
    if (strcmp(argv[0], "generate")) cli_gen_session_drop(st);
    for (i = 0; i < sizeof k_cmds / sizeof k_cmds[0]; i++)
        if (!strcmp(k_cmds[i].name, argv[0])) {
            int rc, ref = !strcmp(argv[0], "trace") || !strcmp(argv[0], "step") || !strcmp(argv[0], "gradcheck") ||
                          !strcmp(argv[0], "compare");
            if (!st->remote.active && computes(argv[0]) && cli_device_apply(st)) return 1;
            /* the teaching views compute with the reference loops, whatever --cpu-kernels says */
            if (ref) nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE);
            rc = k_cmds[i].fn(st, argc, argv);
            if (ref) nmz_cpu_kernels_set_thread(-1);
            return rc;
        }
    fprintf(stderr, "error: unknown command '%s' (type `help`)\n", argv[0]);
    return 1;
}
