/* json.c — `--json`: ONE JSON object per run (docs/JSON.md).
 *
 * Every command runs as always, with its stdout and stderr captured
 * (platform.c); its fields make a step, and at the end of the run one line
 * is written to stdout:
 *   {"ok": true, "server": {"host", "profile"} | null, "model": {...} | null,
 *    "steps": [{"step": "load", ...}, {"step": "train", ...}],
 *    "error": {"message", "hint"?}   (only with "ok": false)}
 * A step has "step", "ok", the command's fields, "notes" (when there are
 * some) and, when it failed, "error". The printed text is not part of it:
 * the fields carry what it says. The fields have stable names and full
 * precision (floats %.9g, doubles %.17g: they read back bit for bit; NaN
 * and infinities are null). Remote commands fill the same fields as local
 * ones. --jsonl instead: each step on its own line as it ends (a stream: a
 * long shell script, a program driving the shell). */
#include "cli.h"

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

static int g_on; /* CLI_JSON_OFF, CLI_JSON_ONE, CLI_JSON_LINES */
static char *g_buf;      /* the command's fields: `"k": v, ...` */
static size_t g_len, g_cap;
static int g_depth_first[32]; /* 1 = nothing written yet at this depth */
static int g_depth;

int cli_json_enabled(void) { return g_on; }
void cli_json_enable(int on) { g_on = on; }

static void put(const char *s, size_t n) {
    if (g_len + n + 1 > g_cap) {
        size_t nc = g_cap ? g_cap * 2 : 4096;
        char *p;
        while (nc < g_len + n + 1) nc *= 2;
        if (!(p = realloc(g_buf, nc))) return;
        g_buf = p;
        g_cap = nc;
    }
    memcpy(g_buf + g_len, s, n);
    g_len += n;
    g_buf[g_len] = '\0';
}

static void puts_(const char *s) { put(s, strlen(s)); }

static void putf(const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n > 0) put(tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

/* a JSON string: UTF-8, control characters escaped. A byte that is not part of valid UTF-8 (a text cut inside a
 * character, as a byte-level BPE model can generate) becomes U+FFFD, so the output stays valid JSON */
static void put_str(const char *s) {
    uint32_t *cps = NULL;
    size_t n = 0, i;
    char u[5];
    if (!s) s = "";
    if (nmz_utf8_decode(s, strlen(s), &cps, &n, NULL) != NMZ_OK) n = 0;
    puts_("\"");
    for (i = 0; i < n; i++) {
        uint32_t c = cps[i];
        if (c == '"' || c == '\\') {
            char e[2] = {'\\', (char)c};
            put(e, 2);
        } else if (c == '\n') {
            puts_("\\n");
        } else if (c == '\t') {
            puts_("\\t");
        } else if (c == '\r') {
            puts_("\\r");
        } else if (c < 0x20) {
            putf("\\u%04x", (unsigned)c);
        } else {
            put(u, (size_t)nmz_utf8_encode(c, u));
        }
    }
    puts_("\"");
    free(cps);
}

static void sep(void) {
    if (!g_depth_first[g_depth]) puts_(", ");
    g_depth_first[g_depth] = 0;
}

static void key(const char *k) {
    sep();
    if (k) {
        put_str(k);
        puts_(": ");
    }
}

void cli_json_reset(void) {
    g_len = 0;
    if (g_buf) g_buf[0] = '\0';
    g_depth = 0;
    g_depth_first[0] = 1;
}

/* k may be NULL inside an array */
void cli_json_str(const char *k, const char *v) {
    if (!g_on) return;
    key(k);
    if (v) put_str(v);
    else puts_("null");
}

void cli_json_num(const char *k, double v) {
    if (!g_on) return;
    key(k);
    if (isfinite(v)) putf("%.17g", v);
    else puts_("null");
}

void cli_json_float(const char *k, float v) {
    if (!g_on) return;
    key(k);
    if (isfinite(v)) putf("%.9g", (double)v);
    else puts_("null");
}

void cli_json_int(const char *k, long long v) {
    if (!g_on) return;
    key(k);
    putf("%lld", v);
}

void cli_json_bool(const char *k, int v) {
    if (!g_on) return;
    key(k);
    puts_(v ? "true" : "false");
}

void cli_json_null(const char *k) {
    if (!g_on) return;
    key(k);
    puts_("null");
}

void cli_json_begin_obj(const char *k) {
    if (!g_on) return;
    key(k);
    puts_("{");
    if (g_depth < 31) g_depth_first[++g_depth] = 1;
}

void cli_json_end_obj(void) {
    if (!g_on) return;
    puts_("}");
    if (g_depth > 0) g_depth--;
}

void cli_json_begin_arr(const char *k) {
    if (!g_on) return;
    key(k);
    puts_("[");
    if (g_depth < 31) g_depth_first[++g_depth] = 1;
}

void cli_json_end_arr(void) {
    if (!g_on) return;
    puts_("]");
    if (g_depth > 0) g_depth--;
}

void cli_json_floats(const char *k, const float *v, int n) {
    int i;
    if (!g_on) return;
    cli_json_begin_arr(k);
    for (i = 0; i < n; i++) cli_json_float(NULL, v[i]);
    cli_json_end_arr();
}

/* ------------------------------------------------- the run's one object */

typedef struct sbuf {
    char *p;
    size_t n, cap;
} sbuf;

static sbuf g_steps;         /* the steps so far: `{...}, {...}` */
static int g_n_steps, g_all_ok = 1;
static char *g_err_msg, *g_err_hint; /* the run's error: the first failed step's, or one outside every step */

static void sb_put(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        char *q;
        while (nc < b->n + n + 1) nc *= 2;
        if (!(q = realloc(b->p, nc))) return;
        b->p = q;
        b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

static void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

static void sb_str(sbuf *b, const char *s, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i;
    char e[8];
    sb_puts(b, "\"");
    for (i = 0; i < n; i++) {
        unsigned c = p[i];
        if (c == '"' || c == '\\') {
            e[0] = '\\';
            e[1] = (char)c;
            sb_put(b, e, 2);
        } else if (c == '\n') sb_puts(b, "\\n");
        else if (c == '\t') sb_puts(b, "\\t");
        else if (c == '\r') sb_puts(b, "\\r");
        else if (c < 0x20) {
            snprintf(e, sizeof e, "\\u%04x", c);
            sb_puts(b, e);
        } else sb_put(b, (const char *)p + i, 1);
    }
    sb_puts(b, "\"");
}

static char *dup_n(const char *s, size_t n) {
    char *d = malloc(n + 1);
    if (d) {
        memcpy(d, s, n);
        d[n] = '\0';
    }
    return d;
}

static void set_error(const char *msg, size_t mn, const char *hint, size_t hn) {
    if (g_err_msg) return; /* the first one: what went wrong first */
    g_err_msg = dup_n(msg, mn);
    g_err_hint = hint ? dup_n(hint, hn) : NULL;
}

int cli_json_lines(void) { return g_on == CLI_JSON_LINES; }

/* an error outside every step (the command line, client.conf): the run's error */
void cli_json_run_error(const char *msg, const char *hint) {
    g_all_ok = 0;
    if (g_on) set_error(msg, strlen(msg), hint, hint ? strlen(hint) : 0);
}

/* after a command: its step. The text it printed is not kept (the fields say it); from its stderr the
 * "error: " line, the "hint: " line after it, and the notes ("note:", "warning:") when there are some. */
void cli_json_step(const char *name, int rc, const char *err_text) {
    sbuf b = {NULL, 0, 0}, notes = {NULL, 0, 0};
    const char *p = err_text ? err_text : "", *em = NULL, *eh = NULL;
    size_t emn = 0, ehn = 0;
    int n_notes = 0;
    if (!g_on) return;
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p), m = n && p[n - 1] == '\r' ? n - 1 : n;
        if (m >= 7 && !strncmp(p, "error: ", 7)) {
            em = p + 7;
            emn = m - 7;
            eh = NULL;
        } else if (m >= 6 && !strncmp(p, "hint: ", 6) && em) {
            eh = p + 6;
            ehn = m - 6;
        } else if (m > 0) {
            const char *t = p;
            size_t tn = m;
            if (tn >= 6 && !strncmp(t, "note: ", 6)) t += 6, tn -= 6;
            if (n_notes++) sb_puts(&notes, ", ");
            sb_str(&notes, t, tn);
        }
        p = e ? e + 1 : p + n;
    }
    sb_puts(&b, "{\"step\": ");
    sb_str(&b, name, strlen(name));
    sb_puts(&b, rc == 0 ? ", \"ok\": true" : ", \"ok\": false");
    if (g_buf && g_len) {
        sb_puts(&b, ", ");
        sb_put(&b, g_buf, g_len);
    }
    if (n_notes) {
        sb_puts(&b, ", \"notes\": [");
        if (notes.p) sb_puts(&b, notes.p);
        sb_puts(&b, "]");
    }
    if (rc != 0) {
        static const char k_failed[] = "the command failed";
        if (!em) em = k_failed, emn = sizeof k_failed - 1;
        sb_puts(&b, ", \"error\": {\"message\": ");
        sb_str(&b, em, emn);
        if (eh) {
            sb_puts(&b, ", \"hint\": ");
            sb_str(&b, eh, ehn);
        }
        sb_puts(&b, "}");
        g_all_ok = 0;
        set_error(em, emn, eh, ehn);
    }
    sb_puts(&b, "}");
    if (g_on == CLI_JSON_LINES) { /* a stream: the step now, on its own line */
        if (b.p) fprintf(stdout, "%s\n", b.p);
        fflush(stdout);
    } else if (b.p) {
        if (g_n_steps) sb_puts(&g_steps, ", ");
        sb_puts(&g_steps, b.p);
    }
    g_n_steps++;
    free(b.p);
    free(notes.p);
    cli_json_reset();
}

/* the end of the run: its one object (--json). With --jsonl the steps are out already; an error outside every
 * step gets a line of its own. */
/* NEUROMZ_TIMING=1 with --json: the timings as the run's "timings", [{"at", "step", "what"}, ...] */
static sbuf g_timings;

void cli_json_timing(double at, double step, const char *what) {
    char num[64];
    if (!g_on) return;
    if (g_timings.n) sb_puts(&g_timings, ", ");
    snprintf(num, sizeof num, "{\"at\": %.6f, \"step\": %.6f, \"what\": ", at, step);
    sb_puts(&g_timings, num);
    sb_str(&g_timings, what, strlen(what));
    sb_puts(&g_timings, "}");
}

void cli_json_finish(const cli_state *st, int rc) {
    sbuf b = {NULL, 0, 0};
    char num[32];
    int ok = rc == 0 && g_all_ok;
    if (!g_on) return;
    if (g_on == CLI_JSON_LINES) {
        if (!ok && g_err_msg && g_n_steps == 0) {
            sb_puts(&b, "{\"ok\": false, \"error\": {\"message\": ");
            sb_str(&b, g_err_msg, strlen(g_err_msg));
            if (g_err_hint) {
                sb_puts(&b, ", \"hint\": ");
                sb_str(&b, g_err_hint, strlen(g_err_hint));
            }
            sb_puts(&b, "}}");
            fprintf(stdout, "%s\n", b.p);
        }
        free(b.p);
        fflush(stdout);
        return;
    }
    sb_puts(&b, ok ? "{\"ok\": true" : "{\"ok\": false");
    sb_puts(&b, ", \"server\": ");
    if (st && st->remote.active) {
        sb_puts(&b, "{\"host\": ");
        snprintf(num, sizeof num, ":%d", st->remote.port);
        {
            char hp[300];
            snprintf(hp, sizeof hp, "%s%s", st->remote.host, num);
            sb_str(&b, hp, strlen(hp));
        }
        sb_puts(&b, ", \"profile\": ");
        if (st->remote.profile[0]) sb_str(&b, st->remote.profile, strlen(st->remote.profile));
        else sb_puts(&b, "null");
        if (st->remote.project[0]) {
            sb_puts(&b, ", \"project\": ");
            sb_str(&b, st->remote.project, strlen(st->remote.project));
        }
        sb_puts(&b, "}");
    } else {
        sb_puts(&b, "null");
    }
    sb_puts(&b, ", \"model\": ");
    if (st && st->remote.active && st->remote.model[0]) {
        sb_puts(&b, "{\"name\": ");
        sb_str(&b, st->remote.model, strlen(st->remote.model));
        if (st->remote.from_file[0]) {
            char *abs = cli_abspath(st->remote.from_file);
            sb_puts(&b, ", \"file\": ");
            sb_str(&b, abs ? abs : st->remote.from_file, strlen(abs ? abs : st->remote.from_file));
            free(abs);
        }
        sb_puts(&b, "}");
    } else if (st && !st->remote.active && st->net) {
        sb_puts(&b, "{");
        if (st->path) {
            char *abs = cli_abspath(st->path);
            sb_puts(&b, "\"file\": ");
            sb_str(&b, abs ? abs : st->path, strlen(abs ? abs : st->path));
            free(abs);
            sb_puts(&b, ", ");
        }
        snprintf(num, sizeof num, "%zu", nmz_net_param_count(st->net));
        sb_puts(&b, "\"params\": ");
        sb_puts(&b, num);
        if (st->dirty) sb_puts(&b, ", \"unsaved\": true");
        sb_puts(&b, "}");
    } else {
        sb_puts(&b, "null");
    }
    sb_puts(&b, ", \"steps\": [");
    if (g_steps.p) sb_puts(&b, g_steps.p);
    sb_puts(&b, "]");
    if (g_timings.p) { /* NEUROMZ_TIMING=1 */
        sb_puts(&b, ", \"timings\": [");
        sb_puts(&b, g_timings.p);
        sb_puts(&b, "]");
        free(g_timings.p);
        g_timings.p = NULL;
        g_timings.n = g_timings.cap = 0;
    }
    if (!ok) {
        const char *m = g_err_msg ? g_err_msg : "the command failed";
        sb_puts(&b, ", \"error\": {\"message\": ");
        sb_str(&b, m, strlen(m));
        if (g_err_hint) {
            sb_puts(&b, ", \"hint\": ");
            sb_str(&b, g_err_hint, strlen(g_err_hint));
        }
        sb_puts(&b, "}");
    }
    sb_puts(&b, "}");
    if (b.p) fprintf(stdout, "%s\n", b.p);
    fflush(stdout);
    free(b.p);
    free(g_steps.p);
    g_steps.p = NULL;
    g_steps.n = g_steps.cap = 0;
    free(g_err_msg);
    free(g_err_hint);
    g_err_msg = g_err_hint = NULL;
}

/* the training result (local and remote) */
void cli_json_train(const nmz_train_result *r, int files, int samples) {
    if (!g_on) return;
    cli_json_int("files", files);
    cli_json_int("samples", samples);
    cli_json_int("epochs", r->epochs);
    cli_json_num("loss", r->loss);
    cli_json_num("accuracy", r->accuracy);
    cli_json_num("val_loss", r->val_loss);
    cli_json_num("val_accuracy", r->val_accuracy);
    if (!isnan(r->psnr)) { /* an image output's (C:out), the kept epoch's: as the text output prints them */
        cli_json_num("psnr", r->psnr);
        cli_json_num("val_psnr", r->val_psnr);
    }
    cli_json_int("best_epoch", r->best_epoch);
    cli_json_bool("converged", r->converged);
    if (r->measured_in_training) cli_json_bool("measured_in_training", 1); /* (2.3.0) as the one epoch trained */
    cli_json_int("norm_fit_rows", r->norm_fit_rows);
    if (r->n_train > 0) { /* how many train and validate, and how they were chosen */
        cli_json_int("train_samples", r->n_train);
        cli_json_int("val_samples", r->n_val);
        cli_json_bool("val_random", r->val_random);
    }
}

/* one epoch of the history (train's "history" array) */
void cli_json_epoch(const nmz_epoch_info *e) {
    if (!g_on) return;
    cli_json_begin_obj(NULL);
    cli_json_int("epoch", e->epoch);
    cli_json_num("loss", e->loss);
    cli_json_num("accuracy", e->accuracy);
    cli_json_num("val_loss", e->val_loss);
    cli_json_num("val_accuracy", e->val_accuracy);
    if (!isnan(e->psnr)) { /* an image output's */
        cli_json_num("psnr", e->psnr);
        cli_json_num("val_psnr", e->val_psnr);
    }
    cli_json_float("lr", e->learning_rate);
    cli_json_bool("improved", e->improved);
    if (e->measured_in_training) cli_json_bool("measured_in_training", 1); /* (2.3.0) */
    if (e->val_auc && e->n_val_auc > 0) { /* the epoch's AUC per bce output */
        int k;
        cli_json_begin_arr("val_auc");
        for (k = 0; k < e->n_val_auc; k++) cli_json_num(NULL, e->val_auc[k]);
        cli_json_end_arr();
        if (e->val_output_accuracy) {
            cli_json_begin_arr("val_output_accuracy");
            for (k = 0; k < e->n_val_auc; k++) cli_json_num(NULL, e->val_output_accuracy[k]);
            cli_json_end_arr();
        }
    }
    cli_json_end_obj();
}
