/* json.c — `--json`: one JSON object per command (DESIGN C13).
 *
 * The command runs as always, with its stdout and stderr captured
 * (platform.c); then one line is written to stdout:
 *   {"command": "train", "ok": true, <the command's fields>,
 *    "output": [the lines it printed], "messages": [its stderr lines]}
 * and with "ok": false an "error" (the last "error: ..." line). The
 * fields have stable names and full precision (floats %.9g, doubles
 * %.17g: they read back bit for bit; NaN and infinities are null).
 * Commands without fields of their own still give their text in
 * "output", so a script never parses free text to know that a command
 * failed. Remote commands fill the same fields as local ones. */
#include "cli.h"

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

static int g_on;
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

/* a JSON string: UTF-8 kept, control characters escaped */
static void put_str(const char *s) {
    const unsigned char *p = (const unsigned char *)(s ? s : "");
    puts_("\"");
    for (; *p; p++) {
        if (*p == '"' || *p == '\\') {
            char e[2] = {'\\', (char)*p};
            put(e, 2);
        } else if (*p == '\n') {
            puts_("\\n");
        } else if (*p == '\t') {
            puts_("\\t");
        } else if (*p == '\r') {
            puts_("\\r");
        } else if (*p < 0x20) {
            putf("\\u%04x", *p);
        } else {
            put((const char *)p, 1);
        }
    }
    puts_("\"");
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

/* a JSON string straight to a file */
static void fput_str(FILE *o, const char *s, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i;
    fputc('"', o);
    for (i = 0; i < n; i++) {
        unsigned c = p[i];
        if (c == '"' || c == '\\') fprintf(o, "\\%c", (int)c);
        else if (c == '\n') fputs("\\n", o);
        else if (c == '\t') fputs("\\t", o);
        else if (c == '\r') fputs("\\r", o);
        else if (c < 0x20) fprintf(o, "\\u%04x", c);
        else fputc((int)c, o);
    }
    fputc('"', o);
}

/* the lines of a captured text as an array; *last_error: the last "error: " line */
static void lines(FILE *o, const char *name, const char *text, const char **err, size_t *err_n) {
    const char *p = text ? text : "";
    int first = 1;
    fprintf(o, ", \"%s\": [", name);
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        size_t m = n && p[n - 1] == '\r' ? n - 1 : n;
        if (err && m >= 7 && !strncmp(p, "error: ", 7)) {
            *err = p + 7;
            *err_n = m - 7;
        }
        if (!first) fputs(", ", o);
        fput_str(o, p, m);
        first = 0;
        p = e ? e + 1 : p + n;
    }
    fputs("]", o);
}

/* after the command: the one line of JSON */
void cli_json_emit(const char *command, int rc, const char *out_text, const char *err_text) {
    const char *err = NULL;
    size_t err_n = 0;
    FILE *o = stdout;
    if (!g_on) return;
    fputs("{\"command\": ", o);
    fput_str(o, command, strlen(command));
    fprintf(o, ", \"ok\": %s", rc == 0 ? "true" : "false");
    if (g_buf && g_len) fprintf(o, ", %s", g_buf);
    lines(o, "output", out_text, NULL, NULL);
    lines(o, "messages", err_text, &err, &err_n);
    if (rc != 0) {
        fputs(", \"error\": ", o);
        if (err) fput_str(o, err, err_n);
        else fputs("\"the command failed\"", o);
    }
    fputs("}\n", o);
    fflush(o);
    cli_json_reset();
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
    cli_json_int("best_epoch", r->best_epoch);
    cli_json_bool("converged", r->converged);
    cli_json_int("norm_fit_rows", r->norm_fit_rows);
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
    cli_json_float("lr", e->learning_rate);
    cli_json_bool("improved", e->improved);
    cli_json_end_obj();
}
