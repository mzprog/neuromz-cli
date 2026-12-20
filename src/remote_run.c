/* remote_run.c — `test`, `predict` and `generate` on a server (remote.c). */
#include "cli.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------ test, predict, generate */

int r_test(cli_state *st, int argc, char **argv) {
    const char *spec = NULL, *out_path = NULL;
    long limit = 0, batch = 0;
    int i, header = -1, kind, img_out;
    char ds[96];
    req r;
    reply info, rp;
    cli_data_opts d;
    cli_data_defaults(&d);
    if (!need_model(st) || model_info(st, &info)) return 1;
    kind = data_kind(&info);
    d.diffusion = is_diffusion(&info);
    img_out = image_output(&info) && !d.diffusion; /* (a denoiser: its noise given) */
    reply_free(&info);
    for (i = 1; i < argc; i++) {
        int dr = cli_is_option(argv[i]) ? cli_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) return 1;
        if (dr) continue;
        if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed")) { /* --noise's draws */
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_u64(v, &d.noise_seed)) return v ? cli_fail("--seed needs a whole number >= 0, got '%s'", v) : 1;
        }
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--batch")) {
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_int(v, 1, 1000000, &batch))
                return v ? cli_fail("--batch needs 1 to 1000000 rows (sequences) a pass, got '%s'", v) : 1;
        } else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) header = !strcmp(argv[i], "--header");
        else if (cli_is_option(argv[i])) return cli_fail("unknown option '%s' for test", argv[i]);
        else spec = argv[i];
    }
    d.header = header;
    if (!spec) return cli_fail("usage: test DATA [--limit N] [--batch N] [--out FILE.csv]%s", NULL);
    if (d.diffusion && out_path)
        return cli_fail("--out: test of a diffusion model gives its mse; generate \"TEXT\" --out FILE.png writes an image%s", "");
    if (img_out && out_path)
        return cli_fail("--out: test of an image-output model gives its metrics; generate --image writes an image%s", "");
    if (img_out && !(d.noise > 0))
        return cli_fail("test of an image-output model needs --noise N, the noise it removes (sigma on 0..255)%s", "");
    if (d.noise > 0 && d.diffusion) return cli_fail("--noise: a diffusion model draws its own noise (--seed N picks it)%s", "");
    if (d.noise > 0 && !img_out) return cli_fail("--noise is for an image-output model (C:out)%s", "");
    if (batch > 0 && ((remote_client(st) && fetch_caps(st)) || need_cap(st, "test-batch", "test --batch"))) return 1;
    if (selection_caps(st, &d) || remote_data(st, spec, 1, kind, ds, sizeof ds)) return 1;
    if (out_path || st->remote.detach) { /* the rows as a predict job (with the targets), then the aggregate from its result */
        follow s;
        nmzp_val *res = NULL;
        double loss = NAN, acc = NAN;
        long long rows = 0;
        int rc = predict_job(st, ds, &d, 1, limit, out_path ? out_path : "-", &s);
        if (rc || s.detached) {
            nmzp_buf_free(&s.result);
            return rc;
        }
        if (s.result.len) res = nmzp_decode(s.result.data, s.result.len, NULL, 0);
        nmzp_get_int(res, "rows", &rows);
        nmzp_get_num(res, "loss", &loss);
        nmzp_get_num(res, "accuracy", &acc);
        printf("Tested on %s: %lld sample%s%s\n  loss %.6g   ", spec, rows, CLI_S(rows), cli_remote_on(st, "a predict job"), loss);
        cli_print_acc(acc);
        printf("\n");
        if (out_path && strcmp(out_path, "-")) cli_wrote_file("test", out_path); /* the rows: one line */
        cli_json_int("samples", rows);
        cli_json_num("loss", loss);
        cli_json_num("accuracy", acc);
        nmzp_val_free(res);
        nmzp_buf_free(&s.result);
        return 0;
    }
    begin(&r, "models.test");
    put_selection(&r.w, &d);
    keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (batch > 0) nmzp_mw_kint(&r.w, "batch", batch);
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    {
        long long n = 0;
        double loss = NAN, acc = NAN, ppl = NAN;
        const nmzp_val *cm = nmzp_get(rp.v, "confusion"), *cls = nmzp_get(rp.v, "classes");
        const char *dev = nmzp_get_str(rp.v, "device");
        nmzp_get_int(rp.v, "samples", &n);
        nmzp_get_num(rp.v, "loss", &loss);
        nmzp_get_num(rp.v, "accuracy", &acc);
        if (d.diffusion) { /* the mse of the predicted noise */
            printf("Tested on %s: %lld image%s%s\n  mse %.6g (the predicted noise, seed %llu)\n", spec, n, CLI_S(n),
                   cli_remote_on(st, dev ? dev : NULL), loss, (unsigned long long)d.noise_seed);
            cli_json_int("samples", n);
            cli_json_num("loss", loss);
            reply_free(&rp);
            return 0;
        }
        if (img_out) { /* L1 and PSNR, the noisy inputs' PSNR */
            double psnr = NAN, in_psnr = NAN;
            nmzp_get_num(rp.v, "psnr", &psnr);
            nmzp_get_num(rp.v, "input_psnr", &in_psnr);
            printf("Tested on %s: %lld image%s, noise %g%s\n  L1 %.6g   PSNR %.2f dB (the noisy input: %.2f dB)\n", spec, n,
                   CLI_S(n), d.noise, cli_remote_on(st, dev ? dev : NULL), loss, psnr, in_psnr);
            cli_json_int("samples", n);
            cli_json_num("loss", loss);
            cli_json_num("psnr", psnr);
            cli_json_num("input_psnr", in_psnr);
            reply_free(&rp);
            return 0;
        }
        {
            char dv[80];
            snprintf(dv, sizeof dv, "device %s", dev ? dev : "?");
            printf("Tested on %s: %lld sample%s%s\n  loss %.6g   ", spec, n, CLI_S(n), cli_remote_on(st, dv), loss);
        }
        cli_json_int("samples", n);
        cli_json_num("loss", loss);
        cli_json_num("accuracy", acc);
        if (nmzp_get_num(rp.v, "perplexity", &ppl)) {
            printf("perplexity %.3f (per character)   ", ppl);
            cli_json_num("perplexity", ppl);
        }
        cli_print_acc(acc);
        printf("\n");
        { /* several bce outputs: each one's accuracy */
            const nmzp_val *oa = nmzp_get(rp.v, "output_accuracy");
            double a[64];
            size_t q;
            for (q = 0; oa && oa->type == NMZP_ARRAY && q < oa->n && q < 64; q++)
                if (!nmzp_num(oa->items[q], &a[q])) a[q] = NAN;
            if (oa && oa->type == NMZP_ARRAY) cli_print_output_accuracy(spec, "output_accuracy", a, (int)q);
        }
        if (cm && cm->type == NMZP_ARRAY && cm->n > 1 && isfinite(acc)) { /* an older server sends one for regression too */
            size_t ri, c, k = cm->n;
            int named = cls && cls->type == NMZP_ARRAY && cls->n == k;
            printf("  confusion matrix (rows = true class, columns = predicted)\n  %14s", "");
            for (c = 0; c < k; c++) printf(" %*.10s", k > 8 ? 6 : 10, named ? nmzp_str(cls->items[c]) : "");
            printf("\n");
            for (ri = 0; ri < k; ri++) {
                char lbl[32];
                snprintf(lbl, sizeof lbl, "%lu", (unsigned long)ri + 1);
                printf("  %14.14s", named ? nmzp_str(cls->items[ri]) : lbl);
                for (c = 0; c < k; c++) {
                    long long v = 0;
                    nmzp_int(nmzp_at(nmzp_at(cm, ri), c), &v);
                    printf(" %*lld", k > 8 ? 6 : 10, v);
                }
                printf("\n");
            }
        }
    }
    reply_free(&rp);
    return 0;
}

/* predict --rows FILE|-: the rows in requests that fit the server's
 * max_frame, and their answers in its max_frame_out (PROTOCOL §12.5); a row
 * larger than a frame, or its answer, alone, as a stream (§8.3) */
static int r_predict_rows(cli_state *st, const char *path, int ce) {
    nmzp_client *c = remote_client(st);
    reply info;
    float *x = NULL, *y = NULL;
    long long n_in = 0, n_out = 0;
    int n = 0, at, rc = 1, per, requests = 0, k;
    const char **cls = NULL;
    int n_cls = 0;
    if (model_info(st, &info)) return 1;
    { /* the input size: the product of input_shape */
        const nmzp_val *sh = nmzp_get(info.v, "input_shape");
        size_t q;
        long long d;
        n_in = sh && sh->type == NMZP_ARRAY && sh->n ? 1 : 0;
        for (q = 0; sh && q < sh->n; q++) n_in *= nmzp_int(sh->items[q], &d) ? d : 0;
    }
    nmzp_get_int(info.v, "outputs", &n_out);
    reply_free(&info);
    if (n_in < 1 || n_out < 1) return cli_fail("the server did not say the model's input and output sizes%s", NULL);
    if (cli_read_rows(path, (int)n_in, &x, &n)) return 1;
    if (!c || (!c->connected && fetch_caps(st))) goto out;
    { /* a request: 4 bytes a value and some room for the map; an answer likewise */
        long long room_in = (long long)c->max_frame - 4096, room_out = (long long)c->max_frame_out - 4096 - 16LL * n_out;
        long long by_in = room_in / (4 * n_in), by_out = room_out / (4 * n_out + 12);
        long long p = by_in < by_out ? by_in : by_out;
        if (p > 100000) p = 100000; /* the reference server's own limit per request */
        if (p < 1 && c->max_message > 0) p = 1; /* a row larger than a frame: one a request, as a stream */
        if (p < 1) {
            cli_fail("one row of the model's inputs or outputs does not fit a frame, and the server takes no larger "
                     "request (large-messages): use predict --data FILE (a job)%s", NULL);
            goto out;
        }
        per = (int)p;
    }
    cli_json_begin_arr("rows");
    for (at = 0; at < n; at += per) {
        req r;
        reply rp;
        int b = n - at < per ? n - at : per, i;
        size_t on = 0;
        const unsigned char *ob;
        begin(&r, "models.predict");
        keep_alive_arg(st, &r.w);
        nmzp_mw_kstr(&r.w, "name", st->remote.model);
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_f32(&r.w, x + (size_t)at * n_in, (size_t)b * (size_t)n_in);
        device_arg(st, &r.w);
        if (remote_call(st, &r, &rp) != 0) {
            rc = server_error(st, &rp);
            reply_free(&rp);
            cli_json_end_arr();
            goto out;
        }
        requests++;
        ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on);
        if (!cls) {
            const nmzp_val *cv = nmzp_get(rp.v, "classes");
            if (cv && cv->type == NMZP_ARRAY && (long long)cv->n == n_out && (cls = calloc(cv->n, sizeof *cls)) != NULL) {
                n_cls = (int)cv->n;
                for (k = 0; k < n_cls; k++) cls[k] = cli_strdup(nmzp_str(cv->items[k]) ? nmzp_str(cv->items[k]) : "?");
            }
        }
        if (!ob || on < (size_t)b * (size_t)n_out * 4 || !(y = realloc(y, (size_t)b * (size_t)n_out * sizeof *y))) {
            reply_free(&rp);
            cli_json_end_arr();
            cli_fail("the server's answer has fewer outputs than rows%s", NULL);
            goto out;
        }
        nmzp_f32_read(ob, (size_t)b * (size_t)n_out, y);
        for (i = 0; i < b; i++) {
            cli_print_outputs(y + (size_t)i * n_out, (int)n_out, n_cls, cls, ce);
            if (n_out > 1 && ce) printf("\n");
            cli_json_floats(NULL, y + (size_t)i * n_out, (int)n_out);
        }
        reply_free(&rp);
    }
    cli_json_end_arr();
    cli_timing("predict --rows: %d rows in %d request(s) of at most %d", n, requests, per);
    if (cli_verbose() && !st->remote.shown_where)
        printf("(computed on %s: %d rows in %d request(s))\n", cli_remote_where(st), n, requests);
    st->remote.shown_where = 1;
    rc = 0;
out:
    if (cls)
        for (k = 0; k < n_cls; k++) free((char *)cls[k]);
    free(cls);
    free(x);
    free(y);
    return rc;
}

int r_predict(cli_state *st, int argc, char **argv) {
    req r;
    reply info, rp;
    const char *data = NULL;
    long sample = 0;
    int i, seq, ce;
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    ce = cross_entropy(&info);
    reply_free(&info);
    if (seq) return cli_fail("predict takes numbers; for a text model use `generate` (or `trace --text`)%s", NULL);
    if (argc == 3 && !strcmp(argv[1], "--rows")) return r_predict_rows(st, argv[2], ce);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
    }
    if (sample <= 0) {
        int batch = 0;
        for (i = 1; i < argc; i++) batch |= !strcmp(argv[i], "--data") || !strcmp(argv[i], "--out");
        if (batch) { /* every row of a file: a predict job, the rows downloaded */
            const char *out_path = NULL;
            long limit = 0;
            char ds[96];
            follow s;
            double t0 = cli_now();
            cli_data_opts d;
            int rc;
            cli_data_defaults(&d);
            for (i = 1; i < argc; i++) {
                int dr = cli_is_option(argv[i]) ? cli_data_option(argc, argv, &i, &d) : 0;
                if (dr < 0) return 1;
                if (dr) continue;
                if (!strcmp(argv[i], "--data") && i + 1 < argc) i++;
                else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
                else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atol(argv[++i]);
                else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) d.header = !strcmp(argv[i], "--header");
                else return cli_fail("unknown argument '%s' for predict --data", argv[i]);
            }
            if (!data) return cli_fail("usage: predict --data FILE [--out FILE.csv] [--limit N]%s", NULL);
            if (selection_caps(st, &d) || remote_data(st, data, 1, 0, ds, sizeof ds)) return 1;
            rc = predict_job(st, ds, &d, 0, limit, out_path ? out_path : "-", &s);
            if (!rc && !s.detached) {
                nmzp_val *res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
                long long rows = 0;
                double dt = cli_now() - t0;
                nmzp_get_int(res, "rows", &rows);
                if (out_path && cli_verbose()) {
                    printf("Predicted %lld row%s of %s into %s (%s, %.0f rows/s)%s\n", rows, CLI_S(rows), data, out_path, CLI_DUR(dt),
                           dt > 0 ? (double)rows / dt : 0.0, cli_remote_on(st, NULL));
                    cli_json_file(out_path);
                } else if (out_path) {
                    cli_wrote_file("predict", out_path); /* one line */
                }
                cli_json_int("rows", rows);
                nmzp_val_free(res);
            }
            nmzp_buf_free(&s.result);
            return rc;
        }
    }
    begin(&r, "models.predict");
    keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (sample > 0) {
        char ds[96];
        if (remote_data(st, data ? data : "mnist:test", 1, 0, ds, sizeof ds)) {
            nmzp_buf_free(&r.b);
            return 1;
        }
        nmzp_mw_kstr(&r.w, "dataset", ds);
        nmzp_mw_kint(&r.w, "sample", sample - 1); /* the program counts from 1, the protocol from 0 */
    } else {
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        for (i = 1; i < argc; i++) {
            double d;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                return cli_fail("predict X1 ... Xn: '%s' is not a number (or --sample N [--data SPEC])", argv[i]);
            }
            nmzp_mw_float(&r.w, d);
        }
        nmzp_mw_end_arr(&r.w);
    }
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    { /* outputs and targets: float32 (PROTOCOL §4.4) */
        size_t on = 0, tn = 0, k, n, best = 0;
        const unsigned char *ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on), *tb = nmzp_bin(nmzp_get(rp.v, "targets"), &tn);
        const nmzp_val *cls = nmzp_get(rp.v, "classes");
        long long width = 0;
        float *y = NULL, *t = NULL;
        int named;
        nmzp_int(nmzp_at(nmzp_get(rp.v, "shape"), 1), &width);
        n = width > 0 && ob && on >= (size_t)width * 4 ? (size_t)width : 0; /* the first sample */
        if (n && (y = malloc(n * sizeof *y)) != NULL) nmzp_f32_read(ob, n, y);
        if (n && tb && tn >= n * 4 && (t = malloc(n * sizeof *t)) != NULL) nmzp_f32_read(tb, n, t);
        if (!y) n = 0;
        named = cls && cls->type == NMZP_ARRAY && cls->n == n;
        printf("output:");
        for (k = 0; k < n; k++) {
            if (y[k] > y[best]) best = k;
            if (named) printf("  %s %.4f", nmzp_str(cls->items[k]), y[k]);
            else printf("  %s", cli_fmt_output(y[k])); /* as locally */
        }
        printf("\n");
        if (y) cli_json_floats("outputs", y, (int)n);
        if (n > 1 && ce) {
            if (named) printf("predicted class: %s (%.1f%%)", nmzp_str(cls->items[best]), 100.0 * y[best]);
            else printf("predicted class: %lu (%.1f%%)", (unsigned long)best + 1, 100.0 * y[best]);
            if (t && named) {
                size_t tc = 0;
                for (k = 1; k < n; k++)
                    if (t[k] > t[tc]) tc = k;
                printf("   true class: %s", nmzp_str(cls->items[tc]));
            }
            printf("\n");
        }
        if (cli_verbose() && !st->remote.shown_where) /* once a session, with --verbose */
            printf("(computed on %s)\n", cli_remote_where(st));
        st->remote.shown_where = 1;
        free(y);
        free(t);
    }
    reply_free(&rp);
    return 0;
}

/* a streamed generation's text: printed as it comes; first the head's note (its "window") and the prime (so a prime
 * the model refuses is not printed before the error). Ctrl-C: nothing more (the client sends ABORT) */
typedef struct {
    nmzp_val **head; /* the RESPONSE's map: set before the first piece */
    const char *prime;
} r_stream;

static void r_stream_begin(r_stream *s) {
    long long window = 0;
    if (nmzp_get_int(*s->head, "window", &window) && window > 0) cli_gen_window_note((int)window);
    if (s->prime) cli_put_text(s->prime, strlen(s->prime));
    s->prime = NULL;
}

static int r_piece(void *user, const void *p, size_t n) {
    r_stream *s = (r_stream *)user;
    if (cli_ctrl_c) return 1;
    if (s->head) r_stream_begin(s);
    s->head = NULL;
    cli_put_text((const char *)p, n);
    fflush(stdout);
    return 0;
}

/* where the server's net came from (its model cache): "" from an older server */
static void model_source(const nmzp_val *v, char *out, size_t n) {
    const char *mc = nmzp_get_str(v, "model_cache");
    double s = 0;
    out[0] = '\0';
    if (!mc) return;
    nmzp_get_num(v, "load_s", &s);
    if (!strcmp(mc, "hit")) snprintf(out, n, "; the model was in the server's memory");
    else snprintf(out, n, "; the model was read from its file in %s", CLI_DUR(s));
    cli_timing("model: %s (%.3f s)", !strcmp(mc, "hit") ? "from the server's model cache" : "read from its file", s);
}

/* an image-output model's: the image's bytes there, the PNG it gives back into --out */
static int r_generate_image(cli_state *st, int argc, char **argv, const reply *info) {
    const char *in, *out;
    const unsigned char *png;
    const nmzp_val *sh = nmzp_get(info->v, "image_output");
    long long c = 0, h = 0, w = 0;
    size_t len = 0, n = 0;
    char *img;
    int resize, rc;
    req r;
    reply rp;
    FILE *f;
    if (cli_gen_image_args(argc, argv, &in, &out, &resize) || need_cap(st, "image-output", "generate of an image")) return 1;
    if (!(img = cli_read_file(in, &len))) return cli_fail_file("--image", in);
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_kbin(&r.w, "image", img, len);
    free(img);
    if (resize) nmzp_mw_kbool(&r.w, "resize", 1);
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_int(nmzp_at(sh, 0), &c);
    nmzp_int(nmzp_at(sh, 1), &h);
    nmzp_int(nmzp_at(sh, 2), &w);
    if (!(png = nmzp_bin(nmzp_get(rp.v, "image"), &n))) {
        rc = cli_fail("the server sent no image%s", "");
    } else if (cli_make_parents(out) || !(f = cli_fopen(out, "wb"))) {
        rc = cli_fail("--out: cannot write %s", out);
    } else if (fwrite(png, 1, n, f) != n) {
        fclose(f);
        rc = cli_fail("--out: cannot write %s", out);
    } else if (fclose(f)) {
        rc = cli_fail("--out: cannot write %s", out);
    } else {
        printf("Wrote %s (%lldx%lldx%lld)%s\n", out, c, h, w, cli_remote_on(st, NULL));
        cli_json_file(out);
        rc = 0;
    }
    reply_free(&rp);
    return rc;
}

/* a diffusion model's: "TEXT" there, the images it gives back into --out's files */
static int r_generate_diffusion(cli_state *st, int argc, char **argv, const reply *info) {
    const nmzp_val *sh = nmzp_get(info->v, "image_output"), *imgs;
    const char *text, *out;
    nmz_diffuse_opts o;
    long count;
    long long c = 0, h = 0, w = 0;
    int rc;
    req r;
    reply rp;
    if (cli_gen_diffuse_args(argc, argv, &text, &out, &o, &count) || need_cap(st, "diffusion", "generate of a diffusion model"))
        return 1;
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (*text) nmzp_mw_kstr(&r.w, "prime", text);
    nmzp_mw_kint(&r.w, "steps", o.steps);
    nmzp_mw_kfloat(&r.w, "guidance", o.guidance);
    nmzp_mw_kint(&r.w, "seed", (long long)o.seed);
    nmzp_mw_kint(&r.w, "count", count);
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_int(nmzp_at(sh, 0), &c);
    nmzp_int(nmzp_at(sh, 1), &h);
    nmzp_int(nmzp_at(sh, 2), &w);
    imgs = nmzp_get(rp.v, "images");
    if (!imgs || imgs->type != NMZP_ARRAY || (long)imgs->n != count) {
        rc = cli_fail("the server sent no images%s", "");
    } else {
        const unsigned char *png[1024];
        size_t len[1024], k;
        for (k = 0, rc = 0; k < imgs->n && !rc; k++)
            if (!(png[k] = nmzp_bin(imgs->items[k], &len[k]))) rc = cli_fail("the server sent no images%s", "");
        if (!rc) rc = cli_gen_write_images(NULL, png, len, count, (int)c, (int)h, (int)w, out, &o, cli_remote_on(st, nmzp_get_str(rp.v, "device")));
    }
    reply_free(&rp);
    return rc;
}

int r_generate(cli_state *st, int argc, char **argv) {
    static const struct {
        const char *flag, *key;
        int kind; /* 0 string, 1 number (int), 2 flag, 3 number (float) */
    } map[] = {{"--end", "end", 0},  {"--length", "length", 1},   {"--temperature", "temperature", 3},
               {"--top-k", "top_k", 1},  {"--seed", "seed", 1},       {"--count", "count", 1},
               {"--context", "context", 1}, {"--new-only", "new_only", 2}, {"--no-cache", "no_cache", 2},
               {"--top-p", "top_p", 3}, {"--repetition-penalty", "repetition_penalty", 3}, {"--resize", "resize", 2},
               {NULL, NULL, 0}};
    req r;
    reply rp;
    int i, k, continuation = 0, n_stops = 0, count = 0, newer = 0, stream, image = 0, resize = 0;
    uint64_t seed = cli_gen_seed(); /* the passages: one per seed, seed + 1, ...; --seed N: the same text again */
    int seed_given = 0;
    char *stops[16], *prime_buf = NULL, how[96] = "";
    const char *prime = NULL;
    cli_gen_dest dest; /* --out and --run: this machine's, never sent */
    memset(&dest, 0, sizeof dest);
    if (!need_model(st) || need_cap(st, "generate-settings", "generate")) return 1; /* the model's length */
    {
        reply info;
        int img_out, rc = 0;
        if (model_info(st, &info)) return 1;
        if ((img_out = image_output(&info)))
            rc = is_diffusion(&info) ? r_generate_diffusion(st, argc, argv, &info) /* "TEXT" to images */
                                     : r_generate_image(st, argc, argv, &info); /* an image to a file */
        reply_free(&info);
        if (img_out) return rc;
    }
    if (cli_generate_text(argc, argv, &prime, &prime_buf)) return 1; /* the first argument, or --file */
    for (i = 1; i < argc; i++) { /* first: what the request needs from the server */
        if (!strcmp(argv[i], "--top-p") || !strcmp(argv[i], "--repetition-penalty") || !strcmp(argv[i], "--stop"))
            newer = 1;
        if (!strcmp(argv[i], "--count") && i + 1 < argc) count = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_given = cli_parse_u64(argv[i + 1], &seed);
        image |= !strcmp(argv[i], "--image");
        resize |= !strcmp(argv[i], "--resize");
        if (i + 1 < argc && cli_gen_dest_option(&dest, argv[i], argv[i + 1])) i++;
    }
    if (cli_gen_dest_check(&dest, count) || (resize && !image && cli_fail("--resize is for the image of --image FILE%s", "")) ||
        (newer && need_cap(st, "generate-2", "top-p, several stops or the repetition penalty (generate)"))) {
        free(prime_buf);
        return 1;
    }
    /* streamed to the screen as it comes; --out: whole, into its file */
    stream = nmzp_client_has(remote_client(st), "generate-stream") && count <= 1 && !cli_json_enabled() && !dest.out;
again:
    begin(&r, stream ? "models.generate_stream" : "models.generate");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (prime) nmzp_mw_kstr(&r.w, "prime", prime);
    n_stops = 0;
    for (i = 1; i < argc; i++) {
        if (argv[i][0] != '-' || argv[i][1] != '-') continue; /* the text (above) */
        if (!strcmp(argv[i], "--file")) {
            i++;
            continue;
        }
        for (k = 0; map[k].flag && strcmp(map[k].flag, argv[i]); k++) {
        }
        if (!strcmp(argv[i], "--data") && i + 1 < argc) {
            char ds[96];
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) {
                nmzp_buf_free(&r.b);
                goto fail;
            }
            nmzp_mw_kstr(&r.w, "dataset", ds);
            continue;
        }
        if (!strcmp(argv[i], "--continuation")) {
            continuation = 1;
            continue;
        }
        if (!strcmp(argv[i], "--image") && i + 1 < argc) { /* the file's bytes: the server reads it */
            size_t len = 0;
            char *img = NULL;
            if (need_cap(st, "image-text", "generate --image") || !(img = cli_read_file(argv[++i], &len))) {
                nmzp_buf_free(&r.b);
                if (!strcmp(argv[i - 1], "--image")) cli_fail_file("--image", argv[i]); /* (else: said) */
                goto fail;
            }
            nmzp_mw_kbin(&r.w, "image", img, len);
            free(img);
            continue;
        }
        if ((!strcmp(argv[i], "--out") || !strcmp(argv[i], "--run")) && i + 1 < argc) { /* taken above */
            i++;
            continue;
        }
        if (!strcmp(argv[i], "--escape")) { /* printed here */
            cli_text_escape(1);
            continue;
        }
        if (!strcmp(argv[i], "--stop") && i + 1 < argc) { /* repeatable; its escapes are read with every text
                                                            * option's */
            size_t len = strlen(argv[i + 1]);
            char *t = malloc(len + 1);
            if (!t || n_stops == 16) {
                free(t);
                nmzp_buf_free(&r.b);
                cli_fail("at most 16 --stop texts%s", "");
                goto fail;
            }
            memcpy(t, argv[i + 1], len + 1);
            stops[n_stops++] = t;
            i++;
            continue;
        }
        if (!map[k].flag) {
            nmzp_buf_free(&r.b);
            cli_fail("unknown option '%s' for generate (see `help generate`)", argv[i]);
            goto fail;
        }
        if (map[k].kind == 2) {
            nmzp_mw_kbool(&r.w, map[k].key, 1);
            continue;
        }
        if (i + 1 >= argc) {
            nmzp_buf_free(&r.b);
            cli_fail("option %s needs a value", argv[i]);
            goto fail;
        }
        i++;
        if (map[k].kind == 0) {
            nmzp_mw_kstr(&r.w, map[k].key, argv[i]);
        } else {
            double d;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                cli_fail("'%s' is not a number", argv[i]);
                goto fail;
            }
            if (map[k].kind == 1 && d == (double)(long long)d) nmzp_mw_kint(&r.w, map[k].key, (long long)d);
            else nmzp_mw_kfloat(&r.w, map[k].key, d);
        }
    }
    if (!seed_given) nmzp_mw_kint(&r.w, "seed", (long long)seed); /* (the server's own default is fixed) */
    cli_json_int("seed", (long long)seed);
    if (n_stops) {
        nmzp_mw_key(&r.w, "stop");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_stops; k++) nmzp_mw_str(&r.w, stops[k]);
        nmzp_mw_end_arr(&r.w);
    }
    device_arg(st, &r.w);
    cli_catch_ctrl_c(1); /* Ctrl-C stops the generation (the client sends ABORT), not the program */
    if (remote_client(st)) remote_client(st)->interrupt = &cli_ctrl_c;
    if (stream) { /* the text as the server produces it, as a download's DATA frames */
        nmzp_client *c = remote_client(st);
        nmzp_val *head = NULL;
        nmzp_error e;
        r_stream rs;
        int rc2;
        nmzp_mw_end_map(&r.w);
        rs.head = &head;
        rs.prime = continuation ? NULL : prime;
        memset(&rp, 0, sizeof rp);
        memset(&e, 0, sizeof e); /* no client: e is what rp.e reports below (as remote_call) */
        if (!c) snprintf(e.message, sizeof e.message, "%s", st->remote.no_login ? "" : "out of memory");
        rc2 = c ? nmzp_call_download(c, &r.b, &head, r_piece, &rs, &e) : -1;
        nmzp_buf_free(&r.b);
        if (rc2 == 0 && rs.head) r_stream_begin(&rs); /* nothing generated: the note and the prime still */
        model_source(head, how, sizeof how);
        nmzp_val_free(head);
        if (rc2 == 1 && strstr(e.message, "not a model of items")) { /* an items model: the answer whole */
            stream = 0;
            for (k = 0; k < n_stops; k++) free(stops[k]);
            goto again;
        }
        if (!rs.head || rc2 == 0) printf("\n"); /* after the text */
        if (rc2 != 0 && cli_ctrl_c) { /* stopped: said below */
            k = 0;
            goto done_rc;
        }
        if (rc2 != 0) {
            rp.status = rc2;
            rp.e = e;
            k = server_error(st, &rp);
            goto done_rc;
        }
        if (cli_verbose()) printf("(generated on %s%s, seed %llu)\n", cli_remote_where(st), how, (unsigned long long)seed);
        k = cli_gen_dest_put(&dest, 1, NULL, NULL); /* --run (no --out: the text was the screen's) */
        goto done_rc;
    }
    if (remote_call(st, &r, &rp) != 0) {
        int rc = cli_ctrl_c ? 0 : server_error(st, &rp); /* Ctrl-C: stopped, said below */
        reply_free(&rp);
        k = rc;
        goto done_rc;
    }
    {
        const char *kind = nmzp_get_str(rp.v, "kind");
        long long window = 0;
        size_t n;
        if (nmzp_get_int(rp.v, "window", &window) && window > 0) cli_gen_window_note((int)window);
        if (kind && !strcmp(kind, "items")) {
            const nmzp_val *it = nmzp_get(rp.v, "items");
            for (n = 0; it && n < it->n; n++) {
                int known = 0;
                const char *t = nmzp_get_str(it->items[n], "text") ? nmzp_get_str(it->items[n], "text") : "";
                nmzp_get_bool(it->items[n], "known", &known);
                if (!dest.out) printf("  %2lu. %s%s\n", (unsigned long)n + 1, t, known ? "   (in the training data)" : "");
                size_t pl = continuation && prime && !strncmp(t, prime, strlen(prime)) ? strlen(prime) : 0;
                /* the item as the server gives it, the prime first (--continuation: what follows it) */
                if (cli_gen_dest_put(&dest, (int)n + 1, NULL, t + pl)) break;
            }
            remote_json_val("items", it); /* as locally: {text, known} */
        } else {
            const nmzp_val *tx = nmzp_get(rp.v, "texts");
            size_t skip = continuation && prime ? strlen(prime) : 0;
            for (n = 0; tx && n < tx->n; n++) {
                const char *t = nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "";
                if (strlen(t) >= skip) t += skip; /* --continuation: what follows the prime */
                if (!dest.out) { /* on the screen (--out: in its files) */
                    if (tx->n > 1) printf("--- seed %llu\n", (unsigned long long)(seed + n)); /* as locally */
                    cli_put_text(t, strlen(t));
                    printf("\n");
                }
                if (tx->n == 1) cli_json_str("text", t); /* as locally */
                if (cli_gen_dest_put(&dest, (int)n + 1, NULL, t)) break;
            }
            if (tx && tx->n > 1) {
                cli_json_begin_arr("texts");
                for (n = 0; n < tx->n; n++) {
                    const char *t = nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "";
                    cli_json_begin_obj(NULL);
                    cli_json_int("seed", (long long)(seed + n));
                    cli_json_str("text", strlen(t) >= skip ? t + skip : t);
                    cli_json_end_obj();
                }
                cli_json_end_arr();
            }
        }
        model_source(rp.v, how, sizeof how);
        if (cli_verbose()) printf("(generated on %s%s, seed %llu)\n", cli_remote_where(st), how, (unsigned long long)seed);
    }
    reply_free(&rp);
    k = 0;
done_rc:
    if (cli_ctrl_c) cli_gen_stopped();
    cli_catch_ctrl_c(0);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = NULL;
    if (cli_gen_dest_end(&dest)) k = 1;
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return k;
fail:
    cli_catch_ctrl_c(0);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = NULL;
    cli_gen_dest_end(&dest);
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return 1;
}

/* one sample's outputs, computed on the server: `show sample N` of a server's model, whose structure alone is
 * here. 0 = ok (y holds n_out values) */
int remote_predict_one(cli_state *st, const float *x, int n_in, float *y, int n_out) {
    req r;
    reply rp;
    size_t on = 0;
    const unsigned char *ob;
    begin(&r, "models.predict");
    keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_f32(&r.w, x, (size_t)n_in);
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        server_error(st, &rp);
        reply_free(&rp);
        return 1;
    }
    ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on);
    if (!ob || on < (size_t)n_out * 4) {
        reply_free(&rp);
        return cli_fail("the server's answer has fewer outputs than the model%s", NULL);
    }
    nmzp_f32_read(ob, (size_t)n_out, y);
    reply_free(&rp);
    return 0;
}

/* show gates, show attention of a server's model: the server computes the library's statistics over the text
 * (text NULL: chars from character `from` of the model's training data, the dataset its job trained on, 0 = the
 * server's default) and answers the numbers; they fill the library's structs, so the views print as they do
 * for a model here. *n: the characters; dataset: the training data's name ("" for a text) */
static int inspect_call(cli_state *st, const char *op, const char *text, long from, long chars, int layer_n,
                        int head_n, reply *rp, int *n, char *dataset, size_t dn) {
    req r;
    long long c = 0;
    if (need_cap(st, "model-inspect", op[7] == 'g' ? "show gates" : "show attention")) return 1;
    begin(&r, op);
    keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (text) {
        nmzp_mw_kstr(&r.w, "text", text);
    } else {
        if (from) nmzp_mw_kint(&r.w, "from", from);
        if (chars) nmzp_mw_kint(&r.w, "chars", chars);
    }
    if (layer_n) nmzp_mw_kint(&r.w, "layer", layer_n);
    if (head_n) nmzp_mw_kint(&r.w, "head", head_n);
    device_arg(st, &r.w);
    if (remote_call(st, &r, rp) != 0) {
        int rc = server_error(st, rp);
        reply_free(rp);
        return rc ? rc : 1;
    }
    if (!nmzp_get_int(rp->v, "characters", &c)) nmzp_get_int(rp->v, "tokens", &c); /* the text's length in its units */
    *n = (int)c;
    snprintf(dataset, dn, "%s", nmzp_get_str(rp->v, "dataset") ? nmzp_get_str(rp->v, "dataset") : "");
    return 0;
}

/* a list of numbers of the answer into a new array of n (1 = it is not that) */
static int doubles(const nmzp_val *a, size_t n, double **out) {
    size_t i;
    *out = NULL;
    if (!a || a->type != NMZP_ARRAY || a->n != n || !(*out = calloc(n ? n : 1, sizeof **out))) return 1;
    for (i = 0; i < n; i++) nmzp_num(a->items[i], &(*out)[i]);
    return 0;
}

int remote_gate_stats(cli_state *st, const char *text, long from, long chars, nmz_gate_stats *out, int *n,
                      char *dataset, size_t dn) {
    reply rp;
    const nmzp_val *ls;
    size_t i;
    int k, b, bad = 0;
    memset(out, 0, sizeof *out);
    if (inspect_call(st, "models.gates", text, from, chars, 0, 0, &rp, n, dataset, dn)) return 1;
    ls = nmzp_get(rp.v, "layers");
    if (!ls || ls->type != NMZP_ARRAY || !(out->layers = calloc(ls->n ? ls->n : 1, sizeof *out->layers))) bad = 1;
    for (i = 0; !bad && i < ls->n; i++) {
        nmz_gate_layer *a = &out->layers[out->n++];
        const nmzp_val *l = ls->items[i], *h = nmzp_get(l, "hist");
        long long v = 0;
        int lstm = 0;
        nmzp_get_int(l, "layer", &v);
        a->layer = (int)v;
        nmzp_get_bool(l, "lstm", &lstm);
        a->lstm = lstm;
        nmzp_get_int(l, "units", &v);
        a->units = (int)v;
        nmzp_get_int(l, "steps", &v);
        a->steps = (long)v;
        bad = a->units < 1 || doubles(nmzp_get(l, "sums"), (size_t)4 * (size_t)a->units, &a->unit_sum) || !h ||
              h->type != NMZP_ARRAY || h->n != 4;
        for (k = 0; !bad && k < 4; k++)
            for (b = 0; b < 4; b++) {
                long long x = 0;
                nmzp_int(nmzp_at(h->items[k], (size_t)b), &x);
                a->hist[k][b] = (long)x;
            }
    }
    reply_free(&rp);
    if (bad) {
        nmz_gate_stats_free(out);
        return cli_fail("the server's gate statistics cannot be read%s", NULL);
    }
    return 0;
}

int remote_attention_stats(cli_state *st, const char *text, long from, long chars, int layer_n, int head_n,
                           nmz_attn_stats *out, int **ids, int *n, char *dataset, size_t dn) {
    reply rp;
    const nmzp_val *ls, *iv;
    const unsigned char *wb;
    size_t i, wn = 0;
    long long v = 0;
    int bad = 0;
    memset(out, 0, sizeof *out);
    *ids = NULL;
    if (inspect_call(st, "models.attention", text, from, chars, layer_n, head_n, &rp, n, dataset, dn)) return 1;
    nmzp_get_int(rp.v, "window", &v);
    out->window = (int)v;
    nmzp_get_int(rp.v, "heads", &v);
    out->heads = (int)v;
    iv = nmzp_get(rp.v, "ids");
    ls = nmzp_get(rp.v, "layers");
    out->T = iv && iv->type == NMZP_ARRAY ? (int)iv->n : 0;
    if (!out->T || !ls || ls->type != NMZP_ARRAY || !(*ids = calloc((size_t)out->T, sizeof **ids)) ||
        !(out->layers = calloc(ls->n ? ls->n : 1, sizeof *out->layers)))
        bad = 1;
    for (i = 0; !bad && i < (size_t)out->T; i++) {
        long long x = 0;
        nmzp_int(iv->items[i], &x);
        (*ids)[i] = (int)x;
    }
    if (!bad && (wb = nmzp_bin(nmzp_get(rp.v, "weights"), &wn)) != NULL) {
        size_t tt = (size_t)out->T * (size_t)out->T;
        if (wn != tt * 4 || !(out->weights = malloc(tt * sizeof *out->weights))) bad = 1;
        else nmzp_f32_read(wb, tt, out->weights);
    }
    for (i = 0; !bad && i < ls->n; i++) {
        nmz_attn_layer *a = &out->layers[out->n++];
        const nmzp_val *l = ls->items[i];
        size_t hp;
        nmzp_get_int(l, "layer", &v);
        a->layer = (int)v;
        nmzp_get_int(l, "heads", &v);
        a->heads = (int)v;
        nmzp_get_int(l, "queries", &v);
        a->queries = (long)v;
        hp = (size_t)(a->heads > 0 ? a->heads : 0) * NMZ_ATTN_PATTERNS;
        bad = a->heads < 1 || doubles(nmzp_get(l, "mass"), hp, &a->mass) || doubles(nmzp_get(l, "base"), hp, &a->base) ||
              doubles(nmzp_get(l, "entropy"), (size_t)a->heads, &a->entropy) ||
              doubles(nmzp_get(l, "top"), (size_t)a->heads, &a->top);
    }
    reply_free(&rp);
    if (bad) {
        nmz_attn_stats_free(out);
        free(*ids);
        *ids = NULL;
        return cli_fail("the server's attention statistics cannot be read%s", NULL);
    }
    return 0;
}
