/* remote.c — the program's remote mode: the same
 * commands against a neuromz-server over the NeuroMZ protocol.
 *
 *   client.conf (Linux ~/.config/neuromz/client.conf, Windows
 *   %APPDATA%\NeuroMZ\client.conf, or $NEUROMZ_CLIENT_CONFIG):
 *
 *     default = gpu            # the profile used without --profile
 *     [local]
 *     mode = local
 *     [gpu]
 *     host = 192.168.1.20      # host[:port] (not a URL)
 *     port = 6769
 *     token = nmz_...
 *     save = server            # or client
 *     [work]
 *     host = 192.168.1.20
 *     user = alice             # a password login instead of a token
 *     password_command = pass show neuromz/alice   # or password_env = VAR, or a prompt
 *     project = forecasts      # the project requests act in (default: the user's own)
 *
 * The password itself is never in client.conf: it comes from
 * password_command (the first line it prints), the variable password_env
 * names (NEUROMZ_PASSWORD by default) or a prompt on the terminal. `project
 * use NAME` remembers a project per profile in client.state beside
 * client.conf; --project and NEUROMZ_PROJECT come first.
 *
 * The current model is a model on the server: `new` creates it there (the
 * server explains it, with the library's words), `load FILE` uploads a
 * file, `save FILE` downloads it. `train`, `test`, `predict`, `generate` and
 * `trace` compute on the server; a local data file is uploaded once (named
 * by its SHA-256, so the same file is never sent twice). `show` downloads
 * the model and shows it with the program's own views. Every command says
 * which server it used. The NeuroMZ protocol (PROTOCOL.md): one connection, the token
 * proved in the handshake and never sent, files in chunks with their
 * SHA-256, the training progress pushed by the server; no TLS yet (an SSH
 * tunnel or a VPN beyond a trusted network). */
#include "cli.h"

#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define detach_write _write
#else
#include <unistd.h>
#define detach_write write
#endif

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------------------ commands */

static void gpu_driver_arg(cli_state *st, nmzp_mw *w) {
    static int noted;
    if (st->remote.gpu_driver[0]) { /* --gpu-driver / gpu_driver: a server with gpu-driver takes it */
        nmzp_client *c = remote_client(st);
        if (c && nmzp_client_has(c, "gpu-driver")) nmzp_mw_kstr(w, "gpu_driver", st->remote.gpu_driver);
        else if (!noted++)
            fprintf(stderr, "note: %s runs %s, which has no gpu_driver choice (no capability gpu-driver): it computes "
                            "with its own\n",
                    cli_remote_where(st), cli_server_build(st));
    }
}

void device_arg(cli_state *st, nmzp_mw *w) {
    if (st->device_set) nmzp_mw_kstr(w, "device", st->device);
    gpu_driver_arg(st, w);
}

/* a model's summary from a server's answer (models.create, models.grow), as `new` prints it locally */
void remote_print_summary(const nmzp_val *v) {
    const nmzp_val *m = nmzp_get(v, "model"), *ly = nmzp_get(m, "layers");
    long long params = 0;
    size_t k;
    nmzp_get_int(m, "params", &params);
    if (nmzp_get_str(v, "line")) { /* a text model: its one line, as locally */
        cli_print_text_line(nmzp_get_str(v, "line"), params);
        cli_json_int("params", params);
        cli_json_str("loss", nmzp_get_str(m, "loss"));
    } else if (ly && ly->type == NMZP_ARRAY) { /* the same two lines as locally */
        const char **descs = calloc(ly->n + 1, sizeof *descs), **types = calloc(ly->n + 1, sizeof *types);
        for (k = 0; descs && types && k < ly->n; k++) {
            descs[k] = nmzp_get_str(ly->items[k], "description");
            types[k] = nmzp_get_str(ly->items[k], "type");
        }
        if (descs && types)
            cli_print_new_summary(descs, types, (int)ly->n, params, nmzp_get_str(m, "loss"),
                                  nmzp_get_str(nmzp_get(m, "config"), "summary"));
        free(descs);
        free(types);
    }
}

static int r_new(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    char name[80] = "", ds[96];
    int i, rc = 1, overwrite = 0, named = 0;
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--diffusion") && need_cap(st, "diffusion", "new --diffusion")) return 1;
    begin(&r, "models.create");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--name") && i + 1 < argc) {
            snprintf(name, sizeof name, "%s", argv[++i]);
            named = 1;
        } else if (!strcmp(a, "--overwrite")) { /* a rerun replaces the model of that name */
            overwrite = 1;
        } else if (!strcmp(a, "--vocab") && i + 1 < argc && strcmp(argv[i + 1], "ascii")) { /* the file goes to the server */
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) goto out;
            nmzp_mw_str(&r.w, "--vocab");
            nmzp_mw_str(&r.w, ds);
        } else if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : cli_opt_value(argc, argv, &i);
            if (!v || cli_device_set(st, v, 1)) goto out;
        } else {
            nmzp_mw_str(&r.w, a);
        }
    }
    nmzp_mw_end_arr(&r.w);
    if (!name[0]) {
        if (st->output) name_from_file(st->output, name, sizeof name);
        else random_name(name, sizeof name, "model");
    }
    if (!nmzp_name_valid(name)) {
        cli_fail("'%s' is not a valid model name (letters, digits, . _ -; at most 64)", name);
        goto out;
    }
    nmzp_mw_kstr(&r.w, "name", name);
    if (overwrite) nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (named) nmzp_mw_kstr(&r.w, "save", "server"); /* a model with a name is the server's from the start */
    else if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (remote_call(st, &r, &rp) == 0) {
        const nmzp_val *ex = nmzp_get(rp.v, "explanation"), *m = nmzp_get(rp.v, "model");
        size_t k;
        for (k = 0; cli_explain() && ex && k < ex->n; k++) /* the reasons: --explain */
            printf("%s\n", nmzp_str(ex->items[k]) ? nmzp_str(ex->items[k]) : "");
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.from_file[0] = '\0';
        st->remote.fetched = 0;
        remote_print_summary(rp.v);
        if (nmzp_get_str(m, "storage") && !strcmp(nmzp_get_str(m, "storage"), "client"))
            printf("(model %s is kept for this client: `save FILE` keeps it)\n", name);
        else if (cli_verbose())
            printf("(built on %s as model %s, kept in the server's model store)\n", cli_remote_where(st), name);
        cli_json_str("name", name);
        rc = 0;
    } else {
        rc = server_error(st, &rp);
    }
    reply_free(&rp);
    return rc;
out:
    nmzp_buf_free(&r.b);
    return rc;
}

/* the reply of a models.describe kept for the command that follows `-m NAME` (one describe less) */
static void keep_info(cli_state *st, reply *rp) {
    nmzp_val_free((nmzp_val *)st->remote.info);
    st->remote.info = NULL;
    if (st->oneshot && !st->interactive) {
        st->remote.info = rp->v;
        snprintf(st->remote.info_model, sizeof st->remote.info_model, "%s", st->remote.model);
        rp->v = NULL;
    }
}

/* load FILE uploads it as the model named after it; a server that holds that exact content under that name
 * already (its upload_sha256, capability model-dedupe) keeps it: no upload, no new version */
static int r_load_file(cli_state *st, const char *file) {
    char name[80], hex[65];
    req r;
    reply rp;
    long long version = 0;
    nmzp_client *c;
    name_from_file(file, name, sizeof name);
    if (remote_file_sha256(file, hex)) return cli_fail_file(NULL, file);
    if (fetch_caps(st)) return 1;
    c = remote_client(st);
    if (c && nmzp_client_has(c, "model-dedupe")) {
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", name);
        if (remote_call(st, &r, &rp) == 0) {
            const char *had = nmzp_get_str(rp.v, "upload_sha256");
            if (had && !strcmp(had, hex)) { /* the same file: use it as it is */
                nmzp_get_int(rp.v, "version", &version);
                snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
                snprintf(st->remote.from_file, sizeof st->remote.from_file, "%s", file);
                st->remote.fetched = 0;
                if (cli_verbose())
                    printf("Using model %s on %s: the same file as %s (version %lld, not uploaded again).\n", name,
                           cli_remote_where(st), file, version);
                else if (!st->oneshot)
                    printf("Loaded %s as model %s (on the server already, version %lld)\n", file, name, version);
                cli_json_str("file", file);
                cli_json_str("name", name);
                cli_json_int("version", version);
                cli_json_bool("uploaded", 0);
                keep_info(st, &rp);
                reply_free(&rp);
                return 0;
            }
        }
        reply_free(&rp);
    }
    { /* the file as it is read: the program never holds it whole */
        const long long n = cli_file_size(file);
        FILE *in = n >= 0 ? cli_fopen(file, "rb") : NULL;
        if (!in) return cli_fail_file(NULL, file);
        begin(&r, "models.upload");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kstr(&r.w, "save", st->remote.save[0] ? st->remote.save : "server");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        upload_file(st, &r, in, n, &rp);
        fclose(in);
    }
    if (rp.status != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_get_int(nmzp_get(rp.v, "model"), "version", &version);
    reply_free(&rp);
    snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
    snprintf(st->remote.from_file, sizeof st->remote.from_file, "%s", file);
    st->remote.fetched = 0;
    if (cli_verbose()) printf("Uploaded %s to %s as model %s (version %lld).\n", file, cli_remote_where(st), name, version);
    else if (!st->oneshot) printf("Loaded %s as model %s (uploaded, version %lld)\n", file, name, version);
    cli_json_str("file", file);
    cli_json_str("name", name);
    cli_json_int("version", version);
    cli_json_bool("uploaded", 1);
    return 0;
}

/* NAME, or NAME@LABEL: a saved version */
static int remote_model_name_valid(const char *s) {
    const char *at = strchr(s, '@');
    char base[65];
    if (!at) return nmzp_name_valid(s);
    if (at == s || strchr(at + 1, '@') || strlen(s) > 64) return 0;
    snprintf(base, sizeof base, "%.*s", (int)(at - s), s);
    return nmzp_name_valid(base) && nmzp_name_valid(at + 1);
}

static int r_load(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    long long p = 0, v = 0;
    if (argc != 2) return cli_fail("usage: load FILE (uploads it) | load NAME (a model on the server)%s", NULL);
    if (cli_file_exists(argv[1])) return r_load_file(st, argv[1]);
    if (!remote_model_name_valid(argv[1])) {
        char *abs = cli_abspath(argv[1]);
        cli_fail_hint("no file %s", abs ? abs : argv[1], "a model on the server is named by letters, digits, . _ -");
        free(abs);
        return 1;
    }
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", argv[1]);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    snprintf(st->remote.model, sizeof st->remote.model, "%s", argv[1]);
    st->remote.from_file[0] = '\0';
    st->remote.fetched = 0;
    nmzp_get_int(rp.v, "params", &p);
    nmzp_get_int(rp.v, "version", &v);
    if (cli_verbose()) printf("Using model %s on %s (%lld parameters, version %lld).\n", argv[1], cli_remote_where(st), p, v);
    else if (!st->oneshot) printf("Loaded model %s (%lld parameters, version %lld)\n", argv[1], p, v);
    cli_json_str("name", argv[1]);
    cli_json_int("version", v);
    cli_json_int("params", p);
    keep_info(st, &rp);
    reply_free(&rp);
    return 0;
}

/* save: the model downloaded into FILE.part as its pieces arrive (the program's memory does not grow with the
 * model), then checked whole (the SHA-256 the server gave) and named FILE. A download that broke off goes on from
 * what FILE.part holds, now (up to three times) or in a later save of the same model; a part of another version
 * is found by the hash, and the model is downloaded again from its start. */
typedef struct part_sink {
    FILE *f;
    long long n;
} part_sink;

static int part_write(void *user, const void *p, size_t n) {
    part_sink *s = user;
    if (fwrite(p, 1, n, s->f) != n) return -1;
    s->n += (long long)n;
    return 0;
}

/* the SHA-256 of a file as it is now, read whole (not through the hash cache: a part is rewritten within a
 * second, with the same size); 0 = read */
static int part_sha256(const char *path, char hex[65]) {
    unsigned char buf[1 << 16], d[32];
    nmzp_sha256 sh;
    size_t got;
    int bad;
    FILE *f = cli_fopen(path, "rb");
    if (!f) return -1;
    nmzp_sha256_init(&sh);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) nmzp_sha256_update(&sh, buf, got);
    bad = ferror(f);
    fclose(f);
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    return bad ? -1 : 0;
}

static int r_save(cli_state *st, int argc, char **argv) {
    char file[1024], part[1100], sha[65] = "", got[65];
    req r;
    reply rp;
    part_sink sink;
    int i, slim = 0, attempt, restarted = 0, resume;
    long long size = 0;
    const char *path = NULL;
    if (!need_model(st)) return 1;
    for (i = 1; i < argc; i++) { /* save [FILE] [--no-optimizer], in any order */
        if (!strcmp(argv[i], "--no-optimizer")) slim = 1;
        else if (!path && !cli_is_option(argv[i])) path = argv[i];
        else return cli_fail("usage: save [FILE] [--no-optimizer] (downloads the model from the server)%s", NULL);
    }
    if (path) snprintf(file, sizeof file, "%s", path);
    else snprintf(file, sizeof file, "%s.nmz", st->remote.model);
    snprintf(part, sizeof part, "%s.part", file);
    if (fetch_caps(st)) return 1;
    resume = nmzp_client_has(remote_client(st), "download-resume");
    memset(&rp, 0, sizeof rp);
    for (attempt = 0;; attempt++) {
        long long have = resume ? cli_file_size(part) : -1;
        sink.n = have > 0 ? have : 0;
        if (!(sink.f = cli_fopen(part, sink.n ? "ab" : "wb"))) return cli_fail("cannot write %s", part);
        begin(&r, "models.download");
        nmzp_mw_kstr(&r.w, "name", st->remote.model);
        if (slim) nmzp_mw_kbool(&r.w, "optimizer", 0); /* the server leaves the optimizer state out */
        if (sink.n) nmzp_mw_kint(&r.w, "offset", sink.n); /* the rest of what a download began */
        if (sink.n) printf("(resuming the download of %s at %.1f MiB)\n", st->remote.model, sink.n / 1048576.0);
        reply_free(&rp);
        i = remote_download_to(st, &r, part_write, &sink, &rp);
        if (fclose(sink.f)) i = -1;
        if (rp.v && nmzp_get_str(rp.v, "sha256")) snprintf(sha, sizeof sha, "%s", nmzp_get_str(rp.v, "sha256"));
        if (rp.v) nmzp_get_int(rp.v, "size", &size);
        if (i == 0) {
            if (!part_sha256(part, got) && !strcmp(got, sha) && cli_file_size(part) == size) break; /* whole */
            if (restarted) { /* the second time from the start: not a part of another version */
                reply_free(&rp);
                return cli_fail("the downloaded model is not the one the server described (its SHA-256 differs): "
                                "`save` again%s", NULL);
            }
            cli_remove_file(part); /* a part of another version: from the start */
            printf("(%s held part of another version of the model: downloading it from the start)\n", part);
            restarted = 1;
            continue;
        }
        if (rp.status == 1 && sink.n && !strcmp(rp.e.name, "bad_request") && strstr(rp.e.message, "offset")) {
            cli_remove_file(part); /* a part longer than this version's file: from the start */
            printf("(%s held part of another version of the model: downloading it from the start)\n", part);
            if (!restarted++) continue;
        }
        if (rp.status >= 0 || !resume || attempt == 3) { /* the server's answer, or no more tries: the part stays */
            int rc = server_error(st, &rp);
            reply_free(&rp);
            return rc;
        }
        fprintf(stderr, "(the download of %s broke off at %.1f MiB: %s; asking for the rest)\n", st->remote.model,
                sink.n / 1048576.0, rp.e.message);
        cli_sleep_ms(2000 * (attempt + 1));
    }
    reply_free(&rp);
    if (cli_replace_file(part, file)) return cli_fail("cannot write %s", file);
    {
        char sz[32];
        printf("Saved model %s to %s (%s%s)\n", st->remote.model, file, cli_fmt_size(size, sz, sizeof sz),
               slim ? ", without the optimizer state" : "");
        cli_json_str("name", st->remote.model);
        cli_json_file(file);
        cli_json_bool("optimizer", !slim);
    }
    return 0;
}

/* -------------------------------------------------------------- train */

static double num_or_nan(const nmzp_val *j, const char *k) {
    double d;
    return nmzp_get_num(j, k, &d) ? d : NAN;
}

/* a running training job's progress on the line: EPOCH (the one running), what it is at (a server with job-phases
 * says: training, evaluating, validating, saving; an older one, the mini-batches) */
static void prog_train(cli_prog *p, long epoch, const nmzp_val *m) {
    const char *phase = nmzp_get_str(m, "phase");
    long long b = 0, bs = 0, d = 0, t = 0;
    nmzp_get_int(m, "batch", &b);
    nmzp_get_int(m, "batches", &bs);
    if (phase && strcmp(phase, "training")) {
        nmzp_get_int(m, "phase_done", &d);
        nmzp_get_int(m, "phase_total", &t);
        cli_prog_phase(p, epoch, phase, d, t);
    } else {
        cli_prog_batch(p, epoch, (long)b, (long)bs);
    }
}

static int on_event(void *user, const char *event, long long seq, const nmzp_val *j) {
    follow *s = (follow *)user;
    (void)seq;
    if (cli_timing_on()) {
        const char *state = nmzp_get_str(j, "state");
        long long ep = 0;
        nmzp_get_int(j, "epoch", &ep);
        cli_timing("event %s%s%s (epoch %lld)", event, state ? " " : "", state ? state : "", ep);
    }
    if (!strcmp(event, "end")) {
        const nmzp_val *res = nmzp_get(j, "result"), *err = nmzp_get(j, "error");
        snprintf(s->state, sizeof s->state, "%s", nmzp_get_str(j, "state") ? nmzp_get_str(j, "state") : "?");
        snprintf(s->out, sizeof s->out, "%s", nmzp_get_str(j, "output_model") ? nmzp_get_str(j, "output_model") : "");
        snprintf(s->err_name, sizeof s->err_name, "%s", nmzp_get_str(err, "name") ? nmzp_get_str(err, "name") : "");
        snprintf(s->err_msg, sizeof s->err_msg, "%s", nmzp_get_str(err, "message") ? nmzp_get_str(err, "message") : "");
        snprintf(s->type, sizeof s->type, "%s", nmzp_get_str(j, "type") ? nmzp_get_str(j, "type") : "train");
        snprintf(s->model, sizeof s->model, "%s", nmzp_get_str(j, "model") ? nmzp_get_str(j, "model") : "?");
        snprintf(s->dataset, sizeof s->dataset, "%s", nmzp_get_str(j, "dataset") ? nmzp_get_str(j, "dataset") : "?");
        if (!s->max_epochs) {
            long long me = 0;
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &me)) s->max_epochs = (int)me;
        }
        if (!nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &s->secs)) s->secs = -1; /* (also long finished) */
        nmzp_get_int(res, "epochs", &s->epochs);
        nmzp_get_int(res, "best_epoch", &s->best);
        s->loss = num_or_nan(res, "loss");
        s->acc = num_or_nan(res, "accuracy");
        s->vloss = num_or_nan(res, "val_loss");
        s->vacc = num_or_nan(res, "val_accuracy");
        s->psnr = num_or_nan(res, "psnr");
        s->vpsnr = num_or_nan(res, "val_psnr");
        nmzp_get_bool(res, "converged", &s->converged);
        s->has_early = nmzp_get_bool(res, "early_stopped", &s->early); /* an older server does not say */
        nmzp_get_bool(res, "measured_in_training", &s->in_training); /* (2.3.0) */
        nmzp_get_int(res, "norm_fit_rows", &s->norm_fit_rows);
        nmzp_get_int(res, "train_samples", &s->n_train);
        nmzp_get_int(res, "val_samples", &s->n_val);
        nmzp_get_bool(res, "val_random", &s->val_random);
        s->target = num_or_nan(res, "target_loss");
        nmzp_get_int(res, "batch_size", &s->batch);
        nmzp_get_int(res, "accumulate", &s->accumulate);
        if (!nmzp_get_num(j, "gpu_memory_peak_mb", &s->peak)) s->peak = 0;
        if (res && res->type == NMZP_MAP) {
            nmzp_mw w;
            nmzp_buf_free(&s->result);
            nmzp_buf_init(&s->result);
            nmzp_mw_init(&w, &s->result);
            nmzp_mw_val(&w, res);
            nmzp_mw_done(&w);
        }
        s->ended = 1;
        return 0;
    }
    if (!strcmp(event, "state")) {
        const char *state = nmzp_get_str(j, "state"), *cfg = nmzp_get_str(j, "config");
        if (state && !strcmp(state, "preparing") && !s->quiet && cli_verbose()) {
            printf("  preparing: reading the model and the data\n");
        } else if (state && !strcmp(state, "running") && !s->quiet) {
            long long e = 0;
            double su = 0;
            char setup[48] = "";
            if (nmzp_get_num(j, "setup_s", &su)) snprintf(setup, sizeof setup, " (after %s of setup)", CLI_DUR(su));
            if (cli_verbose())
                printf("  running on device %s%s%s%s\n", nmzp_get_str(j, "device") ? nmzp_get_str(j, "device") : "?", setup,
                       cfg ? ": " : "", cfg ? cfg : "");
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &e)) s->max_epochs = s->line.max_epochs = (int)e;
            s->ran = 1;
        } else if (state && !strcmp(state, "queued") && s->ran && !s->quiet) {
            cli_prog_end(&s->line);
            printf("  waiting again: out of GPU memory beside other jobs; it runs again when the GPU is free\n");
        } else if (state && !strcmp(state, "held") && !s->held) { /* a batch's job past the queue's limits */
            s->held = 1;
            if (!s->quiet) printf("  held %s\n", nmzp_get_str(j, "waiting") ? nmzp_get_str(j, "waiting") : "for room in the queue");
        } else if (state && !strcmp(state, "queued") && s->held && !s->ran && !s->quiet) {
            printf("  queued: it has its place in the queue now\n");
            s->held = 0;
        }
    } else if (!strcmp(event, "batch") && !s->quiet) { /* live, a few a second: the epoch running, and its phase */
        long long ep = 0;
        nmzp_get_int(j, "epoch", &ep);
        s->line.loss = num_or_nan(j, "loss");
        prog_train(&s->line, (long)ep, j);
    } else if (!strcmp(event, "epoch") && !s->quiet) {
        nmz_epoch_info info;
        long long v;
        int b = 0;
        memset(&info, 0, sizeof info);
        info.epoch = nmzp_get_int(j, "epoch", &v) ? (int)v : 0;
        info.loss = num_or_nan(j, "loss");
        info.accuracy = num_or_nan(j, "accuracy");
        info.val_loss = num_or_nan(j, "val_loss");
        info.val_accuracy = num_or_nan(j, "val_accuracy");
        info.psnr = num_or_nan(j, "psnr");
        info.val_psnr = num_or_nan(j, "val_psnr");
        info.learning_rate = (float)num_or_nan(j, "learning_rate");
        info.clipped_batches = nmzp_get_int(j, "clipped_batches", &v) ? (int)v : 0;
        if (nmzp_get_bool(j, "improved", &b)) info.improved = b;
        if (nmzp_get_bool(j, "measured_in_training", &b)) info.measured_in_training = b;
        s->has_val = s->line.has_val = !isnan(info.val_loss);
        { /* each output's AUC and accuracy on the validation split */
            const nmzp_val *au = nmzp_get(j, "val_auc"), *ac = nmzp_get(j, "val_output_accuracy");
            size_t q;
            if (au && au->n) {
                info.n_val_auc = au->n < 64 ? (int)au->n : 64;
                for (q = 0; q < (size_t)info.n_val_auc; q++) {
                    double av = NAN, cv = NAN;
                    s->ev_auc[q] = nmzp_num(au->items[q], &av) ? av : NAN;
                    s->ev_acc[q] = ac && q < ac->n && nmzp_num(ac->items[q], &cv) ? cv : NAN;
                }
                info.val_auc = s->ev_auc;
                info.val_output_accuracy = ac ? s->ev_acc : NULL;
            }
        }
        cli_keep_output_metrics(&info, s->auc, s->out_acc, &s->n_auc);
        cli_json_epoch(&info);
        cli_prog_epoch(&s->line, &info);
    }
    if (!strcmp(event, "sample") && s->sample && nmzp_get_str(j, "text") && !cli_json_enabled()) { /* --sample */
        long long ep = 0;
        nmzp_get_int(j, "epoch", &ep);
        printf("  sample after epoch %lld: %s%s\n", ep, s->sample, nmzp_get_str(j, "text"));
        fflush(stdout);
    }
    if (!strcmp(event, "epoch")) { /* the server's collapse warnings, each once, as local training says them */
        const nmzp_val *wa = nmzp_get(j, "warnings");
        size_t q;
        for (q = 0; wa && q < wa->n; q++) {
            const nmzp_val *x = wa->items[q];
            const char *code = nmzp_get_str(x, "code");
            int bit = !code ? 0 : !strcmp(code, "dead_units") ? 1 : !strcmp(code, "constant_output") ? 2
                                                                  : !strcmp(code, "large_preactivation") ? 4 : 0;
            double v = 0;
            if (!bit || (s->warned & bit)) continue;
            s->warned |= bit;
            nmzp_get_num(x, "value", &v);
            cli_prog_end(&s->line);
            {
                long long a = 0, b = 0, layer = 0, ep = 0;
                nmzp_get_int(x, "units", &a);
                nmzp_get_int(x, "relu_units", &b);
                nmzp_get_int(x, "layer", &layer);
                nmzp_get_int(x, "epoch", &ep);
                cli_warn_collapse(bit, (int)a, (int)b, (int)layer, v, (int)ep);
            }
        }
    }
    fflush(stdout);
    return 0;
}

/* training options without a value (the rest take one) */
static int takes_value(const char *opt) {
    static const char *const bare[] = {"--shuffle", "--no-shuffle", "--carry", "--no-carry", "--decay-all", NULL};
    int k;
    for (k = 0; bare[k]; k++)
        if (!strcmp(bare[k], opt)) return 0;
    return 1;
}

/* connected, so the WELCOME's capabilities are known; 0 = ok */
int fetch_caps(cli_state *st) {
    nmzp_client *c = remote_client(st);
    nmzp_error e;
    if (!c) return 1;
    if (c->connected) return 0;
    if (nmzp_client_connect(c, &e) != 0) {
        fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), e.message);
        return 1;
    }
    return 0;
}

/* the capabilities this program uses (PROTOCOL §16.1), the ones a server's configuration decides
 * (trace, server-paths, the users mode's) left out: what an older server lacks */
static const char *const k_known_caps[] = {
    "events",         "generate",         "f32",          "paging",          "heartbeat",         "settings",
    "retention",      "persistent-jobs",  "batches",      "datasets-nmzd",   "data-columns",      "data-windows",
    "train-datasets", "predict-jobs",     "importance-jobs", "gpu-release",  "jobs-delete",       "job-preparing",
    "upload-resume",  "importance-outputs", "data-windows-2", "train-curriculum", "model-queue",   "build-id",
    "gpu-driver",     "nmzd-f64",       "upload-zstd",    "generate-2",      "generate-stream",   "model-cache",
    "train-updates",  "job-phases",     "checkpoint-minutes", "train-plans", "train-accumulate", "train-resume",
    "train-sample",   "test-batch",       "model-copy",     "jobs-prune",      "importance-groups", "output-accuracy",
    "class-match",    "diffusion",
    NULL};

int cli_server_lacks(cli_state *st, char *out, size_t n) {
    nmzp_client *c = remote_client(st);
    size_t w = 0;
    int k, count = 0;
    out[0] = '\0';
    if (!c || !c->connected) return 0;
    for (k = 0; k_known_caps[k]; k++)
        if (!nmzp_client_has(c, k_known_caps[k]) && w + strlen(k_known_caps[k]) + 3 < n) {
            w += (size_t)snprintf(out + w, n - w, "%s%s", count ? ", " : "", k_known_caps[k]);
            count++;
        }
    return count;
}

/* the server's program and build, asked once (server.capabilities "build"); a server older
 * than build ids is named by its version alone */
const char *cli_server_build(cli_state *st) {
    cli_remote *rm = &st->remote;
    nmzp_client *c = remote_client(st);
    if (!rm->server_build[0] && c && c->connected) {
        req r;
        reply rp;
        const char *b = NULL;
        begin(&r, "server.capabilities");
        if (remote_call(st, &r, &rp) == 0) b = nmzp_get_str(rp.v, "build");
        snprintf(rm->server_build, sizeof rm->server_build, "%s %s, %s%.48s", c->server[0] ? c->server : "neuromz-server",
                 c->server_version, b ? "build " : "build not reported (older than build ids)", b ? b : "");
        reply_free(&rp);
    }
    return rm->server_build[0] ? rm->server_build : "an unknown server";
}

/* the server can do it (a capability, PROTOCOL §16), or a clear error naming its build and what it lacks */
int need_cap(cli_state *st, const char *cap, const char *what) {
    nmzp_client *c = remote_client(st);
    if (c && c->connected && !nmzp_client_has(c, cap)) {
        char lacks[600];
        cli_server_lacks(st, lacks, sizeof lacks);
        fprintf(stderr, "error: %s cannot do %s (no capability %s: it runs %s)\nhint: update the server, or use "
                        "--profile local%s%s\n",
                cli_remote_where(st), what, cap, cli_server_build(st), cli_verbose() ? "; it lacks: " : "",
                cli_verbose() ? lacks : "");
        return 1;
    }
    return 0;
}

/* 1 when the server lacks CAP (nothing printed): a feature that is left out on an older server */
static int need_cap_quiet(cli_state *st, const char *cap) {
    nmzp_client *c = remote_client(st);
    if (c && fetch_caps(st)) return 1;
    return c && c->connected && !nmzp_client_has(c, cap);
}

void remote_show_heading(cli_state *st) {
    const char *name = st->remote.model, *at = strchr(name, '@');
    size_t base = at ? (size_t)(at - name) : strlen(name);
    char cursor[80] = "";
    int n = 0, more = 0;
    if (at)
        printf("Model %s (a saved version of %.*s, read-only) on %s in project %s, version %ld\n", name, (int)base, name,
               cli_remote_where(st), remote_project(st), st->remote.fetched);
    else
        printf("Model %s on %s in project %s, version %ld\n", name, cli_remote_where(st), remote_project(st),
               st->remote.fetched);
    if (need_cap_quiet(st, "model-versions")) return; /* a server without saved versions */
    do { /* the saved versions: the models named NAME@LABEL */
        req r;
        reply rp;
        const nmzp_val *it;
        size_t i;
        begin(&r, "models.list");
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (remote_call(st, &r, &rp)) {
            reply_free(&rp);
            return; /* the model is shown without them */
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) {
            const char *v = nmzp_get_str(it->items[i], "name");
            long long ver = 0;
            if (!v || strncmp(v, name, base) || v[base] != '@') continue;
            nmzp_get_int(it->items[i], "version", &ver);
            if (n < 12) printf("%s%s (v%lld)", n ? ", " : "  saved versions  ", v, ver);
            else more++;
            n++;
        }
        snprintf(cursor, sizeof cursor, "%s", nmzp_get_str(rp.v, "next") ? nmzp_get_str(rp.v, "next") : "");
        reply_free(&rp);
    } while (cursor[0]);
    if (more) printf(" and %d more (`models` lists them)", more);
    if (n) printf("\n");
    else printf("  saved versions  none (`train ... --as LABEL` saves one as %.*s@LABEL)\n", (int)base, name);
}

/* the columns and windows of a request (PROTOCOL §12.3) */
void put_selection(nmzp_mw *w, const cli_data_opts *d) {
    static const char *const st_names[] = {"none", "same", "diff"};
    if (d->inputs) nmzp_mw_kstr(w, "inputs", d->inputs);
    if (d->targets) nmzp_mw_kstr(w, "targets", d->targets);
    if (d->resize) nmzp_mw_kbool(w, "resize", 1);
    if (d->noise > 0) nmzp_mw_kfloat(w, "noise", d->noise); /* an image-output model's noisy inputs */
    if (d->noise > 0 || d->diffusion) nmzp_mw_kint(w, "noise_seed", (long long)d->noise_seed); /* their draws, a diffusion model's */
    if (!d->windowed) return;
    nmzp_mw_key(w, "window");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "size", d->win.window);
    nmzp_mw_kint(w, "stride", d->win.stride);
    nmzp_mw_kint(w, "horizon", d->win.horizon);
    nmzp_mw_kstr(w, "scale", nmz_wscale_name(d->win.scale));
    if (d->win.scale_columns) nmzp_mw_kstr(w, "scale_columns", d->win.scale_columns);
    if (d->win.scale_ref) nmzp_mw_kstr(w, "scale_ref", d->win.scale_ref);
    if (d->win.target_modes) nmzp_mw_kstr(w, "scale_targets", d->win.target_modes); /* M,M,... */
    else nmzp_mw_kstr(w, "scale_targets", st_names[d->win.scale_targets >= 0 && d->win.scale_targets <= 2 ? d->win.scale_targets : 0]);
    if (d->win.series) nmzp_mw_kstr(w, "series", d->win.series);
    if (d->win.has_range) {
        nmzp_mw_key(w, "scale_range");
        nmzp_mw_arr(w);
        nmzp_mw_float(w, d->win.range_lo);
        nmzp_mw_float(w, d->win.range_hi);
        nmzp_mw_end_arr(w);
    }
    if (d->win.scale_only) nmzp_mw_kstr(w, "scale_only", d->win.scale_only);
    if (d->win.rows) nmzp_mw_kstr(w, "rows", d->win.rows);
    if (d->val_rows) nmzp_mw_kstr(w, "val_rows", d->val_rows); /* the validation dataset's */
    nmzp_mw_end_map(w);
}

int selection_caps(cli_state *st, const cli_data_opts *d) {
    if (cli_data_check(d)) return 1;
    if ((d->inputs || d->targets) && need_cap(st, "data-columns", "--inputs/--targets")) return 1;
    if (d->windowed && need_cap(st, "data-windows", "--window")) return 1;
    if (d->windowed && (d->win.has_range || d->win.scale_only || d->win.target_modes || d->win.rows) &&
        need_cap(st, "data-windows-2", "--window-scale minmax:LO,HI, --scale-only, a --scale-targets mode per target or --window-rows"))
        return 1;
    if (d->val_rows && need_cap(st, "val-window-rows", "--val-window-rows"))
        return 1;
    if (d->resize && need_cap(st, "image-text", "--resize"))
        return 1;
    if (d->noise > 0 && need_cap(st, "image-output", "--noise"))
        return 1;
    if (d->diffusion && need_cap(st, "diffusion", "a diffusion model's data"))
        return 1;
    return 0;
}

void keep_alive_arg(cli_state *st, nmzp_mw *w) {
    if (st->remote.keep_alive[0]) nmzp_mw_kstr(w, "keep_alive", st->remote.keep_alive);
}

/* --queue-batch B: the job joins batch B */
static void job_extras(cli_state *st, nmzp_mw *w) {
    if (st->remote.queue_batch[0]) nmzp_mw_kstr(w, "batch", st->remote.queue_batch);
    if (st->remote.tags[0]) { /* --tag T */
        const char *p = st->remote.tags;
        nmzp_mw_key(w, "tags");
        nmzp_mw_arr(w);
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            char one[32];
            snprintf(one, sizeof one, "%.*s", (int)(len < 31 ? len : 31), p);
            nmzp_mw_str(w, one);
            p += len + (c ? 1 : 0);
        }
        nmzp_mw_end_arr(w);
    }
}


/* follow a job to its end on this connection (its progress lines unless quiet) */
/* Ctrl-C while the program follows a job: the job goes on on the server; the program says how to follow it
 * again and ends (only write(2) and _exit are safe in a signal handler) */
static char g_detach_msg[300];
static void (*g_old_int)(int);

static void on_interrupt(int sig) {
    (void)sig;
    if (detach_write(2, g_detach_msg, (unsigned)strlen(g_detach_msg)) < 0) { /* nothing more to do */
    }
    _exit(130);
}

static void detach_begin(cli_state *st, const char *jid) {
    snprintf(g_detach_msg, sizeof g_detach_msg,
             "\n(detached: job %s goes on on %s; `jobs wait %s` follows it again, `jobs show %s` tells where it is)\n",
             jid, cli_remote_where(st), jid, jid);
    g_old_int = signal(SIGINT, on_interrupt);
}

static void detach_end(void) {
    if (g_old_int != SIG_ERR) signal(SIGINT, g_old_int ? g_old_int : SIG_DFL);
}

/* a job's jobs.status: 0 with the reply, or 1 (the reply freed; the error is the caller's to report, or not) */
static int job_status(cli_state *st, const char *jid, reply *rp) {
    req r;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", jid);
    if (remote_call(st, &r, rp) == 0) return 0;
    reply_free(rp);
    return 1;
}

static int job_ended(const char *state) {
    return !strcmp(state, "succeeded") || !strcmp(state, "failed") || !strcmp(state, "cancelled") ||
           !strcmp(state, "interrupted");
}

/* the progress line from a job's status, for every job type: while it waits, its state and why; while it
 * prepares, the time so far; a train's epoch, how far into it, its loss and validation loss; a predict's rows
 * and an importance's passes; and the job's time (the server's, so it is right however late the program came) */
static void draw_status(cli_prog *p, const nmzp_val *v) {
    const char *state = nmzp_get_str(v, "state"), *waiting = nmzp_get_str(v, "waiting");
    const char *type = nmzp_get_str(v, "type"), *unit = nmzp_get_str(v, "unit");
    const nmzp_val *pr = nmzp_get(v, "progress");
    char text[200];
    double el = 0;
    long long done = 0, total = 0;
    if (!state) return;
    if (!strcmp(state, "queued") || !strcmp(state, "held")) {
        if (nmzp_get_str(v, "after")) snprintf(text, sizeof text, "%s, after %s", state, nmzp_get_str(v, "after"));
        else snprintf(text, sizeof text, "%s%s%s", state, waiting ? ": " : "", waiting ? waiting : "");
        cli_prog_text(p, text, 0);
        return;
    }
    if (!strcmp(state, "preparing") || !pr || pr->type != NMZP_MAP) {
        if (nmzp_get_num(v, "setup_s", &el)) p->t0 = cli_now() - el;
        cli_prog_text(p, "preparing: reading the model and the data", 1);
        return;
    }
    if (nmzp_get_num(pr, "elapsed_s", &el)) p->t0 = cli_now() - el;
    if (!type || !strcmp(type, "train")) {
        long long ep = 0, eps = 0, b = 0, bs = 0;
        nmzp_get_int(pr, "epoch", &ep);
        nmzp_get_int(pr, "epochs", &eps);
        nmzp_get_int(pr, "batch", &b);
        nmzp_get_int(pr, "batches", &bs);
        p->max_epochs = (int)eps;
        p->loss = num_or_nan(pr, "loss");
        p->val = num_or_nan(pr, "val_loss");
        /* "epoch" is the epochs done: the one running is the next (the line keeps it within the run, and never
         * moves back when the status catches an epoch's end before its phase) */
        if (nmzp_get_str(pr, "phase")) prog_train(p, (long)ep + 1, pr);
        else if ((b > 0 && b < bs) || ep == 0) cli_prog_batch(p, (long)ep + 1, (long)b, (long)bs); /* within the next */
        else cli_prog_phase(p, (long)ep, "", 0, 0); /* at the end of one (an older server does not say more) */
        return;
    }
    nmzp_get_int(v, "done", &done);
    nmzp_get_int(v, "total", &total);
    if (total > 0) snprintf(text, sizeof text, "%s %lld/%lld %3d%%", unit ? unit : "done", done, total, (int)(100 * done / total));
    else snprintf(text, sizeof text, "%s %lld", unit ? unit : "done", done);
    cli_prog_text(p, text, 1);
}

/* jobs wait: on a terminal, the job's progress line from its status every second until it ends (then erased);
 * the end itself is follow_job's to read and report, as is an error of the status */
static void watch_job(cli_state *st, const char *jid) {
    cli_prog line;
    cli_prog_init(&line, 0, 1, 0, 0, 0);
    if (!line.tty) return;
    detach_begin(st, jid);
    for (;;) {
        reply rp;
        const char *state;
        int ended;
        if (job_status(st, jid, &rp)) break;
        state = nmzp_get_str(rp.v, "state");
        ended = !state || job_ended(state);
        if (!ended) draw_status(&line, rp.v);
        reply_free(&rp);
        if (ended) break;
        cli_sleep_ms(1000);
    }
    detach_end();
    cli_prog_end(&line);
}

/* --detach: the program waits until the server has started the job or it failed (not for its work): while it
 * prepares (reads the model and the data), and a few seconds while it is queued with nothing ahead of it (about
 * to start). A job that waits for something the server names (a model's job ahead, a pause, the GPU, a limit),
 * or is held, is reported with the reason at once. A failure is printed at once with its reason, and the
 * command fails. */
static int print_detached(cli_state *st, const char *jid, const char *what, int has_output) {
    reply rp;
    char state[24] = "queued", why[240] = "", err[700] = "";
    double t0 = cli_now();
    cli_prog line;
    snprintf(st->remote.last_job, sizeof st->remote.last_job, "%s", jid); /* for train --stages */
    cli_prog_init(&line, 0, 1, 0, 0, 0);
    detach_begin(st, jid);
    for (;;) {
        const char *s, *waiting;
        if (job_status(st, jid, &rp)) break; /* the job was accepted; what it does now `jobs show` tells */
        s = nmzp_get_str(rp.v, "state");
        waiting = nmzp_get_str(rp.v, "waiting");
        snprintf(state, sizeof state, "%s", s ? s : "queued");
        why[0] = '\0';
        if (nmzp_get_str(rp.v, "after")) snprintf(why, sizeof why, " (after %s)", nmzp_get_str(rp.v, "after"));
        else if (waiting) snprintf(why, sizeof why, " (%s)", waiting);
        if (job_ended(state)) {
            const nmzp_val *e = nmzp_get(rp.v, "error");
            const char *msg = nmzp_get_str(e, "message"), *name = nmzp_get_str(e, "name");
            snprintf(err, sizeof err, "%s", msg ? msg : name ? name : "");
        }
        if (!(!strcmp(state, "preparing") || (!strcmp(state, "queued") && !waiting && cli_now() - t0 < 5))) {
            reply_free(&rp);
            break;
        }
        draw_status(&line, rp.v);
        reply_free(&rp);
        cli_sleep_ms(250);
    }
    detach_end();
    cli_prog_end(&line);
    cli_json_str("job", jid);
    cli_json_str("state", state);
    cli_json_bool("detached", 1);
    if (st->remote.queue_batch[0]) cli_json_str("batch", st->remote.queue_batch);
    if (job_ended(state) && strcmp(state, "succeeded")) {
        char named[1600];
        cli_json_str("error", err);
        fprintf(stderr, "error: job %s (%s) %s on %s%s%s\n", jid, what, state, cli_remote_where(st), err[0] ? ": " : "",
                err[0] ? with_files(err, named, sizeof named) : "");
        return 1;
    }
    printf("Job %s (%s) %s on %s%s%s%s; detached: `jobs wait %s` follows it to the end%s\n", jid, what,
           cli_job_state_phrase(state), cli_remote_where(st), st->remote.queue_batch[0] ? ", in batch " : "",
           st->remote.queue_batch, why, jid, has_output ? ", `jobs output ID --out FILE` then fetches its rows" : "");
    return 0;
}

static int follow_job(cli_state *st, const char *jid, follow *s) {
    req r;
    nmzp_error e;
    int st2;
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    cli_timing("%s: subscribed", r.op);
    if (!s->line.t0) cli_prog_init(&s->line, s->max_epochs, s->every, s->has_val, s->ce, s->quiet);
    detach_begin(st, jid);
    st2 = nmzp_call_events(remote_client(st), &r.b, NULL, on_event, s, &e);
    detach_end();
    nmzp_buf_free(&r.b);
    cli_prog_end(&s->line);
    if (st2 != 0) {
        fprintf(stderr,
                "error: %s: the progress of job %s broke off: %s\nhint: the job goes on on the server; `jobs show %s` tells "
                "what became of it\n",
                cli_remote_where(st), jid, e.message, jid);
        return 1;
    }
    if (!s->ended) return cli_fail("the server ended the progress before the job finished%s", NULL);
    if (!strcmp(s->state, "cancelled") && !strcmp(s->type, "importance") && s->result.len) {
        fprintf(stderr, "note: job %s was cancelled on %s; it keeps the groups it finished\n", jid, cli_remote_where(st));
        return 0; /* its partial ranking is printed as a result */
    }
    if (strcmp(s->state, "succeeded")) {
        char named[1600];
        fprintf(stderr, "error: job %s %s on %s%s%s\n", jid, s->state, cli_remote_where(st), s->err_msg[0] ? ": " : "",
                s->err_msg[0] ? with_files(s->err_msg, named, sizeof named) : ""); /* a cancel has no message */
        return 1;
    }
    return 0;
}

/* jobs.predict: every row's predictions as a job, the rows downloaded into path ("-" = stdout) */
int predict_job(cli_state *st, const char *ds, const cli_data_opts *d, int with_targets, long limit,
                       const char *path, follow *s) {
    req r;
    reply rp;
    char jid[32] = "";
    nmzp_buf data;
    FILE *f;
    if (need_cap(st, "predict-jobs", with_targets ? "test --out" : "predict --data")) return 1;
    begin(&r, "jobs.predict");
    nmzp_mw_kstr(&r.w, "model", st->remote.model);
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (with_targets) nmzp_mw_kbool(&r.w, "with_targets", 1);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (d->header >= 0) nmzp_mw_kbool(&r.w, "header", d->header);
    put_selection(&r.w, d);
    device_arg(st, &r.w);
    keep_alive_arg(st, &r.w);
    job_extras(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    snprintf(jid, sizeof jid, "%s", nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    reply_free(&rp);
    memset(s, 0, sizeof *s);
    s->quiet = 1;
    s->loss = s->acc = s->vloss = NAN;
    if (st->remote.detach) {
        s->detached = 1;
        return print_detached(st, jid, with_targets ? "test" : "predict", 1);
    }
    if (follow_job(st, jid, s)) return 1;
    nmzp_buf_init(&data);
    begin(&r, "jobs.output");
    nmzp_mw_kstr(&r.w, "id", jid);
    if (remote_download(st, &r, &data, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&rp);
    f = !strcmp(path, "-") ? stdout : cli_fopen(path, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f && f != stdout) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write %s", path);
    }
    if (f != stdout && fclose(f) != 0) {
        nmzp_buf_free(&data);
        return cli_fail("cannot write %s", path);
    }
    if (f == stdout) fflush(stdout);
    nmzp_buf_free(&data);
    return 0;
}

/* a --stages plan, when it is submitted: how many stages, the epochs of each, the validation (no question asked) */
static void stages_summary(cli_state *st, int n, char **files, const char *epochs, long long def_epochs, int n_vals,
                           const char *const *vals, const char *as) {
    char ep[120], model[160];
    if (cli_json_enabled()) return;
    if (epochs) snprintf(ep, sizeof ep, "%s epoch%s each", epochs, strcmp(epochs, "1") ? "s" : "");
    else if (def_epochs > 0)
        snprintf(ep, sizeof ep, "%lld epoch%s each (the model's setting; --epochs N sets it)", def_epochs,
                 def_epochs == 1 ? "" : "s");
    else snprintf(ep, sizeof ep, "the model's epochs each (--epochs N sets them)");
    if (as) snprintf(model, sizeof model, "%s (a copy of %s)", as, st->remote.model);
    else snprintf(model, sizeof model, "%s", st->remote.model);
    printf("Plan: %d stages on model %s, %s, each from the one before (%s ... %s)\n", n, model, ep, files[0],
           files[n - 1]);
    if (n_vals == 1) printf("  validation: %s, the same for every stage\n", vals[0]);
    else if (n_vals > 1) printf("  validation: %d files (%s ...), the same for every stage\n", n_vals, vals[0]);
}

/* a server's plan (train-plans), as it made it: the stages, how the data was cut, the one schedule */
static void plan_summary(cli_state *st, const nmzp_val *pv, const char *epochs, long long def_epochs, int n_vals,
                         const char *const *vals) {
    const nmzp_val *items = nmzp_get(pv, "items"), *dss = nmzp_get(pv, "datasets");
    long long n = 0, mb = 0, rows = 0;
    const char *first = NULL, *last = NULL, *batch = nmzp_get_str(pv, "batch");
    char ep[120], sz[32];
    size_t k;
    if (cli_json_enabled()) return;
    nmzp_get_int(pv, "stages", &n);
    nmzp_get_int(pv, "split_mb", &mb);
    nmzp_get_int(pv, "split_rows", &rows);
    if (items && items->n) {
        first = nmzp_get_str(nmzp_at(items, 0), "label");
        last = nmzp_get_str(nmzp_at(items, items->n - 1), "label");
    }
    if (epochs) snprintf(ep, sizeof ep, "%s epoch%s each", epochs, strcmp(epochs, "1") ? "s" : "");
    else if (def_epochs > 0) snprintf(ep, sizeof ep, "%lld epoch%s each", def_epochs, def_epochs == 1 ? "" : "s");
    else snprintf(ep, sizeof ep, "the model's epochs each");
    printf("Plan: %lld stages on model %s (versions %s ... %s), %s, each from the one before; one learning-rate "
           "schedule over all of them\n", n, st->remote.model, first ? first : "?", last ? last : "?", ep);
    for (k = 0; dss && k < dss->n; k++) { /* how each dataset was cut */
        const nmzp_val *d = nmzp_at(dss, k);
        long long b = 0, r = 0, parts = 1;
        nmzp_get_int(d, "bytes", &b);
        nmzp_get_int(d, "rows", &r);
        nmzp_get_int(d, "parts", &parts);
        if (parts > 1) {
            char per[32];
            printf("  split: %s (%s", nmzp_get_str(d, "dataset"), cli_fmt_size(b, sz, sizeof sz));
            if (r > 0) printf(", %lld rows", r);
            printf(") into %lld parts of about %s", parts, cli_fmt_size(b / parts, per, sizeof per));
            printf(" (the server's limits: %lld MiB%s", mb, rows > 0 && r > 0 ? ", " : "");
            if (rows > 0 && r > 0) printf("%lld rows", rows);
            printf(" a stage)\n");
        }
    }
    if (dss && dss->n > 1) printf("  data: %d datasets in this order\n", (int)dss->n);
    if (n_vals == 1) printf("  validation: %s, the same for every stage\n", vals[0]);
    else if (n_vals > 1) printf("  validation: %d files (%s ...), the same for every stage\n", n_vals, vals[0]);
    if (items && items->n)
        printf("  jobs %s ... %s%s%s\n", nmzp_get_str(nmzp_at(items, 0), "job"),
               nmzp_get_str(nmzp_at(items, items->n - 1), "job"), batch ? ", batch " : "", batch ? batch : "");
}

static int r_train(cli_state *st, int argc, char **argv) {
    const char *val = NULL, *device = st->device_set ? st->device : NULL, *norm_from = NULL, *groups = NULL;
    const char *vals[16]; /* every --val-file, joined by the server */
    int n_vals = 0;
    char ds[96], vds[16][96], nfds[96], jid[32] = "", **specs = NULL, **files = NULL, (*names)[96] = NULL;
    long limit = 0, every = 0;
    long long seed = -1;
    int i, k, header = -1, quiet = 0, rc = 1, kind, ce, n_specs = 0, n_files = 0, shuffle_files = 0, stages = 0;
    int no_split = 0, plans = 0, split = 0; /* a server's plans (train-plans): the data cut to fit, by default */
    const char *sample = NULL;              /* --sample TEXT: the model's continuation of it after each epoch */
    long sample_length = 0;
    const char *as = NULL;     /* --as NAME: a copy of the model, named NAME, is trained (and current from then on) */
    const char *label = NULL;  /* --label LABEL: the result also as the read-only version MODEL@LABEL */
    const char *ckpt = NULL;   /* --checkpoint-every N (epochs) or 30m, 2h */
    const char *epochs = NULL; /* --epochs N, for the --stages plan's summary */
    long long def_epochs = 0;  /* the model's own epochs (its training settings) */
    long shuffle_from = 0;
    req r;
    reply info, rp;
    follow s;
    cli_data_opts d;
    memset(&s, 0, sizeof s);
    cli_data_defaults(&d);
    if (!need_model(st) || model_info(st, &info)) return 1;
    kind = data_kind(&info);
    ce = cross_entropy(&info);
    d.diffusion = is_diffusion(&info);
    nmzp_get_int(nmzp_get(info.v, "config"), "epochs", &def_epochs);
    reply_free(&info);
    if (!(specs = calloc((size_t)argc + 1, sizeof *specs))) return cli_fail("out of memory%s", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_key(&r.w, "args"); /* the training options as the program spells them: the server parses them the same way */
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        int dr = cli_is_option(a) ? cli_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) {
            nmzp_buf_free(&r.b);
            free(specs);
            return 1;
        }
        if (dr) continue;
        if (!strcmp(a, "--shuffle-files")) shuffle_files = 1;
        else if (!strcmp(a, "--stages")) stages = 1; /* one job per file, in order */
        else if (!strcmp(a, "--no-split")) no_split = 1; /* the data as it is, in one job (a server's plans) */
        else if (!strcmp(a, "--sample")) {
            if (!(sample = cli_opt_value(argc, argv, &i))) {
                nmzp_buf_free(&r.b);
                free(specs);
                return 1;
            }
        } else if (!strcmp(a, "--sample-length")) {
            const char *v = cli_opt_value(argc, argv, &i);
            if (!v || !cli_parse_int(v, 1, CLI_SAMPLE_MAX, &sample_length)) {
                nmzp_buf_free(&r.b);
                free(specs);
                return v ? cli_fail("--sample-length needs 1 to 4000 characters, got '%s'", v) : 1;
            }
        }
        else if (!strcmp(a, "--as") && i + 1 < argc) as = argv[++i]; /* a new model: the trained copy */
        else if (!strcmp(a, "--label") && i + 1 < argc) label = argv[++i]; /* a saved version, MODEL@LABEL */
        else if (!strcmp(a, "--checkpoint-every") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(a, "--shuffle-files-from") && i + 1 < argc) shuffle_from = atol(argv[++i]);
        else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if (!strcmp(a, "--normalize-from") && i + 1 < argc) norm_from = argv[++i];
        else if (!strcmp(a, "--normalize-groups") && i + 1 < argc) groups = argv[++i];
        else if (!strcmp(a, "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(a, "--val-file") && i + 1 < argc) {
            if (n_vals == 16) { /* as locally */
                nmzp_buf_free(&r.b);
                free(specs);
                return cli_fail("--val-file: at most 16 files%s", "");
            }
            val = vals[n_vals++] = argv[++i];
        }
        else if (!strcmp(a, "--header") || !strcmp(a, "--no-header")) header = !strcmp(a, "--header");
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--every") && i + 1 < argc) every = atol(argv[++i]);
        else if ((!strcmp(a, "--device") && i + 1 < argc) || !strncmp(a, "--device=", 9)) device = a[8] == '=' ? a + 9 : argv[++i];
        else if (cli_is_option(a)) {
            if (!strcmp(a, "--epochs") && i + 1 < argc) epochs = argv[i + 1];
            nmzp_mw_str(&r.w, a);
            if (takes_value(a) && i + 1 < argc) nmzp_mw_str(&r.w, argv[++i]); /* its value */
        } else {
            specs[n_specs++] = (char *)a;
        }
    }
    nmzp_mw_end_arr(&r.w);
    d.header = header;
    if (d.val_rows && !val) { /* as locally */
        nmzp_buf_free(&r.b);
        free(specs);
        return cli_fail("--val-window-rows is for the validation file: give it with --val-file FILE (it may be the same "
                        "file)%s",
                        NULL);
    }
    if (!n_specs) {
        nmzp_buf_free(&r.b);
        free(specs);
        return cli_fail("usage: train DATA... [options]   DATA = FILE.csv, FILE.nmzd, a glob, @LIST, a text file, mnist, or "
                        "an IDX images file%s", NULL);
    }
    if (sample_length && !sample) {
        nmzp_buf_free(&r.b);
        free(specs);
        return cli_fail("--sample-length goes with --sample TEXT (the text it continues)%s", NULL);
    }
    if (remote_client(st) && fetch_caps(st)) goto fail;
    plans = !need_cap_quiet(st, "train-plans");
    split = plans && !no_split && limit <= 0; /* (--limit: the first rows, not cut) */
    if (stages && !plans) { /* an older server: one job per file, in order, queued behind each other; then followed */
        char **av = NULL, ids[64][32];
        int n = 0, j, ok = 1, detach = st->remote.detach, na;
        if (cli_expand_files(n_specs, specs, &files, &n_files)) goto fail;
        if (n_files < 2 || n_files > 64) {
            cli_fail("--stages takes 2 to 64 files: one training job each, in order%s", NULL);
            goto fail;
        }
        if (label) { /* one label per stage */
            int commas = 0;
            for (i = 0; label[i]; i++) commas += label[i] == ',';
            if (commas + 1 != n_files) {
                char m[160];
                snprintf(m, sizeof m, "%d file(s), so %d label(s)", n_files, n_files);
                cli_fail("--label with --stages names each stage's version, comma-separated: %s (without --label they "
                         "are stage1, stage2, ...)", m);
                goto fail;
            }
        }
        if (as && ((remote_client(st) && fetch_caps(st)) || need_cap(st, "train-updates", "--as")))
            goto fail; /* refused before any stage is queued */
        stages_summary(st, n_files, files, epochs, def_epochs, n_vals, vals, as);
        if (!(av = calloc((size_t)argc + 6, sizeof *av))) goto fail;
        st->remote.detach = 1;
        for (k = 0; k < n_files && ok; k++) {
            char stage[64];
            na = 0;
            av[na++] = argv[0];
            av[na++] = files[k];
            for (i = 1; i < argc; i++) {
                int spec = 0;
                for (j = 0; j < n_specs; j++) spec |= argv[i] == specs[j];
                if ((!strcmp(argv[i], "--as") || !strcmp(argv[i], "--label")) && i + 1 < argc) {
                    i++;
                    continue;
                }
                if (!spec && strcmp(argv[i], "--stages")) av[na++] = argv[i];
            }
            if (as && k == 0) { /* the first stage trains the copy; it is the current model then, for the others */
                av[na++] = "--as";
                av[na++] = (char *)as;
            }
            if (label) { /* the k-th label */
                const char *p = label;
                int c = 0;
                while (c < k && (p = strchr(p, ',')) != NULL) p++, c++;
                snprintf(stage, sizeof stage, "%.*s", (int)strcspn(p, ","), p);
            } else {
                snprintf(stage, sizeof stage, "stage%d", k + 1); /* each stage's result, MODEL@stageK */
            }
            if (label || !need_cap_quiet(st, "model-versions")) { /* (an older server: no versions) */
                av[na++] = "--label";
                av[na++] = stage;
            }
            st->remote.last_job[0] = '\0';
            if (r_train(st, na, av) || !st->remote.last_job[0]) ok = 0;
            else snprintf(ids[n++], sizeof ids[0], "%s", st->remote.last_job);
        }
        st->remote.detach = detach;
        free(av);
        nmzp_buf_free(&r.b);
        if (!ok) {
            if (n) fprintf(stderr, "(the stages before it were submitted: `status %s` shows them)\n", st->remote.model);
            rc = 1;
            goto out;
        }
        if (detach) {
            rc = 0;
            goto out;
        }
        {
            char *pids[64];
            for (j = 0; j < n; j++) pids[j] = ids[j];
            rc = remote_jobs_wait(st, n, pids) ? 1 : 0;
        }
        goto out;
    }
    if (ckpt) { /* MODEL@checkpoint every N epochs, or every N minutes (within an epoch too) */
        long ep, mins;
        if (cli_checkpoint_arg(ckpt, &ep, &mins) || (remote_client(st) && fetch_caps(st)) ||
            need_cap(st, ep >= 0 ? "job-metrics" : "checkpoint-minutes", "--checkpoint-every"))
            goto fail;
        if (ep >= 0) nmzp_mw_kint(&r.w, "checkpoint_every", ep);
        else nmzp_mw_kint(&r.w, "checkpoint_minutes", mins);
    }
    if (as) {
        if (!nmzp_name_valid(as) || strchr(as, '@') || strlen(as) > 64) {
            cli_fail("--as NAME: the new model's name (letters, digits, . _ -; up to 64), not '%s'", as);
            goto fail;
        }
        if ((remote_client(st) && fetch_caps(st)) || need_cap(st, "train-updates", "--as")) goto fail;
        nmzp_mw_kstr(&r.w, "output_model", as);
    }
    if (label) { /* one: the version the run saves (a plan's: its last stage's); with commas: each stage's, in order */
        const char *p = label;
        int many = strchr(label, ',') != NULL;
        if ((remote_client(st) && fetch_caps(st)) || need_cap(st, "model-versions", "--label")) goto fail;
        if (many && !(plans && stages)) {
            cli_fail("--label with commas names each stage's version: give --stages too%s", NULL);
            goto fail;
        }
        if (many) {
            nmzp_mw_key(&r.w, "labels");
            nmzp_mw_arr(&r.w);
        }
        for (;;) {
            char one[64];
            size_t len = strcspn(p, ",");
            snprintf(one, sizeof one, "%.*s", (int)(len < 63 ? len : 63), p);
            if (!nmzp_name_valid(one) || len > 24) {
                cli_fail("--label LABEL: the version's label is a name of up to 24 characters (letters, digits, . _ -), "
                         "not '%s'", one);
                goto fail;
            }
            if (many) nmzp_mw_str(&r.w, one);
            else nmzp_mw_kstr(&r.w, "as", one);
            if (!p[len]) break;
            p += len + 1;
        }
        if (many) nmzp_mw_end_arr(&r.w);
    }
    if (stages || split) { /* a plan: the server makes its stages (and cuts the data that does not fit in one) */
        nmzp_mw_kbool(&r.w, "stages", stages);
        nmzp_mw_kbool(&r.w, "split", split);
    }
    if (sample) {
        if (need_cap(st, "train-sample", "--sample")) goto fail;
        nmzp_mw_kstr(&r.w, "sample", sample);
        if (sample_length > 0) nmzp_mw_kint(&r.w, "sample_length", sample_length);
    }
    if (cli_expand_files(n_specs, specs, &files, &n_files) || selection_caps(st, &d) ||
        ((n_files > 1 || shuffle_files || norm_from || groups) && need_cap(st, "train-datasets", "several files, "
                                                                           "--shuffle-files, --normalize-from")) ||
        (shuffle_from > 0 && need_cap(st, "train-curriculum", "--shuffle-files-from")) ||
        !(names = calloc((size_t)n_files, sizeof *names)))
        goto fail;
    for (k = 0; k < n_files; k++)
        if (remote_data(st, files[k], 0, kind, names[k], sizeof names[k])) goto fail;
    snprintf(ds, sizeof ds, "%s", names[0]);
    if (n_vals > 1 && need_cap(st, "train-validations", "several --val-file")) goto fail;
    for (k = 0; k < n_vals; k++)
        if (remote_data(st, vals[k], 0, kind, vds[k], sizeof vds[k])) goto fail;
    if (norm_from && remote_data(st, norm_from, 0, kind, nfds, sizeof nfds)) goto fail;
    nmzp_mw_kstr(&r.w, "model", st->remote.model);
    if (n_files == 1) {
        nmzp_mw_kstr(&r.w, "dataset", ds);
    } else {
        nmzp_mw_key(&r.w, "datasets");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_files; k++) nmzp_mw_str(&r.w, names[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (shuffle_files) nmzp_mw_kbool(&r.w, "shuffle_files", 1);
    if (shuffle_from > 0) nmzp_mw_kint(&r.w, "shuffle_files_from", shuffle_from); /* a curriculum */
    if (seed >= 0) nmzp_mw_kint(&r.w, "seed", seed);
    d.noise_seed = seed >= 0 ? (uint64_t)seed : 1; /* --noise's (a diffusion model's) draws: as a local run's */
    if (norm_from) nmzp_mw_kstr(&r.w, "normalize_from", nfds);
    if (groups) nmzp_mw_kstr(&r.w, "normalize_groups", groups);
    put_selection(&r.w, &d);
    keep_alive_arg(st, &r.w);
    if (n_vals == 1) nmzp_mw_kstr(&r.w, "validation", vds[0]);
    if (n_vals > 1) { /* the server joins them in order */
        nmzp_mw_key(&r.w, "validations");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_vals; k++) nmzp_mw_str(&r.w, vds[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (device) nmzp_mw_kstr(&r.w, "device", device);
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    gpu_driver_arg(st, &r.w);
    job_extras(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        goto out;
    }
    if (nmzp_get(rp.v, "plan")) { /* a plan: one stage is one job, as without; more are followed together */
        const nmzp_val *jv = nmzp_get(rp.v, "jobs"), *pv = nmzp_get(rp.v, "plan");
        int n = jv && jv->type == NMZP_ARRAY ? (int)jv->n : 0;
        if (n > 1) {
            char **pids = calloc((size_t)n, sizeof *pids);
            int q, ok = pids != NULL;
            plan_summary(st, pv, epochs, def_epochs, n_vals, vals);
            cli_json_begin_arr("jobs");
            for (q = 0; ok && q < n; q++) {
                const char *id = nmzp_get_str(nmzp_at(jv, (size_t)q), "id");
                ok = id && (pids[q] = cli_strdup(id)) != NULL;
                if (ok) cli_json_str(NULL, id);
            }
            cli_json_end_arr();
            if (as) { /* the first stage trains the copy: the current model from now on */
                snprintf(st->remote.model, sizeof st->remote.model, "%s", as);
                st->remote.fetched = 0;
            }
            reply_free(&rp);
            if (!ok) rc = cli_fail("out of memory%s", NULL);
            else if (st->remote.detach) rc = print_detached(st, pids[n - 1], "train", 0);
            else rc = remote_jobs_wait(st, n, pids) ? 1 : 0;
            for (q = 0; pids && q < n; q++) free(pids[q]);
            free(pids);
            goto out;
        }
        snprintf(jid, sizeof jid, "%s",
                 n == 1 && nmzp_get_str(nmzp_at(jv, 0), "id") ? nmzp_get_str(nmzp_at(jv, 0), "id") : "");
    } else {
        snprintf(jid, sizeof jid, "%s", nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    }
    reply_free(&rp);
    if (as) { /* the copy is the current model from now on: it is the one trained */
        if (!cli_json_enabled()) printf("Model %s: a copy of %s, trained by job %s\n", as, st->remote.model, jid);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", as);
        st->remote.fetched = 0;
    }
    if (n_files == 1 && cli_verbose())
        printf("Training model %s on %s: job %s, dataset %s%s%s\n", st->remote.model, cli_remote_where(st), jid, ds,
               device ? ", device " : "", device ? device : "");
    if (n_files > 1 && cli_verbose())
        printf("Training model %s on %s: job %s, %d datasets (%s ... %s)%s%s%s\n", st->remote.model, cli_remote_where(st),
               jid, n_files, names[0], names[n_files - 1], shuffle_files ? ", a new order every epoch" : "",
               device ? ", device " : "", device ? device : "");
    if (st->remote.detach) {
        rc = print_detached(st, jid, "train", 0);
        goto out;
    }
    cli_json_str("job", jid);
    fflush(stdout);
    memset(&s, 0, sizeof s);
    s.ce = ce;
    s.every = every > 0 ? (int)every : 1;
    s.quiet = quiet;
    s.sample = sample;
    s.t0 = cli_now();
    s.loss = s.acc = s.vloss = s.vacc = s.psnr = s.vpsnr = NAN;
    cli_prog_init(&s.line, 0, s.every, 0, ce, quiet);
    /* the progress is pushed by the server on this connection (PROTOCOL §9) */
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    cli_json_begin_arr("history");
    cli_timing("%s: subscribed", r.op);
    {
        nmzp_error e;
        int st2;
        detach_begin(st, jid);
        st2 = nmzp_call_events(remote_client(st), &r.b, NULL, on_event, &s, &e);
        detach_end();
        nmzp_buf_free(&r.b);
        cli_prog_end(&s.line);
        cli_json_end_arr();
        if (st2 != 0) {
            fprintf(stderr,
                    "error: %s: the progress of job %s broke off: %s\nhint: the job goes on on the server; `jobs show %s` tells "
                "what became of it\n",
                    cli_remote_where(st), jid, e.message, jid);
            goto out;
        }
    }
    if (!s.ended) {
        cli_fail("the server ended the progress before the job finished%s", NULL);
        goto out;
    }
    if (!strcmp(s.state, "failed")) {
        char named[1600];
        fprintf(stderr, "error: training failed on %s: %s\n", cli_remote_where(st), with_files(s.err_msg, named, sizeof named));
        if (!strcmp(s.err_name, "out_of_memory")) fprintf(stderr, "  (try a smaller --batch)\n");
        goto out;
    }
    if (!s.has_early) /* an older server: patience stopped it when the run ended before its epochs */
        s.early = s.best > 0 && s.best < s.epochs && s.max_epochs > 0 && s.epochs < s.max_epochs;
    if (s.n_train > 0 && s.val_random) /* how many rows trained and validated */
        printf("%lld %s: %lld train, %lld validate (taken at random; --val 0: all of them train)\n", s.n_train + s.n_val,
               n_files > 0 && cli_is_csv(files[0]) ? "rows" : "lines", s.n_train, s.n_val);
    { /* the same summary as locally */
        cli_train_end te;
        memset(&te, 0, sizeof te);
        te.cancelled = !strcmp(s.state, "cancelled");
        te.converged = s.converged;
        te.early = s.early;
        te.in_training = s.in_training;
        te.epochs = (long)s.epochs;
        te.best = (long)s.best;
        te.loss = s.loss;
        te.target = s.target;
        te.acc = s.acc;
        te.vloss = s.vloss;
        te.vacc = s.vacc;
        te.psnr = s.psnr;
        te.vpsnr = s.vpsnr;
        te.ce = ce;
        te.secs = s.secs >= 0 ? s.secs : cli_now() - s.t0;
        te.batch = (int)s.batch;
        te.accumulate = (int)s.accumulate;
        snprintf(te.where, sizeof te.where, "%s", cli_remote_on(st, NULL));
        cli_print_train_summary(&te);
        cli_print_output_metrics(s.auc, s.out_acc, s.n_auc);
    }
    if (s.peak > 0 && cli_verbose()) printf("  GPU memory: %.*f MiB at most for this job's tensors (on the server)\n", s.peak < 10 ? 1 : 0, s.peak);
    st->remote.fetched = 0;
    {
        nmz_train_result tr;
        memset(&tr, 0, sizeof tr);
        tr.epochs = (int)s.epochs;
        tr.loss = s.loss;
        tr.accuracy = s.acc;
        tr.val_loss = s.vloss;
        tr.val_accuracy = s.vacc;
        tr.psnr = s.psnr;
        tr.val_psnr = s.vpsnr;
        tr.best_epoch = (int)s.best;
        tr.converged = s.converged;
        tr.measured_in_training = s.in_training;
        tr.n_train = (int)s.n_train;
        tr.n_val = (int)s.n_val;
        tr.val_random = s.val_random;
        tr.norm_fit_rows = (int)s.norm_fit_rows;
        cli_json_train(&tr, n_files, (int)(s.n_train + s.n_val)); /* the server's counts (0 from an older one) */
    }
    rc = 0;
    goto out;
fail:
    nmzp_buf_free(&r.b);
out:
    nmzp_buf_free(&s.result);
    cli_free_files(files, n_files);
    free(names);
    free(specs);
    return rc;
}

/* -------------------------------------------------------------- trace */

/* one JSON line of the library's trace format back into an event, recorded */
static int record_line(nmz_trace_recorder *rec, const char *line, size_t n) {
    nmzp_json *j = nmzp_json_parse(line, n, 16, NULL, 0);
    const nmzp_json *sc, *it;
    nmz_trace_event ev;
    nmz_tensor t[NMZ_TRACE_MAX_ITEMS];
    const char *phase;
    double d;
    size_t i;
    int p, k = 0, ok = 1;
    if (!j) return -1;
    memset(&ev, 0, sizeof ev);
    memset(t, 0, sizeof t);
    phase = nmzp_json_get_str(j, "phase");
    for (p = 0; p <= NMZ_TRACE_UPDATE; p++)
        if (phase && !strcmp(phase, nmz_trace_phase_name((nmz_trace_phase)p))) ev.phase = (nmz_trace_phase)p;
    ev.step = nmzp_json_get_num(j, "step", &d) ? (long)d : 0;
    ev.layer = nmzp_json_get_num(j, "layer", &d) ? (int)d : -1;
    ev.time_step = nmzp_json_get_num(j, "time_step", &d) ? (int)d : -1;
    ev.layer_type = nmzp_json_get_str(j, "type") ? nmzp_json_get_str(j, "type") : "";
    ev.detail = nmzp_json_get_str(j, "detail") ? nmzp_json_get_str(j, "detail") : "";
    sc = nmzp_json_get(j, "scalars");
    for (i = 0; sc && i < sc->n && ev.n_scalars < NMZ_TRACE_MAX_SCALARS; i++) {
        ev.scalars[ev.n_scalars].name = sc->items[i]->key;
        ev.scalars[ev.n_scalars].value = nmzp_json_num(sc->items[i], &d) ? d : NAN;
        ev.n_scalars++;
    }
    it = nmzp_json_get(j, "items");
    for (i = 0; it && i < it->n && k < NMZ_TRACE_MAX_ITEMS && ok; i++) {
        const nmzp_json *shape = nmzp_json_get(it->items[i], "shape"), *data = nmzp_json_get(it->items[i], "data");
        int sh[NMZ_MAX_RANK], r, rank = shape ? (int)shape->n : 0;
        size_t e;
        if (rank < 1 || rank > NMZ_MAX_RANK || !data) continue;
        for (r = 0; r < rank; r++) sh[r] = nmzp_json_num(shape->items[r], &d) ? (int)d : 1;
        if (nmz_tensor_init(&t[k], rank, sh) != NMZ_OK || t[k].size != data->n) {
            ok = 0;
            break;
        }
        for (e = 0; e < data->n; e++) t[k].data[e] = nmzp_json_num(data->items[e], &d) ? (float)d : NAN;
        ev.items[ev.n_items].name = it->items[i]->key;
        ev.items[ev.n_items].t = &t[k];
        ev.n_items++;
        k++;
    }
    if (ok) nmz_trace_recorder_fn(&ev, rec); /* the recorder copies the event */
    for (p = 0; p < k + 1 && p < NMZ_TRACE_MAX_ITEMS; p++) nmz_tensor_free(&t[p]);
    nmzp_json_free(j);
    return ok ? 0 : -1;
}

/* the sample of a trace, step or gradcheck request (PROTOCOL §12.6) into r: --text for a text model, --sample N
 * [--data SPEC], or X1 ... Xn --target T ...; xs and ts get the inputs and the target (what a trace file records) */
static int sample_req(cli_state *st, int argc, char **argv, req *r, const char *what, const char **text, float *xs,
                      int *nx, float *ts, int *nt) {
    const char *data = NULL;
    long sample = 0;
    int i, targets = 0, seq = nmz_net_is_sequence(st->net);
    *text = NULL;
    *nx = *nt = 0;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--text") && i + 1 < argc) *text = argv[++i];
        else if (!strcmp(a, "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(a, "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(a, "--target") || !strcmp(a, "-t")) targets = i;
        else if (cli_is_option(a) && i + 1 < argc && !cli_is_option(argv[i + 1])) i++; /* a view's or a step's option */
    }
    if (seq) {
        if (!*text) return cli_fail("a text model: %s --text \"some text\" (in remote mode)", what);
        nmzp_mw_kstr(&r->w, "text", *text);
    } else if (sample > 0) {
        char ds[96];
        if (remote_data(st, data ? data : "mnist:test", 1, 0, ds, sizeof ds)) return 1;
        nmzp_mw_kstr(&r->w, "dataset", ds);
        nmzp_mw_kint(&r->w, "sample", sample - 1);
    } else {
        int stop = targets ? targets : argc;
        nmzp_mw_key(&r->w, "inputs");
        nmzp_mw_arr(&r->w);
        for (i = 1; i < stop; i++) {
            double d;
            if (cli_is_option(argv[i])) break;
            if (!cli_parse_double(argv[i], &d)) return cli_fail("X1 ... Xn --target T ...: '%s' is not a number", argv[i]);
            nmzp_mw_float(&r->w, d);
            if (*nx < 4096) xs[(*nx)++] = (float)d;
        }
        nmzp_mw_end_arr(&r->w);
        nmzp_mw_key(&r->w, "target");
        nmzp_mw_arr(&r->w);
        for (i = targets + 1; targets && i < argc && !cli_is_option(argv[i]); i++) {
            double d;
            if (cli_parse_double(argv[i], &d)) {
                nmzp_mw_float(&r->w, d);
                if (*nt < 4096) ts[(*nt)++] = (float)d;
            } else if (nmz_net_class_count(st->net) > 0) { /* a class name: one-hot */
                int c, n = nmz_net_output_size(st->net);
                for (c = 0; c < n; c++) {
                    int hot = nmz_net_class_name(st->net, c) && !strcmp(nmz_net_class_name(st->net, c), argv[i]);
                    nmzp_mw_float(&r->w, hot);
                    if (*nt < 4096) ts[(*nt)++] = (float)hot;
                }
            }
        }
        nmzp_mw_end_arr(&r->w);
    }
    return 0;
}

/* the server's JSON lines into a recorder */
static int lines_to_rec(const nmzp_buf *lines, nmz_trace_recorder *rec) {
    const char *p = lines->data;
    size_t left = lines->len;
    while (p && left) {
        const char *nl = memchr(p, '\n', left);
        size_t len = nl ? (size_t)(nl - p) : left;
        if (len && record_line(rec, p, len)) return cli_fail("the server's trace has a line this program cannot read%s", NULL);
        if (!nl) break;
        left -= len + 1;
        p = nl + 1;
    }
    return 0;
}

static int r_trace(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    nmzp_buf lines;
    const char *text = NULL, *out_file = NULL;
    int i, rc = 1, full = cli_full(), seq, nx = 0, nt = 0;
    float xs[4096], ts[4096]; /* what the trace file records as its input and target */
    nmz_trace_recorder *rec = NULL;
    print_opts po;
    if (!need_model(st) || fetch(st)) return 1; /* the model is needed here to print (vocabulary, layers) */
    seq = nmz_net_is_sequence(st->net);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
    begin(&r, "models.trace");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (sample_req(st, argc, argv, &r, "trace", &text, xs, &nx, ts, &nt)) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    device_arg(st, &r.w);
    nmzp_buf_init(&lines);
    if (remote_download(st, &r, &lines, &rp) != 0) { /* the library's JSON lines, carried as bytes */
        rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&lines);
        return rc;
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) {
        reply_free(&rp);
        nmzp_buf_free(&lines);
        return cli_lib_fail("trace");
    }
    if (lines_to_rec(&lines, rec)) goto out;
    { /* the loss of the pass, for --json */
        size_t k;
        double L;
        for (k = 0; k < nmz_trace_recorder_count(rec); k++)
            if (nmz_trace_recorder_get(rec, k)->phase == NMZ_TRACE_LOSS &&
                nmz_trace_scalar_get(nmz_trace_recorder_get(rec, k), "L", &L)) {
                cli_json_num("loss", L);
                break;
            }
        cli_json_bool("applied", 0);
    }
    memset(&po, 0, sizeof po);
    po.full = full;
    po.max_rows = full ? 0 : 12;
    po.max_terms = full ? 0 : 6;
    if (out_file) { /* one JSON object, and one line here unless --verbose */
        if (cli_write_trace(out_file, rec, st->remote.model, xs, nx, text, ts, nt)) goto out;
        if (!cli_verbose()) {
            cli_wrote_file("trace", out_file);
            rc = 0;
            goto out;
        }
    }
    {
        const char *dev = nmzp_get_str(rp.v, "device");
        int trunc = 0;
        nmzp_get_bool(rp.v, "truncated", &trunc);
        if (cli_verbose()) printf("(computed on %s, device %s)\n", cli_remote_where(st), dev ? dev : "?");
        if (trunc) printf("(the server cut the trace at its [trace] max_events)\n");
    }
    if (seq) printf("TRACE of one sequence: every value of the forward and backward pass\n");
    else printf("TRACE for one sample: every value of the forward and backward pass\n");
    po.ascii = print_is_ascii();
    po.legend = cli_explain();
    nmz_explain_trace(rec, st->net, &po, 0, NULL, cli_print_line, NULL); /* the events of the file, shown here */
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    reply_free(&rp);
    nmzp_buf_free(&lines);
    return rc;
}

static void tensor_arg(nmzp_mw *w, const char *k, const nmz_tensor *t) {
    int i;
    nmzp_mw_key(w, k);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "shape");
    nmzp_mw_arr(w);
    for (i = 0; i < t->rank; i++) nmzp_mw_int(w, t->shape[i]);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "data");
    nmzp_mw_f32(w, t->data, t->size);
    nmzp_mw_end_map(w);
}

static int train_args(int argc, char **argv, nmzp_mw *w, int *n_out);

int cli_remote_view(cli_state *st, int apply, const nmz_tensor *x, const nmz_tensor *t, const int *classes, int argc,
                    char **argv, const nmz_explain_opts *eo, const nmz_explain_seq *seq, double *loss, long *step,
                    char **lines, size_t *n_lines) {
    req r;
    reply rp;
    nmzp_buf text;
    long long v = 0;
    begin(&r, apply ? "models.step" : "models.trace");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_key(&r.w, "view");
    nmzp_mw_map(&r.w);
    nmzp_mw_kbool(&r.w, "ascii", eo->ascii);
    nmzp_mw_kbool(&r.w, "legend", eo->legend);
    nmzp_mw_kbool(&r.w, "full", eo->full);
    nmzp_mw_kint(&r.w, "max_rows", eo->max_rows);
    nmzp_mw_kint(&r.w, "max_terms", eo->max_terms);
    if (eo->at_set) {
        nmzp_mw_key(&r.w, "at");
        nmzp_mw_arr(&r.w);
        nmzp_mw_int(&r.w, eo->at_c);
        nmzp_mw_int(&r.w, eo->at_y);
        nmzp_mw_int(&r.w, eo->at_x);
        nmzp_mw_end_arr(&r.w);
    }
    if (seq) {
        nmzp_mw_kint(&r.w, "unit", seq->unit);
        nmzp_mw_kint(&r.w, "layer", seq->layer);
        nmzp_mw_kint(&r.w, "pos", seq->pos);
        nmzp_mw_kint(&r.w, "head", seq->head);
        nmzp_mw_kint(&r.w, "attn_n", seq->attn_n);
    }
    nmzp_mw_end_map(&r.w);
    tensor_arg(&r.w, "x", x); /* the program's own sample, as its trace reads it */
    if (classes) { /* the target as classes, x's shape: one-hot it would be T x V floats (PROTOCOL §12.6) */
        int i;
        nmzp_mw_key(&r.w, "t");
        nmzp_mw_map(&r.w);
        nmzp_mw_key(&r.w, "shape");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < x->rank; i++) nmzp_mw_int(&r.w, x->shape[i]);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_i32(&r.w, classes, x->size);
        nmzp_mw_end_map(&r.w);
    } else {
        tensor_arg(&r.w, "t", t);
    }
    if (train_args(argc, argv, &r.w, NULL)) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    device_arg(st, &r.w);
    nmzp_buf_init(&text);
    if (remote_download(st, &r, &text, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&text);
        return rc ? rc : 1;
    }
    nmzp_get_num(rp.v, "loss", loss);
    nmzp_get_int(rp.v, "step", &v);
    *step = (long)v;
    if (cli_verbose()) {
        const char *dev = nmzp_get_str(rp.v, "device");
        printf("(computed on %s, device %s%s)\n", cli_remote_where(st), dev ? dev : "?",
               apply ? "; the model's version changed in place" : "");
    }
    *lines = text.data; /* the view's lines, as the library wrote them: the caller's */
    *n_lines = text.len;
    reply_free(&rp);
    return 0;
}

/* the options of a step or a set that are training options (--lr X, --optimizer adam, ...): "args" */
static int train_args(int argc, char **argv, nmzp_mw *w, int *n_out) {
    int i, n = 0;
    nmzp_mw_key(w, "args");
    nmzp_mw_arr(w);
    for (i = 1; i < argc; i++) {
        nmz_train_opts o = nmz_train_defaults();
        unsigned mask = 0;
        int j = i, r = nmz_train_option(argc, argv, &j, &o, &mask), k;
        if (r < 0) {
            nmzp_mw_end_arr(w);
            return cli_fail("%s", nmz_last_error());
        }
        if (r == 0) continue;
        for (k = i; k <= j; k++) nmzp_mw_str(w, argv[k]);
        n++;
        i = j;
    }
    nmzp_mw_end_arr(w);
    if (n_out) *n_out = n;
    return 0;
}

/* step on a server: the model's current version changes in place; two lines, or the trace (--verbose,
 * --full) or a file (--out) */
static int r_step(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    nmzp_buf lines;
    const char *text = NULL, *out_file = NULL;
    int i, rc = 1, full = cli_full(), seq, nx = 0, nt = 0, print = cli_verbose() || cli_full();
    float xs[4096], ts[4096];
    nmz_trace_recorder *rec = NULL;
    double L = 0, L_after = 0, norm = 0, mx = 0, t0 = cli_now();
    long long step = 0, weights = 0;
    if (!need_model(st) || need_cap(st, "model-ops", "step") || fetch(st)) return 1;
    seq = nmz_net_is_sequence(st->net);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
    begin(&r, "models.step");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (sample_req(st, argc, argv, &r, "step", &text, xs, &nx, ts, &nt) || train_args(argc, argv, &r.w, NULL)) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    if (print || out_file) nmzp_mw_kbool(&r.w, "trace", 1);
    device_arg(st, &r.w);
    nmzp_buf_init(&lines);
    if (remote_download(st, &r, &lines, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&lines);
        return rc;
    }
    nmzp_get_int(rp.v, "step", &step);
    nmzp_get_int(rp.v, "weights", &weights);
    nmzp_get_num(rp.v, "loss", &L);
    nmzp_get_num(rp.v, "loss_after", &L_after);
    nmzp_get_num(rp.v, "update_norm", &norm);
    nmzp_get_num(rp.v, "update_max", &mx);
    if (nmz_trace_recorder_create(&rec) != NMZ_OK || lines_to_rec(&lines, rec)) goto out;
    if (out_file) {
        if (cli_write_trace(out_file, rec, st->remote.model, xs, nx, text, ts, nt)) goto out;
        if (!cli_verbose()) cli_wrote_file("step", out_file);
    }
    if (print) {
        print_opts po;
        memset(&po, 0, sizeof po);
        po.full = full;
        po.max_rows = full ? 0 : 12;
        po.max_terms = full ? 0 : 6;
        if (cli_verbose()) {
            const char *dev = nmzp_get_str(rp.v, "device");
            printf("(computed on %s, device %s; the model's version changed in place)\n", cli_remote_where(st),
                   dev ? dev : "?");
        }
        if (seq) printf("STEP of one sequence: every value of the forward and backward pass\n");
        else printf("STEP for one sample: every value of the forward and backward pass\n");
        po.ascii = print_is_ascii();
        po.legend = cli_explain();
        nmz_explain_trace(rec, st->net, &po, 1, NULL, cli_print_line, NULL); /* the events of the file, shown here */
        printf("Weights updated (step %lld). Loss before: %.6g\n", step, L);
    } else {
        printf("step %lld done in %s, loss %.4g -> %.4g\n", step, CLI_DUR(cli_now() - t0), L, L_after); /* one line */
        (void)weights;
    }
    cli_json_num("loss", L);
    cli_json_bool("applied", 1);
    cli_json_int("step", step);
    cli_json_num("loss_after", L_after);
    cli_json_num("update_norm", norm);
    cli_json_num("update_max", mx);
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    reply_free(&rp);
    nmzp_buf_free(&lines);
    return rc;
}

/* gradcheck on a server: it reads the model */
static int r_gradcheck(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *text = NULL;
    const nmzp_val *worst;
    int nx = 0, nt = 0, rc;
    float xs[4096], ts[4096];
    long long checked = 0, failures = 0, kinks = 0, layer = 0, index = 0;
    double maxabs = 0, an = 0, nu = 0;
    if (!need_model(st) || need_cap(st, "model-ops", "gradcheck") || fetch(st)) return 1;
    begin(&r, "models.gradcheck");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (sample_req(st, argc, argv, &r, "gradcheck", &text, xs, &nx, ts, &nt)) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_get_int(rp.v, "checked", &checked);
    nmzp_get_int(rp.v, "failures", &failures);
    nmzp_get_int(rp.v, "kinks", &kinks);
    nmzp_get_num(rp.v, "max_abs_error", &maxabs);
    worst = nmzp_get(rp.v, "worst");
    nmzp_get_int(worst, "layer", &layer);
    nmzp_get_int(worst, "index", &index);
    nmzp_get_num(worst, "analytic", &an);
    nmzp_get_num(worst, "numeric", &nu);
    printf("Numerical gradient check: %lld gradients compared with (L(w+e) - L(w-e)) / 2e, e = 0.001\n", checked);
    printf("  max |backprop - numeric| = %.3g\n", maxabs);
    printf("  largest mismatch: %s of %s %lld, index %lld: backprop %.6g vs numeric %.6g\n",
           nmzp_get_str(worst, "param") ? nmzp_get_str(worst, "param") : "?", layer < 0 ? "input" : "layer",
           layer < 0 ? 0 : layer, index, an, nu);
    if (kinks) printf("  skipped %lld check(s) at kinks (a relu, a max-pool or an l1 residual switching within +-e)\n", kinks);
    cli_json_int("checked", checked);
    cli_json_int("failures", failures);
    cli_json_int("kinks", kinks);
    cli_json_num("max_abs_error", maxabs);
    cli_json_bool("passed", failures == 0);
    if (failures == 0) printf("PASS: backpropagation agrees with the numerical derivative\n");
    else printf("FAIL: %lld gradient(s) differ\n", failures);
    reply_free(&rp);
    return failures ? 1 : 0;
}

/* reinit on a server: a new version with new random weights */
static int r_reinit(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    uint64_t seed = nmz_random_seed(); /* without SEED: new weights each time (sent, so any server uses it) */
    long long v = 0;
    int rc;
    if (!need_model(st) || need_cap(st, "model-ops", "reinit")) return 1;
    if (argc > 2 || (argc == 2 && !cli_parse_u64(argv[1], &seed))) return cli_fail("usage: reinit [SEED]%s", NULL);
    begin(&r, "models.reinit");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_kint(&r.w, "seed", (long long)seed);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_get_int(nmzp_get(rp.v, "model"), "version", &v);
    printf("New random weights (seed %llu); training steps and optimizer state reset (version %lld on %s).\n",
           (unsigned long long)seed, v, cli_remote_where(st));
    cli_json_int("seed", (long long)seed);
    reply_free(&rp);
    return 0;
}

/* set on a server: the settings stored with the model, in place (models.set) */
static int r_set(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    int i, rc, train = 0;
    char changed[600] = "";
    size_t w = 0;
    const char *norm = NULL;
    cli_gen_set gs;
    memset(&gs, 0, sizeof gs);
    if (cli_set_pairs(argc, argv)) return 1;
    if (!need_model(st) || need_cap(st, "model-ops", "set")) return 1;
    for (i = 1; i < argc; i += 2) {
        int j = i, g2 = cli_gen_setting(argc, argv, &j, &gs);
        if (g2 < 0) return 1;
        if (g2 > 0) {
            continue; /* in gs */
        } else if (!strcmp(argv[i], "normalize")) {
            norm = argv[i + 1];
        } else if (nmz_train_setting_index(argv[i]) >= 0) {
            train = 1;
            if (w < sizeof changed)
                w += (size_t)snprintf(changed + w, sizeof changed - w, "%s%s %s", w ? ", " : "", argv[i], argv[i + 1]);
        } else {
            return cli_fail("unknown setting '%s' (see `help set`)", argv[i]);
        }
    }
    if ((gs.has_chat_user || gs.has_chat_agent) && need_cap(st, "chat", "set chat-user or chat-agent")) return 1;
    if ((gs.has_length || gs.has_temperature || gs.has_end) &&
        need_cap(st, "generate-settings", "set length, temperature or end"))
        return 1;
    if (train && need_cap(st, "training-settings", "set a training setting")) return 1;
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (norm) nmzp_mw_kstr(&r.w, "normalize", norm);
    if (gs.has_length) nmzp_mw_kint(&r.w, "length", gs.length); /* 0: none */
    if (gs.has_temperature) nmzp_mw_kfloat(&r.w, "temperature", gs.temperature);
    if (gs.has_end) nmzp_mw_kstr(&r.w, "end", gs.end);
    if (gs.has_chat_user) nmzp_mw_kstr(&r.w, "chat_user", gs.chat_user); /* "": none */
    if (gs.has_chat_agent) nmzp_mw_kstr(&r.w, "chat_agent", gs.chat_agent);
    if (train) { /* {"lr": "0.005", ...}: the words and values as `set` takes them */
        nmzp_mw_key(&r.w, "settings");
        nmzp_mw_map(&r.w);
        for (i = 1; i < argc; i += 2)
            if (nmz_train_setting_index(argv[i]) >= 0) nmzp_mw_kstr(&r.w, argv[i], argv[i + 1]);
        nmzp_mw_end_map(&r.w);
    }
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    if (norm) printf("Normalization: %s (fitted at the next train)\n", nmzp_get_str(rp.v, "normalize") ? nmzp_get_str(rp.v, "normalize") : norm);
    if (gs.has_chat_user || gs.has_chat_agent) {
        const nmzp_val *cv = nmzp_get(rp.v, "chat");
        const char *u = nmzp_get_str(cv, "user"), *ag = nmzp_get_str(cv, "agent");
        printf("Chat: ");
        cli_print_chat_text(u && *u ? u : NULL, ag && *ag ? ag : NULL);
    }
    if (gs.has_length || gs.has_temperature || gs.has_end) {
        const nmzp_val *gv = nmzp_get(rp.v, "generate");
        long long gl = 0;
        double gt = 0;
        nmzp_get_int(gv, "length", &gl);
        nmzp_get_num(gv, "temperature", &gt);
        printf("Generation: ");
        cli_print_gen_settings((int)gl, gt, nmzp_get_str(gv, "end"));
        cli_json_gen((int)gl, gt, nmzp_get_str(gv, "end"));
    }
    if (train) {
        const nmzp_val *tv = nmzp_get(rp.v, "training");
        int k;
        printf("Training: %s (stored with the model on %s; `train --NAME VALUE` changes one run only)\n", changed,
               cli_remote_where(st));
        cli_json_begin_obj("training");
        for (k = 0; k < nmz_train_setting_count(); k++) {
            const char *v = nmzp_get_str(tv, nmz_train_setting_name(k));
            if (v) cli_json_str(nmz_train_setting_name(k), v);
        }
        cli_json_end_obj();
    }
    st->remote.fetched = 0; /* the stored settings changed: fetched again for show */
    reply_free(&rp);
    return 0;
}

/* ---------------------------------------------------------------- import */

/* one of an import's files on the server: what it holds already is not sent again (models.import_offset), the
 * rest goes from there, and a lost connection resumes from what arrived. 0, or 1 with the error printed */
static int import_file(cli_state *st, const char *model, const nmz_import_file *f, char hex[65], long long *size) {
    static const int wait_s[] = {2, 5, 10};
    req r;
    reply rp;
    int attempt, rc;
    long long have = 0, mtime = 0;
    if (cli_file_stamp(f->path, size, &mtime) || remote_file_sha256(f->path, hex)) return cli_fail_file(NULL, f->path);
    for (attempt = 0;; attempt++) {
        nmzp_client *c = remote_client(st);
        FILE *in;
        have = 0;
        begin(&r, "models.import_offset");
        nmzp_mw_kstr(&r.w, "name", model);
        nmzp_mw_kint(&r.w, "size", *size);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        if (remote_call(st, &r, &rp) != 0) {
            rc = server_error(st, &rp);
            reply_free(&rp);
            return rc;
        }
        nmzp_get_int(rp.v, "offset", &have);
        reply_free(&rp);
        if (have < 0 || have > *size) have = 0;
        if (have == *size) { /* there already, whole */
            if (cli_verbose()) printf("  %s: on the server already (%.1f MiB)\n", f->rel, *size / 1048576.0);
            return 0;
        }
        if (have > 0)
            printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", f->rel,
                   have / 1048576.0, *size / 1048576.0);
        if (!(in = cli_fopen(f->path, "rb")) || cli_fseek64(in, have)) {
            if (in) fclose(in);
            return cli_fail_file(NULL, f->path);
        }
        begin(&r, "models.import_upload");
        nmzp_mw_kstr(&r.w, "name", model);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        nmzp_mw_kint(&r.w, "offset", have);
        nmzp_mw_kint(&r.w, "size", *size); /* the whole file's; the stream is the bytes from offset */
        nmzp_mw_end_map(&r.w);
        memset(&rp, 0, sizeof rp);
        rp.status = c ? nmzp_call_upload(c, &r.b, (uint64_t)(*size - have), file_read, in, &rp.v, &rp.e) : -1;
        nmzp_buf_free(&r.b);
        fclose(in);
        if (rp.status == 0) {
            reply_free(&rp);
            if (cli_verbose()) printf("  %s: uploaded (%.1f MiB)\n", f->rel, (*size - have) / 1048576.0);
            return 0;
        }
        if (rp.status > 0 || attempt == 3) {
            rc = server_error(st, &rp);
            if (rp.status < 0)
                fprintf(stderr, "  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
            reply_free(&rp);
            return rc;
        }
        fprintf(stderr, "(the connection to %s was lost during the upload of %s: %s; trying again in %d s, from what the "
                        "server received)\n",
                cli_remote_where(st), f->rel, rp.e.message, wait_s[attempt]);
        reply_free(&rp);
        cli_sleep_ms(wait_s[attempt] * 1000);
    }
}

/* import on a server: the files the library's import reads (nmz_import_files) are uploaded, then imported there
 * at the same relative paths: the same model as a local import. NAME: --name, else the file's or folder's name */
static int r_import(cli_state *st, int argc, char **argv) {
    nmz_import_file *fl = NULL;
    const char *path = NULL, *named = NULL;
    char rel[400], name[80], hexes[16][65], base[1200];
    long long sizes[16], total = 0;
    int nf = 0, i, overwrite = 0, rc = 1;
    req r;
    reply rp;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--name") && i + 1 < argc) named = argv[++i];
        else if (!strcmp(argv[i], "--overwrite")) overwrite = 1;
        else if (argv[i][0] == '-' || path) return cli_fail("usage: import FILE|DIR [--name NAME] [--overwrite] (on a server)%s", "");
        else path = argv[i];
    }
    if (!path) return cli_fail("usage: import FILE|DIR [--name NAME] [--overwrite] (on a server)%s", "");
    if (need_cap(st, "model-import", "import")) return 1;
    if (named && !nmzp_name_valid(named)) return cli_fail("'%s' is not a model name (letters, digits, . _ -)", named);
    if (nmz_import_files(path, &fl, &nf, rel, sizeof rel) != NMZ_OK) return cli_lib_fail("import");
    if (nf > 16) {
        free(fl);
        return cli_fail("import: more than 16 files%s", "");
    }
    if (named) {
        snprintf(name, sizeof name, "%s", named);
    } else { /* the folder's name, or the file's without its extension */
        size_t n;
        char *dot;
        snprintf(base, sizeof base, "%s", path);
        while ((n = strlen(base)) > 1 && (base[n - 1] == '/' || base[n - 1] == '\\')) base[n - 1] = '\0';
        if (!cli_is_dir(path) && (dot = strrchr(base, '.')) != NULL && !strchr(dot, '/') && !strchr(dot, '\\')) *dot = '\0';
        name_from_file(base, name, sizeof name);
    }
    if (!overwrite) { /* a name in use: said before anything is sent */
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", name);
        if (remote_call(st, &r, &rp) == 0) {
            reply_free(&rp);
            free(fl);
            return cli_fail_hint("a model named '%s' exists on the server", name,
                                 "`import ... --overwrite` replaces it, `import ... --name OTHER` names this one");
        }
        reply_free(&rp);
    }
    for (i = 0; i < nf; i++) { /* each file, what the server does not hold yet */
        if (import_file(st, name, &fl[i], hexes[i], &sizes[i])) {
            free(fl);
            return 1;
        }
        total += sizes[i];
    }
    begin(&r, "models.import");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "import", rel);
    if (overwrite) nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    nmzp_mw_key(&r.w, "files");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < nf; i++) {
        nmzp_mw_map(&r.w);
        nmzp_mw_kstr(&r.w, "path", fl[i].rel);
        nmzp_mw_kstr(&r.w, "sha256", hexes[i]);
        nmzp_mw_kint(&r.w, "size", sizes[i]);
        nmzp_mw_end_map(&r.w);
    }
    nmzp_mw_end_arr(&r.w);
    free(fl);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    {
        long long params = 0, ctx = 0;
        const char *fmt = nmzp_get_str(rp.v, "format"), *dq = nmzp_get_str(rp.v, "dequantised");
        char size[32];
        nmzp_get_int(rp.v, "params", &params);
        nmzp_get_int(rp.v, "context", &ctx);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.from_file[0] = '\0';
        st->remote.fetched = 0;
        printf("Imported %s as %s on %s: %s parameters, context %lld tokens\n", path, name, cli_remote_where(st),
               cli_fmt_count(params, size, sizeof size), ctx);
        if (dq) printf("Weights dequantised to float32 from %s.\n", dq);
        if (cli_verbose()) printf("(%d file%s, %.1f MiB; format %s)\n", nf, nf == 1 ? "" : "s", total / 1048576.0, fmt ? fmt : "?");
        cli_json_str("name", name);
        cli_json_str("format", fmt ? fmt : "");
        if (dq) cli_json_str("dequantised", dq);
        cli_json_int("params", params);
        cli_json_int("context", ctx);
        rc = 0;
    }
    reply_free(&rp);
    return rc;
}

/* ------------------------------------------------------------------ chat */

int cli_remote_chat_open(cli_state *st, char *sid, size_t n) {
    req r;
    reply rp;
    char dev[16];
    int rc;
    if (!need_model(st) || need_cap(st, "chat", "chat")) return 1;
    begin(&r, "chat.open");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    device_arg(st, &r.w); /* the session computes every turn there (without it, the server's default) */
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    snprintf(sid, n, "%s", nmzp_get_str(rp.v, "session") ? nmzp_get_str(rp.v, "session") : "");
    snprintf(dev, sizeof dev, "%s", nmzp_get_str(rp.v, "device") ? nmzp_get_str(rp.v, "device") : "?");
    reply_free(&rp);
    if (!sid[0]) return cli_fail("chat: %s gave no session", cli_remote_where(st));
    cli_timing("chat: session %s on the server, device %s", sid, dev);
    return 0;
}

static int chat_piece(void *user, const void *p, size_t n) { return cli_chat_piece(user, (const char *)p, n); }

int cli_remote_chat_turn(cli_state *st, const char *sid, const nmz_gen_opts *g, cli_answer *a, int *reused) {
    req r;
    reply rp;
    nmzp_client *c = remote_client(st);
    nmzp_val *head = NULL, *end = NULL;
    nmzp_error e;
    int k, rc;
    long long v = 0;
    *reused = 0;
    begin(&r, "chat.turn");
    nmzp_mw_kstr(&r.w, "session", sid);
    if (nmzp_utf8_valid(g->prime, strlen(g->prime))) nmzp_mw_kstr(&r.w, "prime", g->prime);
    else nmzp_mw_kbin(&r.w, "prime", g->prime, strlen(g->prime)); /* a byte-level model's answer, as bytes */
    nmzp_mw_kint(&r.w, "length", g->length);
    nmzp_mw_kfloat(&r.w, "temperature", g->temperature);
    nmzp_mw_kint(&r.w, "top_k", g->top_k);
    nmzp_mw_kint(&r.w, "seed", (long long)g->seed);
    if (g->context > 0) nmzp_mw_kint(&r.w, "context", g->context);
    nmzp_mw_key(&r.w, "stop");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < g->n_stops; k++) nmzp_mw_str(&r.w, g->stops[k]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_map(&r.w);
    memset(&rp, 0, sizeof rp);
    memset(&e, 0, sizeof e);
    if (!c) snprintf(e.message, sizeof e.message, "%s", st->remote.no_login ? "" : "out of memory");
    rc = c ? nmzp_call_download_end(c, &r.b, &head, chat_piece, a, &end, &e) : -1;
    nmzp_buf_free(&r.b);
    nmzp_val_free(head);
    if (rc != 0) {
        printf("\n");
        rp.status = rc;
        rp.e = e;
        return server_error(st, &rp);
    }
    if (nmzp_get_int(end, "reused", &v)) *reused = (int)v; /* positions of the prompt the server's cache gave */
    nmzp_val_free(end);
    return 0;
}

void cli_remote_chat_close(cli_state *st, const char *sid) {
    req r;
    reply rp;
    begin(&r, "chat.close");
    nmzp_mw_kstr(&r.w, "session", sid);
    remote_call(st, &r, &rp); /* the server ends it with the connection anyway */
    reply_free(&rp);
}

/* compare in remote mode: model `name`'s last-position-only pass over text, as trace events (models.trace
 * with last_only) */
int cli_remote_survival(cli_state *st, const char *name, const int *ids, int n, int layer_n, nmzp_val **out) {
    req r;
    reply rp;
    *out = NULL;
    if (need_cap(st, "trace-views", "compare")) return 1;
    begin(&r, "models.survival");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "ids"); /* the text as the program encoded it */
    nmzp_mw_i32(&r.w, ids, (size_t)n);
    nmzp_mw_kint(&r.w, "layer", layer_n);
    device_arg(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc ? rc : 1;
    }
    *out = rp.v; /* the caller's */
    rp.v = NULL;
    reply_free(&rp);
    return 0;
}

/* --------------------------------------------------------------- show */

static int show_device_remote(cli_state *st) {
    req r;
    reply rp;
    const nmzp_val *b;
    size_t i;
    begin(&r, "server.capabilities");
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    b = nmzp_get(rp.v, "backends");
    if (!cli_full()) { /* the device and whether it is ready; the backends, GPU states and drivers: --full */
        const char *dev = st->device_set ? st->device : nmzp_get_str(rp.v, "default_device");
        const char *why = NULL, *what = NULL;
        int ready = 0;
        for (i = 0; b && i < b->n; i++) {
            const char *nm = nmzp_get_str(b->items[i], "name");
            if (nm && dev && !strcmp(nm, dev)) {
                nmzp_get_bool(b->items[i], "available", &ready);
                why = nmzp_get_str(b->items[i], "reason");
                what = nmzp_get_str(b->items[i], "device");
            }
        }
        if (ready) printf("Device: %s, ready (%s%s%s)\n", dev ? dev : "?", st->device_set ? "" : "the server's default: ",
                          what ? what : "", "");
        else printf("Device: %s, not usable: %s\n", dev ? dev : "?", why ? why : "?");
        cli_json_str("device", dev);
        cli_json_bool("ready", ready);
        reply_free(&rp);
        return 0;
    }
    printf("Device on %s: %s (the server's default; --device or `set device` asks for another)\n",
           cli_remote_where(st), nmzp_get_str(rp.v, "default_device"));
    for (i = 0; b && i < b->n; i++) {
        const nmzp_val *x = b->items[i];
        int av = 0;
        double tot = 0, fr = 0, used = 0, lim = 0;
        nmzp_get_bool(x, "available", &av);
        if (!av) {
            printf("  %-6s not usable: %s\n", nmzp_get_str(x, "name"), nmzp_get_str(x, "reason"));
        } else if (nmzp_get_num(x, "memory_total_mb", &tot)) {
            char free_s[48];
            nmzp_get_num(x, "memory_used_mb", &used);
            nmzp_get_num(x, "memory_limit_mb", &lim);
            if (nmzp_get_num(x, "memory_free_mb", &fr)) snprintf(free_s, sizeof free_s, "%.0f free", fr);
            else snprintf(free_s, sizeof free_s, "free not asked: released"); /* nil: asking would start it again */
            printf("  %-6s ready: %s, compute capability %s, %.0f MiB (%s; jobs hold %.1f MiB, may hold %.0f)\n",
                   nmzp_get_str(x, "name"), nmzp_get_str(x, "device"),
                   nmzp_get_str(x, "compute_capability") ? nmzp_get_str(x, "compute_capability") : "?", tot, free_s,
                   used, lim);
            { /* the server's per-thread GPU states: as many as compute at once, never one per request */
                long long ns = 0, nb = 0;
                double smb = 0;
                if (nmzp_get_int(x, "thread_states", &ns)) {
                    nmzp_get_int(x, "thread_states_busy", &nb);
                    nmzp_get_num(x, "thread_states_mb", &smb);
                    printf("         per-thread GPU states: %lld (%lld held by a thread now), %.1f MiB of the %.1f MiB "
                           "held\n",
                           ns, nb, smb, used);
                    cli_json_int("gpu_thread_states", ns);
                    cli_json_num("gpu_held_mb", used);
                }
            }
            if (nmzp_get_str(x, "gpu_driver")) { /* the server's GPU driver and cuDNN */
                const char *dn = nmzp_get_str(x, "cudnn");
                long long calls = 0;
                nmzp_get_int(x, "cudnn_convs", &calls);
                if (dn)
                    printf("         GPU driver: %s by default (cuDNN %s there, %lld convolution calls so far; "
                           "--gpu-driver chooses per command)\n",
                           nmzp_get_str(x, "gpu_driver"), dn, calls);
                else
                    printf("         GPU driver: %s by default (cuDNN not available there: %s)\n",
                           nmzp_get_str(x, "gpu_driver"), nmzp_get_str(x, "cudnn_reason") ? nmzp_get_str(x, "cudnn_reason") : "?");
                cli_json_str("server_gpu_driver", nmzp_get_str(x, "gpu_driver"));
                cli_json_str("server_cudnn", dn);
            }
        } else {
            const char *ck = nmzp_get_str(x, "cpu_kernels");
            printf("  %-6s ready: %s", nmzp_get_str(x, "name"), nmzp_get_str(x, "device"));
            if (ck) { /* the server's CPU kernels (fast or reference) */
                printf(", CPU kernels %s (%s)", ck, nmzp_get_str(x, "cpu_isa") ? nmzp_get_str(x, "cpu_isa") : "?");
                cli_json_str("server_cpu_kernels", ck);
            }
            printf("\n");
        }
        { /* what the server holds on the GPU */
            const nmzp_val *h = nmzp_get(x, "holding");
            int rel = 0;
            double idle = 0, left = 0, keep = 0, total = 0;
            long long inuse = 0, mins = 0, sessions = 0;
            const char *why = h ? nmzp_get_str(h, "release_reason") : NULL;
            double ago = -1;
            if (h && h->type == NMZP_MAP) {
                nmzp_get_bool(h, "released", &rel);
                nmzp_get_int(h, "in_use", &inuse);
                nmzp_get_int(h, "sessions", &sessions); /* chat sessions keep their model and cache there */
                nmzp_get_int(h, "idle_release_minutes", &mins);
                nmzp_get_num(h, "released_mb_total", &total);
                char when[48] = "";
                if (nmzp_get_num(h, "released_s", &ago) && ago >= 0) snprintf(when, sizeof when, ", %s ago", CLI_DUR(ago));
                if (rel && why && !strcmp(why, "request")) /* the reason the server gives */
                    printf("         holding: nothing (released by `release`%s; the next GPU job starts it again)\n", when);
                else if (rel && why)
                    printf("         holding: nothing (released after %lld idle minutes%s; the next GPU job starts it again)\n",
                           mins, when);
                else if (rel) /* an older server does not say why */
                    printf("         holding: nothing (released; the next GPU job starts it again)\n");
                else if (inuse || sessions) {
                    printf("         holding: in use by");
                    if (inuse) printf(" %lld job(s) or request(s)%s", inuse, sessions ? " and" : "");
                    if (sessions) printf(" %lld chat session(s)", sessions);
                    printf("\n");
                } else if (nmzp_get_num(h, "idle_s", &idle)) {
                    printf("         holding: idle %s", CLI_DUR(idle));
                    if (nmzp_get_num(h, "release_in_s", &left)) printf(", released in %s", CLI_DUR(left));
                    else printf(" (never released: gpu_idle_release_minutes = 0)");
                    if (nmzp_get_num(h, "keep_alive_s", &keep)) printf(" (kept alive %s more)", CLI_DUR(keep));
                    printf("\n");
                } else
                    printf("         holding: nothing yet (no GPU job since the start)\n");
                cli_json_bool("gpu_released", rel);
            }
        }
    }
    reply_free(&rp);
    begin(&r, "server.info");
    if (remote_call(st, &r, &rp) == 0) {
        /* the protocol both sides speak: the smaller minor of the two (PROTOCOL §5.4), as the handshake agreed it */
        const nmzp_client *c = remote_client(st);
        char agreed[16], own[48] = "";
        snprintf(agreed, sizeof agreed, "%d.%d", c ? c->major : 0, c ? c->minor : 0);
        if (strcmp(agreed, NMZP_PROTOCOL)) snprintf(own, sizeof own, " (this program speaks %s)", NMZP_PROTOCOL);
        printf("Server: %s %s, protocol %s%s, library %s; you are %s (session %s)\n", nmzp_get_str(rp.v, "name"),
               nmzp_get_str(rp.v, "version"), agreed, own, nmzp_get_str(rp.v, "library"),
               nmzp_get_str(nmzp_get(rp.v, "user"), "name"), nmzp_get_str(rp.v, "session"));
        cli_json_str("protocol", agreed);
    }
    reply_free(&rp);
    return 0;
}

/* show importance: a job on the server, ranked and printed here */
/* an importance job's result as the library's struct (the program prints both alike) */
static void importance_clear(nmz_importance *imp) {
    int i;
    if (imp->names)
        for (i = 0; i < imp->n_groups; i++) free(imp->names[i]);
    free(imp->names);
    free(imp->size);
    free(imp->delta);
    free(imp->ci);
    free(imp->weight);
    free(imp->seeds);
    free(imp->repeat_delta);
    free(imp->target_base);
    free(imp->target_delta);
    free(imp->target_ci);
    memset(imp, 0, sizeof *imp);
}

static int importance_decode(const nmzp_val *res, nmz_importance *imp) {
    const nmzp_val *g = nmzp_get(res, "groups"), *seeds = nmzp_get(res, "seeds"), *tb = nmzp_get(res, "target_base");
    long long v = 0;
    size_t k, n = g && g->type == NMZP_ARRAY ? g->n : 0, t;
    memset(imp, 0, sizeof *imp);
    if (!n) return cli_fail("the server's importance result has no groups%s", NULL);
    imp->n_groups = (int)n;
    imp->samples = nmzp_get_int(res, "samples", &v) ? (int)v : 0;
    imp->repeats = nmzp_get_int(res, "repeats", &v) ? (int)v : 0;
    {
        int b = 0;
        imp->stopped = nmzp_get_bool(res, "stopped", &b) && b; /* a cancel's finished groups (an older server: repeats) */
    }
    imp->base_loss = num_or_nan(res, "base_loss");
    imp->scale_ratio = num_or_nan(res, "scale_ratio");
    imp->names = calloc(n, sizeof *imp->names);
    imp->size = calloc(n, sizeof *imp->size);
    imp->delta = calloc(n, sizeof *imp->delta);
    imp->ci = calloc(n, sizeof *imp->ci);
    imp->weight = calloc(n, sizeof *imp->weight);
    if (!imp->names || !imp->size || !imp->delta || !imp->ci || !imp->weight) return cli_fail("out of memory%s", NULL);
    /* a server with importance-outputs: the seeds, each repeat, each target's term */
    if (seeds && seeds->type == NMZP_ARRAY && (int)seeds->n == imp->repeats && imp->repeats > 0 &&
        (imp->seeds = calloc(seeds->n, sizeof *imp->seeds)) != NULL &&
        (imp->repeat_delta = calloc(n * seeds->n, sizeof *imp->repeat_delta)) != NULL)
        for (k = 0; k < seeds->n; k++) imp->seeds[k] = nmzp_int(seeds->items[k], &v) ? (uint64_t)v : 0;
    if (tb && tb->type == NMZP_ARRAY && tb->n > 0 && (imp->target_base = calloc(tb->n, sizeof *imp->target_base)) != NULL &&
        (imp->target_delta = calloc(n * tb->n, sizeof *imp->target_delta)) != NULL) {
        imp->n_targets = (int)tb->n;
        if (nmzp_get(g->items[0], "targets_ci95") && (imp->target_ci = malloc(n * tb->n * sizeof *imp->target_ci)) != NULL)
            for (t = 0; t < n * tb->n; t++) imp->target_ci[t] = NAN; /* each target's 95% half-width, read below */
        for (t = 0; t < tb->n; t++)
            if (!nmzp_num(tb->items[t], &imp->target_base[t])) imp->target_base[t] = NAN;
    }
    for (k = 0; k < n; k++) {
        const nmzp_val *x = g->items[k], *rp = nmzp_get(x, "repeats"), *tg = nmzp_get(x, "targets");
        imp->names[k] = cli_strdup(nmzp_get_str(x, "name") ? nmzp_get_str(x, "name") : "?");
        imp->size[k] = nmzp_get_int(x, "inputs", &v) ? (int)v : 0;
        imp->delta[k] = num_or_nan(x, "delta");
        imp->ci[k] = num_or_nan(x, "ci95");
        imp->weight[k] = num_or_nan(x, "weight_rms");
        for (t = 0; imp->repeat_delta && rp && t < rp->n && (int)t < imp->repeats; t++)
            if (!nmzp_num(rp->items[t], &imp->repeat_delta[k * imp->repeats + t])) imp->repeat_delta[k * imp->repeats + t] = NAN;
        for (t = 0; imp->target_delta && tg && t < tg->n && (int)t < imp->n_targets; t++)
            if (!nmzp_num(tg->items[t], &imp->target_delta[k * imp->n_targets + t]))
                imp->target_delta[k * imp->n_targets + t] = NAN;
        {
            const nmzp_val *tc = nmzp_get(x, "targets_ci95");
            for (t = 0; imp->target_ci && tc && t < tc->n && (int)t < imp->n_targets; t++)
                if (!nmzp_num(tc->items[t], &imp->target_ci[k * imp->n_targets + t])) imp->target_ci[k * imp->n_targets + t] = NAN;
        }
    }
    return 0;
}

static int r_importance(cli_state *st, int argc, char **argv) {
    const char *data = NULL, *groups = NULL;
    long repeats = 0, seed = -1, limit = 0, sample = 0;
    char ds[96], jid[32] = "", *gbuf = NULL;
    int i, rc = 1;
    req r;
    reply rp;
    follow s;
    nmzp_val *res = NULL;
    nmz_importance imp;
    cli_data_opts d;
    cli_data_defaults(&d);
    memset(&s, 0, sizeof s);
    memset(&imp, 0, sizeof imp);
    if (!need_model(st)) return 1;
    for (i = 2; i < argc; i++) {
        int dr = cli_is_option(argv[i]) ? cli_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) return 1;
        if (dr) continue;
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(argv[i], "--groups") && i + 1 < argc) groups = argv[++i];
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atol(argv[++i]);
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atol(argv[++i]); /* N rows at random */
        else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) d.header = !strcmp(argv[i], "--header");
        else return cli_fail("unknown argument '%s' for show importance", argv[i]);
    }
    if (!data)
        return cli_fail("usage: show importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N] [--limit N]%s",
                        NULL);
    if (groups && cli_groups_arg(groups, &gbuf)) return 1;
    if (remote_client(st) && fetch_caps(st)) goto out;
    if (sample != 0 && sample < 2) return cli_fail("--sample N: 2 or more rows%s", "");
    if (need_cap(st, "importance-jobs", "show importance") || (sample && need_cap(st, "importance-partial", "--sample")) ||
        selection_caps(st, &d) ||
        remote_data(st, data, 1, 0, ds, sizeof ds))
        goto out;
    if ((groups || seed >= 0) && !nmzp_client_has(remote_client(st), "importance-outputs")) {
        char lacks[600];
        cli_server_lacks(st, lacks, sizeof lacks);
        fprintf(stderr,
                "note: %s runs %s, older than this program; it lacks: %s. There:\n"
                "  - an input belongs to one group only (a later group takes it from an earlier one)\n"
                "  - --seed %s: one generator draws every permutation of every group and repeat, so the same seed "
                "gives the same ranking there, but there is no seed per repeat (a repeat cannot be run alone) and "
                "the groups are not compared on the same draws\n"
                "  - there is no term per target\n",
                cli_remote_where(st), cli_server_build(st), lacks,
                seed >= 0 ? "still decides the permutations" : "(1 when not given) decides the permutations");
    }
    begin(&r, "jobs.importance");
    nmzp_mw_kstr(&r.w, "model", st->remote.model);
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (groups) nmzp_mw_kstr(&r.w, "groups", gbuf ? gbuf : groups);
    if (repeats > 0) nmzp_mw_kint(&r.w, "repeats", repeats);
    if (seed >= 0) nmzp_mw_kint(&r.w, "seed", seed);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (sample > 0) nmzp_mw_kint(&r.w, "sample", sample);
    if (d.header >= 0) nmzp_mw_kbool(&r.w, "header", d.header);
    put_selection(&r.w, &d);
    device_arg(st, &r.w);
    keep_alive_arg(st, &r.w);
    job_extras(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        goto out;
    }
    snprintf(jid, sizeof jid, "%s", nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    reply_free(&rp);
    if (st->remote.detach) {
        rc = print_detached(st, jid, "importance", 0);
        goto out;
    }
    s.quiet = 1;
    if (follow_job(st, jid, &s)) goto out;
    res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
    if (importance_decode(res, &imp)) goto out;
    cli_print_importance(&imp, data);
    if (cli_verbose()) printf("(computed on %s, job %s)\n", cli_remote_where(st), jid);
    rc = 0;
out:
    importance_clear(&imp);
    nmzp_val_free(res);
    nmzp_buf_free(&s.result);
    free(gbuf);
    return rc;
}

/* -------------------------------------------------------------- jobs wait MODEL */

/* a job's id, not a model's name: jN */
static int is_job_id(const char *s) {
    size_t k = 1;
    if (s[0] != 'j' || !s[1]) return 0;
    while (s[k] >= '0' && s[k] <= '9') k++;
    return !s[k];
}

typedef struct stage_job {
    char id[32];
    long long k;    /* its place in the plan, 1-based */
    double secs;    /* a finished one's time */
    int finished;
} stage_job;

static int cmp_stage(const void *a, const void *b) {
    long long x = ((const stage_job *)a)->k, y = ((const stage_job *)b)->k;
    return x < y ? -1 : x > y;
}

/* a finished stage in one line: its version, its losses, its time (*secs, when it succeeded) */
static int stage_end_line(cli_state *st, const stage_job *sj, long long n, double *secs) {
    reply rp;
    const char *state, *saved, *at;
    const nmzp_val *res;
    double loss = NAN, val = NAN, el = 0;
    int ok;
    if (job_status(st, sj->id, &rp)) return 1;
    state = nmzp_get_str(rp.v, "state") ? nmzp_get_str(rp.v, "state") : "?";
    saved = nmzp_get_str(rp.v, "version_saved");
    at = saved ? strchr(saved, '@') : NULL;
    res = nmzp_get(rp.v, "result");
    nmzp_get_num(res, "loss", &loss);
    nmzp_get_num(res, "val_loss", &val);
    nmzp_get_num(nmzp_get(rp.v, "progress"), "elapsed_s", &el);
    ok = !strcmp(state, "succeeded");
    printf("  stage %lld/%lld  %-7s %-10s %s", sj->k, n, sj->id, at ? at : "-", state);
    if (!isnan(loss)) printf("  loss %.6g", loss);
    if (!isnan(val)) printf("  val %.6g", val);
    if (ok) {
        printf("  %s", CLI_DUR(el));
        *secs = el;
    }
    else if (nmzp_get_str(nmzp_get(rp.v, "error"), "message")) printf(": %s", nmzp_get_str(nmzp_get(rp.v, "error"), "message"));
    printf("\n");
    fflush(stdout);
    cli_json_begin_obj(NULL);
    cli_json_str("job", sj->id);
    cli_json_int("stage", sj->k);
    cli_json_str("state", state);
    if (!isnan(loss)) cli_json_num("loss", loss);
    if (!isnan(val)) cli_json_num("val_loss", val);
    cli_json_num("elapsed_s", el);
    cli_json_end_obj();
    reply_free(&rp);
    return ok ? 0 : 1;
}

/* jobs wait MODEL: the model's plan (the stages of the batch of its oldest unfinished job, or else its waiting
 * jobs in turn), followed in one live line (the stage, the job's own progress line, the time left for the stage
 * and for the plan), and a line for each stage as it ends */
static int wait_model(cli_state *st, const char *model) {
    req r;
    reply rp;
    const nmzp_val *it, *first = NULL;
    stage_job *sj = NULL;
    long long n = 0, total;
    int m = 0, i, bad = 0;
    double sum = 0;
    int nsum = 0;
    char batch[64] = "";
    begin(&r, "jobs.list");
    nmzp_mw_kint(&r.w, "limit", 1000);
    if (remote_call(st, &r, &rp)) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    it = nmzp_get(rp.v, "items");
    for (i = it ? (int)it->n - 1 : -1; i >= 0; i--) { /* oldest first: the model's oldest unfinished job */
        const nmzp_val *j = it->items[i];
        int gone = 0;
        nmzp_get_bool(j, "model_gone", &gone);
        if (!gone && nmzp_get_str(j, "model") && !strcmp(nmzp_get_str(j, "model"), model) && nmzp_get_str(j, "state") &&
            !job_ended(nmzp_get_str(j, "state"))) {
            first = j;
            break;
        }
    }
    for (i = 0; !first && it && i < (int)it->n; i++) { /* none: its newest plan, ended (its stages' lines) */
        const nmzp_val *j = it->items[i];
        int gone = 0;
        nmzp_get_bool(j, "model_gone", &gone);
        if (!gone && nmzp_get_str(j, "model") && !strcmp(nmzp_get_str(j, "model"), model) &&
            nmzp_get(nmzp_get(j, "stage"), "k"))
            first = j;
    }
    if (!first) {
        reply_free(&rp);
        printf("Model %s on %s: no job running or waiting\n", model, cli_remote_where(st));
        return 0;
    }
    if (nmzp_get(nmzp_get(first, "stage"), "k") && nmzp_get_str(first, "batch")) /* a plan: its batch */
        snprintf(batch, sizeof batch, "%s", nmzp_get_str(first, "batch"));
    sj = calloc(it->n, sizeof *sj);
    if (!sj) {
        reply_free(&rp);
        return cli_fail("out of memory%s", NULL);
    }
    for (i = (int)it->n - 1; i >= 0; i--) {
        const nmzp_val *j = it->items[i], *sg = nmzp_get(j, "stage");
        const char *state = nmzp_get_str(j, "state") ? nmzp_get_str(j, "state") : "?";
        int gone = 0;
        nmzp_get_bool(j, "model_gone", &gone);
        if (gone || !nmzp_get_str(j, "model") || strcmp(nmzp_get_str(j, "model"), model)) continue;
        if (batch[0] ? !nmzp_get_str(j, "batch") || strcmp(nmzp_get_str(j, "batch"), batch) || !nmzp_get(sg, "k")
                  : job_ended(state))
            continue;
        snprintf(sj[m].id, sizeof sj[m].id, "%s", nmzp_get_str(j, "id") ? nmzp_get_str(j, "id") : "?");
        sj[m].finished = job_ended(state);
        if (batch[0]) {
            nmzp_get_int(sg, "k", &sj[m].k);
            nmzp_get_int(sg, "n", &n);
        } else {
            sj[m].k = m + 1;
        }
        if (!strcmp(state, "succeeded") && nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &sj[m].secs)) {
            sum += sj[m].secs; /* the pace of the stages done */
            nsum++;
        }
        m++;
    }
    reply_free(&rp);
    qsort(sj, (size_t)m, sizeof *sj, cmp_stage);
    total = batch[0] && n > 0 ? n : m;
    {
        int done = 0;
        for (i = 0; i < m; i++) done += sj[i].finished;
        if (batch[0]) printf("Plan of model %s on %s: %lld stages (batch %s), %d done\n", model, cli_remote_where(st), total,
                          batch, done);
        else printf("Model %s on %s: %d job%s to wait for\n", model, cli_remote_where(st), m, m == 1 ? "" : "s");
    }
    cli_json_str("model", model);
    cli_json_begin_arr("stages");
    for (i = 0; i < m; i++) {
        cli_prog line;
        if (sj[i].finished) { /* ended before: its line */
            double el = -1;
            bad |= stage_end_line(st, &sj[i], total, &el);
            continue;
        }
        cli_prog_init(&line, 0, 1, 0, 0, 0);
        snprintf(line.lead, sizeof line.lead, "stage %lld/%lld  ", sj[i].k, total);
        detach_begin(st, sj[i].id);
        for (;;) { /* the stage's status every second: on a terminal its line, the plan's time left after it */
            reply sr;
            const char *state;
            int ended;
            if (job_status(st, sj[i].id, &sr)) break;
            state = nmzp_get_str(sr.v, "state");
            ended = !state || job_ended(state);
            if (!ended && line.tty) {
                double per = nsum ? sum / nsum : line.frac >= 0.01 ? (cli_now() - line.t0) / line.frac : -1;
                line.after = per >= 0 ? per * (double)(total - sj[i].k) : -1;
                draw_status(&line, sr.v);
            }
            reply_free(&sr);
            if (ended) break;
            cli_sleep_ms(1000);
        }
        detach_end();
        cli_prog_end(&line);
        {
            double el = -1;
            bad |= stage_end_line(st, &sj[i], total, &el);
            if (el >= 0) { /* the plan's pace, with this stage */
                sum += el;
                nsum++;
            }
        }
    }
    cli_json_end_arr();
    free(sj);
    return bad;
}

/* jobs wait ID...: each job followed to its end, its outcome printed as
 * the command that made it would; 0 when every one succeeded */
/* jobs show ID --follow: the job's progress line, live, then its end as `jobs wait` says it */
int remote_jobs_follow(cli_state *st, const char *id) {
    char *ids[1];
    ids[0] = (char *)id;
    return remote_jobs_wait(st, 1, ids);
}

/* jobs wait: each job's progress line until it ends (watch_job), then its end in a line, as an attached command
 * says it */
int remote_jobs_wait(cli_state *st, int n, char **ids) {
    int k, ok = 0;
    for (k = 0; k < n; k++) {
        follow s;
        nmzp_val *res;
        if (!is_job_id(ids[k])) { /* a model: its plan */
            ok += !wait_model(st, ids[k]);
            continue;
        }
        memset(&s, 0, sizeof s);
        s.quiet = 1; /* the line is watch_job's */
        s.every = 1;
        s.loss = s.acc = s.vloss = s.target = s.psnr = s.vpsnr = NAN;
        s.t0 = cli_now();
        watch_job(st, ids[k]); /* the progress line until it ends; then its end, as before */
        if (follow_job(st, ids[k], &s)) {
            nmzp_buf_free(&s.result);
            continue;
        }
        res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
        if (!strcmp(s.type, "train")) { /* the job, then train's own one-line summary */
            cli_train_end te;
            if (!s.has_early) s.early = s.best > 0 && s.best < s.epochs && s.max_epochs > 0 && s.epochs < s.max_epochs;
            printf("Job %s (train of %s on %s): ", ids[k], s.model, s.dataset);
            memset(&te, 0, sizeof te);
            te.converged = s.converged;
            te.early = s.early;
            te.in_training = s.in_training;
            te.epochs = (long)s.epochs;
            te.best = (long)s.best;
            te.loss = s.loss;
            te.target = s.target;
            te.acc = s.acc;
            te.vloss = s.vloss;
            te.vacc = s.vacc;
            te.psnr = s.psnr;
            te.vpsnr = s.vpsnr;
            te.ce = s.ce;
            te.secs = s.secs >= 0 ? s.secs : cli_now() - s.t0;
            snprintf(te.where, sizeof te.where, "%s", cli_remote_on(st, NULL));
            cli_print_train_summary(&te);
            if (s.out[0]) printf("  trained model: %s\n", s.out);
            ok++;
        } else if (!strcmp(s.type, "predict")) {
            long long rows = 0;
            printf("Job %s (%s of %s on %s) succeeded%s:\n  ", ids[k], s.type, s.model, s.dataset, cli_remote_on(st, NULL));
            double loss = NAN, acc = NAN;
            nmzp_get_int(res, "rows", &rows);
            printf("%lld row%s predicted; `jobs output %s --out FILE.csv` fetches %s", rows, CLI_S(rows), ids[k], rows == 1 ? "it" : "them");
            if (nmzp_get_num(res, "loss", &loss)) {
                nmzp_get_num(res, "accuracy", &acc);
                printf("\n  loss %.6g   ", loss);
                cli_print_acc(acc);
            }
            printf("\n");
            ok++;
        } else {
            nmz_importance imp;
            int cut = !strcmp(s.state, "cancelled");
            printf("Job %s (%s of %s on %s) %s%s:\n  ", ids[k], s.type, s.model, s.dataset,
                   cut ? "cancelled, with the groups it finished" : "succeeded", cli_remote_on(st, NULL));
            if (!importance_decode(res, &imp)) {
                cli_print_importance(&imp, s.dataset);
                ok += !cut;
            }
            importance_clear(&imp);
        }
        cli_json_begin_obj(ids[k]);
        cli_json_str("type", s.type);
        cli_json_str("state", s.state);
        cli_json_end_obj();
        nmzp_val_free(res);
        nmzp_buf_free(&s.result);
        fflush(stdout);
    }
    if (n > 1) printf("%d of %d job(s) succeeded\n", ok, n);
    cli_json_int("succeeded", ok);
    cli_json_int("jobs", n);
    return ok == n ? 0 : 1;
}

/* jobs output ID [--out FILE]: a predict job's rows */
/* an importance job's ranking: its result (a cancel's: the groups it finished), or while it runs the groups
 * finished so far; 1: not an importance job (rows to fetch) */
static int importance_output(cli_state *st, const char *id, const char *path, int *rc) {
    reply rp;
    const nmzp_val *res, *part;
    const char *state, *type, *data;
    nmz_importance imp;
    long long total = 0;
    if (job_status(st, id, &rp)) return 1; /* the rows' request says what is wrong */
    type = nmzp_get_str(rp.v, "type");
    if (!type || strcmp(type, "importance")) {
        reply_free(&rp);
        return 1;
    }
    res = nmzp_get(rp.v, "result");
    part = nmzp_get(rp.v, "partial");
    state = nmzp_get_str(rp.v, "state") ? nmzp_get_str(rp.v, "state") : "?";
    data = nmzp_get_str(rp.v, "dataset") ? nmzp_get_str(rp.v, "dataset") : "?";
    if (res && nmzp_is_nil(res)) res = NULL;
    if (path && strcmp(path, "-")) {
        *rc = cli_fail("an importance job's output is its ranking, printed (--json for its numbers), not a file: drop "
                       "--out%s", "");
    } else if (!res && !part) {
        fprintf(stderr, "error: job %s (importance, %s) has no group finished yet\n", id, state);
        *rc = 1;
    } else if (!(*rc = importance_decode(res ? res : part, &imp))) {
        nmzp_get_int(res ? res : part, "groups_total", &total);
        if (total > imp.n_groups)
            printf("Job %s (%s): the %d group%s finished of %lld\n", id, state, imp.n_groups, CLI_S(imp.n_groups), total);
        cli_print_importance(&imp, data);
        importance_clear(&imp);
    }
    reply_free(&rp);
    return 0;
}

int remote_jobs_output(cli_state *st, const char *id, const char *path) {
    req r;
    reply rp;
    nmzp_buf data;
    FILE *f;
    int done = 0;
    if (!importance_output(st, id, path, &done)) return done;
    nmzp_buf_init(&data);
    begin(&r, "jobs.output");
    nmzp_mw_kstr(&r.w, "id", id);
    if (remote_download(st, &r, &data, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&rp);
    f = !path || !strcmp(path, "-") ? stdout : cli_fopen(path, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len || (f != stdout && fclose(f) != 0)) {
        nmzp_buf_free(&data);
        return cli_fail("cannot write %s", path);
    }
    if (f != stdout) cli_wrote_file("jobs output", path); /* one line */
    nmzp_buf_free(&data);
    return 0;
}

/* release (admin): the server gives the GPU's memory back now */
static int r_release(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    double freed = 0, held = 0;
    int ctx = 0;
    (void)argv;
    if (argc > 1) return cli_fail("release takes no arguments%s", NULL);
    if (remote_client(st) && fetch_caps(st)) return 1;
    if (need_cap(st, "gpu-release", "release")) return 1;
    begin(&r, "server.release");
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    nmzp_get_num(rp.v, "freed_mb", &freed);
    nmzp_get_num(rp.v, "held_mb", &held);
    nmzp_get_bool(rp.v, "context_released", &ctx);
    printf("Released the GPU of %s: %.1f MiB given back%s; %.1f MiB still held by models in use\n", cli_remote_where(st),
           freed, ctx ? ", and the CUDA context" : "", held);
    cli_json_num("freed_mb", freed);
    cli_json_num("held_mb", held);
    cli_json_bool("context_released", ctx);
    reply_free(&rp);
    return 0;
}

/* --------------------------------------------------------------- the dispatcher */

/* --detach and --queue-batch B: options of the program, not of the job */
static int job_options(cli_state *st, int *argc, char **argv) {
    int k = 1, j, is_job;
    const char *c = argv[0];
    st->remote.detach = 0;
    st->remote.queue_batch[0] = '\0';
    st->remote.tags[0] = '\0';
    if (!strcmp(c, "jobs") || !strcmp(c, "batch")) return 0; /* there --queue-batch B filters the list */
    while (k < *argc) {
        int take = 0;
        if (!strcmp(argv[k], "--detach")) {
            st->remote.detach = 1;
            take = 1;
        } else if (!strcmp(argv[k], "--queue-batch") || !strncmp(argv[k], "--queue-batch=", 14)) {
            const char *v = argv[k][13] == '=' ? argv[k] + 14 : k + 1 < *argc ? argv[k + 1] : NULL;
            if (!v || !*v) return cli_fail("--queue-batch needs a batch id (`batch create LABEL` makes one)%s", "");
            snprintf(st->remote.queue_batch, sizeof st->remote.queue_batch, "%s", v);
            take = argv[k][13] == '=' ? 1 : 2;
        } else if (!strcmp(argv[k], "--tag") && k + 1 < *argc) { /* repeatable */
            size_t len = strlen(st->remote.tags);
            snprintf(st->remote.tags + len, sizeof st->remote.tags - len, "%s%s", len ? "," : "", argv[k + 1]);
            take = 2;
        }
        if (!take) {
            k++;
            continue;
        }
        for (j = k; j + take < *argc; j++) argv[j] = argv[j + take];
        *argc -= take;
    }
    if (!st->remote.detach && !st->remote.queue_batch[0] && !st->remote.tags[0]) return 0;
    is_job = !strcmp(c, "train") || !strcmp(c, "test") || (!strcmp(c, "show") && *argc > 1 && !strcmp(argv[1], "importance"));
    if (!strcmp(c, "predict"))
        for (j = 1; j < *argc; j++) is_job |= !strcmp(argv[j], "--data");
    if (!is_job)
        return cli_fail("--detach, --queue-batch and --tag are for the commands that run as jobs on the server: train, test, "
                        "predict --data and show importance (not `%s`)", c);
    if (st->remote.queue_batch[0]) {
        if (remote_client(st) && fetch_caps(st)) return 1;
        if (need_cap(st, "batches", "--queue-batch")) return 1;
    }
    if (st->remote.tags[0] && ((remote_client(st) && fetch_caps(st)) || need_cap(st, "job-tags", "--tag"))) return 1;
    return 0;
}

/* commands that run here only: they follow every number of one pass, or change a model in ways a server's
 * jobs do not */
int cli_remote_run(cli_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = 1;
    if (job_options(st, &argc, argv)) return 1;
    if (!strcmp(c, "new")) { /* a preset is the program's: its arguments are sent */
        cli_args pa;
        int rc;
        if (cli_preset_args(argc, argv, &pa)) return 1;
        rc = r_new(st, pa.argc, pa.argv);
        cli_args_free(&pa);
        return rc;
    }
    if (!strcmp(c, "load")) return r_load(st, argc, argv);
    if (!strcmp(c, "save")) return r_save(st, argc, argv);
    if (!strcmp(c, "train")) return r_train(st, argc, argv);
    if (!strcmp(c, "test")) return r_test(st, argc, argv);
    if (!strcmp(c, "predict")) return r_predict(st, argc, argv);
    if (!strcmp(c, "generate")) return r_generate(st, argc, argv);
    if (!strcmp(c, "trace") || !strcmp(c, "step")) { /* the views are made there (trace, step --verbose); a file of
                                                        * every value (--out) and a step's two lines come back here */
        int i, out = 0, print = !strcmp(c, "trace") || cli_verbose() || cli_full();
        for (i = 1; i < argc; i++) out |= !strcmp(argv[i], "--out");
        if (out || !print) return c[0] == 't' ? r_trace(st, argc, argv) : r_step(st, argc, argv);
        if (!need_model(st) || need_cap(st, "trace-views", c) || fetch(st)) return 1; /* the structure: the sample */
        *handled = 0;
        return 0;
    }
    if (!strcmp(c, "gradcheck")) return r_gradcheck(st, argc, argv);
    if (!strcmp(c, "reinit")) return r_reinit(st, argc, argv);
    if (!strcmp(c, "release")) return r_release(st, argc, argv);
    if (!strcmp(c, "show") && argc > 1 && !strcmp(argv[1], "importance")) return r_importance(st, argc, argv);
    if (!strcmp(c, "clear")) {
        st->remote.model[0] = '\0';
        st->remote.fetched = 0;
        cli_replace_net(st, NULL, NULL);
        printf("No model selected on %s.\n", cli_remote_where(st));
        return 0;
    }
    {
        int rc = cmd_server_run(st, argc, argv, handled);
        if (*handled) return rc;
        *handled = 1;
    }
    if (!strcmp(c, "show")) {
        const char *view = argc > 1 ? argv[1] : "";
        int a;
        if (!strcmp(view, "device")) return show_device_remote(st);
        if (!strcmp(view, "storage")) return remote_show_storage(st, argc, argv);
        if (!need_model(st) || fetch(st)) return 1; /* the structure: names, shapes, vocabulary, classes */
        if (!strcmp(view, "weights") || !strcmp(view, "--weights")) { /* the values it prints, no more */
            int every = 0;
            every = cli_full();
            for (a = 2; a < argc; a++) every |= !strcmp(argv[a], "--out");
            if (fetch_values(st, NULL, 0, every ? 0 : 12)) return 1;
        } else if (!strcmp(view, "filters")) { /* the convolution layers' kernels */
            int n = nmz_net_layer_count(st->net), k = 0, *idx = malloc(sizeof(int) * (size_t)(n + 1)), rc;
            if (!idx) return cli_fail("out of memory%s", NULL);
            for (a = 0; a < n; a++)
                if (!strcmp(nmz_layer_type(nmz_net_layer(st->net, a)), "conv2d")) idx[k++] = a;
            rc = k ? fetch_values(st, idx, k, 0) : 0;
            free(idx);
            if (rc) return 1;
        }
        if (cli_verbose())
            printf("(model %s on %s, version %ld: its structure and the values shown; computed there)\n",
                   st->remote.model, cli_remote_where(st), st->remote.fetched);
        *handled = 0; /* the program's own views; what they compute, the server computes (show sample:
                       * remote_predict_one; gates, attention: remote_gate_stats, remote_attention_stats) */
        return 0;
    }
    if (!strcmp(c, "set")) { /* set device: the device asked of the server from now on; else the model's settings */
        int k, device = 0, other = 0;
        if (cli_set_pairs(argc, argv)) return 1;
        for (k = 1; k < argc; k += 2) {
            if (!strcmp(argv[k], "device")) device = 1;
            else other = 1;
        }
        if (device && other) return cli_fail("set device on its own, then the model's settings%s", NULL);
        if (device) {
            *handled = 0;
            return 0;
        }
        return r_set(st, argc, argv);
    }
    if (!strcmp(c, "import")) return r_import(st, argc, argv);
    if (!strcmp(c, "chat")) { /* the program's chat, its turns answered by a session on the server */
        if (!need_model(st) || need_cap(st, "chat", "chat") || fetch(st)) return 1;
        *handled = 0;
        return 0;
    }
    if (!strcmp(c, "compare")) {
        *handled = 0; /* the program's compare: each model's structure and its trace from the server */
        return 0;
    }
    *handled = 0; /* help, quit, exit */
    return 0;
}
