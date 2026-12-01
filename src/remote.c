/* remote.c — the program's remote mode (DESIGN decisions 161–165): the same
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
 * The password itself is never in client.conf (decision C9): it comes from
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
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------------------ commands */

static void gpu_driver_arg(cli_state *st, nmzp_mw *w) {
    static int noted;
    if (st->remote.gpu_driver[0]) { /* --gpu-driver / gpu_driver (C34): a server with gpu-driver takes it */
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

static int r_new(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    char name[80] = "", ds[96];
    int i, rc = 1, overwrite = 0;
    begin(&r, "models.create");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--name") && i + 1 < argc) {
            snprintf(name, sizeof name, "%s", argv[++i]);
        } else if (!strcmp(a, "--overwrite")) { /* the field report's: a rerun replaces the model of that name */
            overwrite = 1;
        } else if (!strcmp(a, "--data") && i + 1 < argc) { /* the text goes to the server */
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) goto out;
            nmzp_mw_str(&r.w, "--data");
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
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (remote_call(st, &r, &rp) == 0) {
        const nmzp_val *ex = nmzp_get(rp.v, "explanation"), *m = nmzp_get(rp.v, "model");
        size_t k;
        for (k = 0; ex && k < ex->n; k++) printf("%s\n", nmzp_str(ex->items[k]) ? nmzp_str(ex->items[k]) : "");
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.fetched = 0;
        printf("(built on %s as model %s, kept %s)\n", cli_remote_where(st), name,
               nmzp_get_str(m, "storage") && !strcmp(nmzp_get_str(m, "storage"), "client")
                   ? "for this client: `save FILE` keeps it"
                   : "in the server's model store");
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

static int r_load(cli_state *st, int argc, char **argv) {
    char name[80];
    req r;
    reply rp;
    if (argc != 2) return cli_fail("usage: load FILE (uploads it) | load NAME (a model on the server)%s", NULL);
    if (cli_file_exists(argv[1])) {
        size_t n;
        char *data = read_all(argv[1], &n);
        if (!data) return cli_fail("cannot read %s", argv[1]);
        name_from_file(argv[1], name, sizeof name);
        begin(&r, "models.upload");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kstr(&r.w, "save", st->remote.save[0] ? st->remote.save : "server");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        upload(st, &r, data, n, &rp);
        free(data);
        if (rp.status != 0) {
            int rc = server_error(st, &rp);
            reply_free(&rp);
            return rc;
        }
        reply_free(&rp);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.fetched = 0;
        printf("Uploaded %s to %s as model %s.\n", argv[1], cli_remote_where(st), name);
        return 0;
    }
    if (!nmzp_name_valid(argv[1])) return cli_fail("no file %s here, and it is not a model name on the server", argv[1]);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", argv[1]);
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    snprintf(st->remote.model, sizeof st->remote.model, "%s", argv[1]);
    st->remote.fetched = 0;
    {
        long long p = 0, v = 0;
        nmzp_get_int(rp.v, "params", &p);
        nmzp_get_int(rp.v, "version", &v);
        printf("Using model %s on %s (%lld parameters, version %lld).\n", argv[1], cli_remote_where(st), p, v);
    }
    nmzp_val_free((nmzp_val *)st->remote.info);
    st->remote.info = NULL;
    if (st->oneshot && !st->interactive) { /* `-m NAME CMD`: CMD's own describe would ask the same a moment later */
        st->remote.info = rp.v;
        snprintf(st->remote.info_model, sizeof st->remote.info_model, "%s", st->remote.model);
        rp.v = NULL;
    }
    reply_free(&rp);
    return 0;
}

static int r_save(cli_state *st, int argc, char **argv) {
    char file[1024];
    req r;
    reply rp;
    nmzp_buf data;
    FILE *f;
    int i, slim = 0, stripped_here = 0, got_slim = 0;
    const char *path = NULL;
    if (!need_model(st)) return 1;
    for (i = 1; i < argc; i++) { /* save [FILE] [--no-optimizer], in any order (the field report's refused form) */
        if (!strcmp(argv[i], "--no-optimizer")) slim = 1;
        else if (!path && !cli_is_option(argv[i])) path = argv[i];
        else return cli_fail("usage: save [FILE] [--no-optimizer] (downloads the model from the server)%s", NULL);
    }
    if (path) snprintf(file, sizeof file, "%s", path);
    else snprintf(file, sizeof file, "%s.nmz", st->remote.model);
    nmzp_buf_init(&data);
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (slim) nmzp_mw_kbool(&r.w, "optimizer", 0); /* the server leaves the optimizer state out: a smaller download */
    if (remote_download(st, &r, &data, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    { /* an older server ignores "optimizer": it says nothing, and the file has the state */
        int has = 1;
        got_slim = nmzp_get_bool(rp.v, "optimizer", &has) && !has;
    }
    reply_free(&rp);
    f = cli_fopen(file, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write %s", file);
    }
    fclose(f);
    if (slim && !got_slim) { /* leave it out here, then */
        nmz_net *net = NULL;
        if (nmz_net_load(&net, file) != NMZ_OK || nmz_net_save_ex(net, file, NMZ_SAVE_NO_OPTIMIZER) != NMZ_OK) {
            nmz_net_free(net);
            nmzp_buf_free(&data);
            return cli_fail("cannot write %s without the optimizer state", file);
        }
        nmz_net_free(net);
        stripped_here = 1;
    }
    {
        long long size = 0;
        FILE *g = cli_fopen(file, "rb");
        if (g) {
            fseek(g, 0, SEEK_END);
            size = ftell(g);
            fclose(g);
        }
        printf("Saved model %s from %s to %s (%lld bytes%s; the same file on every device).\n", st->remote.model,
               cli_remote_where(st), file, size,
               !slim ? "" : stripped_here ? ", without the optimizer state (left out here: the server sent it)"
                                          : ", without the optimizer state");
    }
    nmzp_buf_free(&data);
    return 0;
}

/* -------------------------------------------------------------- train */

static double num_or_nan(const nmzp_val *j, const char *k) {
    double d;
    return nmzp_get_num(j, k, &d) ? d : NAN;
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
        snprintf(s->err_msg, sizeof s->err_msg, "%s", nmzp_get_str(err, "message") ? nmzp_get_str(err, "message") : "?");
        snprintf(s->type, sizeof s->type, "%s", nmzp_get_str(j, "type") ? nmzp_get_str(j, "type") : "train");
        snprintf(s->model, sizeof s->model, "%s", nmzp_get_str(j, "model") ? nmzp_get_str(j, "model") : "?");
        snprintf(s->dataset, sizeof s->dataset, "%s", nmzp_get_str(j, "dataset") ? nmzp_get_str(j, "dataset") : "?");
        if (!s->max_epochs) {
            long long me = 0;
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &me)) s->max_epochs = (int)me;
        }
        nmzp_get_int(res, "epochs", &s->epochs);
        nmzp_get_int(res, "best_epoch", &s->best);
        s->loss = num_or_nan(res, "loss");
        s->acc = num_or_nan(res, "accuracy");
        s->vloss = num_or_nan(res, "val_loss");
        nmzp_get_bool(res, "converged", &s->converged);
        s->has_early = nmzp_get_bool(res, "early_stopped", &s->early); /* a server before S41 does not say */
        s->target = num_or_nan(res, "target_loss");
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
        if (state && !strcmp(state, "preparing") && !s->quiet) {
            printf("  preparing: reading the model and the data\n");
        } else if (state && !strcmp(state, "running") && !s->quiet) {
            long long e = 0;
            double su = 0;
            char setup[48] = "";
            if (nmzp_get_num(j, "setup_s", &su)) snprintf(setup, sizeof setup, " (after %.2fs of setup)", su);
            printf("  running on device %s%s%s%s\n", nmzp_get_str(j, "device") ? nmzp_get_str(j, "device") : "?", setup,
                   cfg ? ": " : "", cfg ? cfg : "");
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &e)) s->max_epochs = (int)e;
            s->ran = 1;
        } else if (state && !strcmp(state, "queued") && s->ran && !s->quiet) {
            printf("  waiting again: out of GPU memory beside other jobs; it runs again when the GPU is free\n");
        } else if (state && !strcmp(state, "held") && !s->held) { /* a batch's job past the queue's limits (S46) */
            s->held = 1;
            if (!s->quiet) printf("  held %s\n", nmzp_get_str(j, "waiting") ? nmzp_get_str(j, "waiting") : "for room in the queue");
        } else if (state && !strcmp(state, "queued") && s->held && !s->ran && !s->quiet) {
            printf("  queued: it has its place in the queue now\n");
            s->held = 0;
        }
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
        info.learning_rate = (float)num_or_nan(j, "learning_rate");
        info.clipped_batches = nmzp_get_int(j, "clipped_batches", &v) ? (int)v : 0;
        if (nmzp_get_bool(j, "improved", &b)) info.improved = b;
        s->has_val = !isnan(info.val_loss);
        cli_json_epoch(&info);
        if (info.epoch == 1 || info.epoch % s->every == 0 || info.epoch == s->max_epochs || s->has_val)
            cli_print_epoch(&info, s->ce, s->has_val, s->t0);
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
 * (trace, server-paths, the users mode's) left out: what an older server lacks (C32) */
static const char *const k_known_caps[] = {
    "events",         "generate",         "f32",          "paging",          "heartbeat",         "settings",
    "retention",      "persistent-jobs",  "batches",      "datasets-nmzd",   "data-columns",      "data-windows",
    "train-datasets", "predict-jobs",     "importance-jobs", "gpu-release",  "jobs-delete",       "job-preparing",
    "upload-resume",  "importance-outputs", "data-windows-2", "train-curriculum", "model-queue",   "build-id",
    "gpu-driver",     "nmzd-f64",       "upload-zstd",    "generate-2",      "generate-stream",   "model-cache",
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

/* the server's program and build, asked once (server.capabilities "build", P73); a server older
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
        fprintf(stderr, "error: %s cannot do %s: it has no capability %s. It runs %s, older than this program, and "
                        "lacks: %s (use --profile local, or update the server)\n",
                cli_remote_where(st), what, cap, cli_server_build(st), lacks);
        return 1;
    }
    return 0;
}

/* the columns and windows of a request (PROTOCOL §12.3) */
void put_selection(nmzp_mw *w, const cli_data_opts *d) {
    static const char *const st_names[] = {"none", "same", "diff"};
    if (d->inputs) nmzp_mw_kstr(w, "inputs", d->inputs);
    if (d->targets) nmzp_mw_kstr(w, "targets", d->targets);
    if (!d->windowed) return;
    nmzp_mw_key(w, "window");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "size", d->win.window);
    nmzp_mw_kint(w, "stride", d->win.stride);
    nmzp_mw_kint(w, "horizon", d->win.horizon);
    nmzp_mw_kstr(w, "scale", nmz_wscale_name(d->win.scale));
    if (d->win.scale_columns) nmzp_mw_kstr(w, "scale_columns", d->win.scale_columns);
    if (d->win.scale_ref) nmzp_mw_kstr(w, "scale_ref", d->win.scale_ref);
    if (d->win.target_modes) nmzp_mw_kstr(w, "scale_targets", d->win.target_modes); /* M,M,... (P69) */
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
    if (d->val_rows) nmzp_mw_kstr(w, "val_rows", d->val_rows); /* the validation dataset's (P82, C43) */
    nmzp_mw_end_map(w);
}

int selection_caps(cli_state *st, const cli_data_opts *d) {
    if ((d->inputs || d->targets) && need_cap(st, "data-columns", "--inputs/--targets")) return 1;
    if (d->windowed && need_cap(st, "data-windows", "--window")) return 1;
    if (d->windowed && (d->win.has_range || d->win.scale_only || d->win.target_modes || d->win.rows) &&
        need_cap(st, "data-windows-2", "--window-scale minmax:LO,HI, --scale-only, a --scale-targets mode per target or --window-rows"))
        return 1;
    if (d->val_rows && need_cap(st, "val-window-rows", "--val-window-rows"))
        return 1;
    return 0;
}

void keep_alive_arg(cli_state *st, nmzp_mw *w) {
    if (st->remote.keep_alive[0]) nmzp_mw_kstr(w, "keep_alive", st->remote.keep_alive);
}

/* --queue-batch B: the job joins batch B (C20) */
static void job_extras(cli_state *st, nmzp_mw *w) {
    if (st->remote.queue_batch[0]) nmzp_mw_kstr(w, "batch", st->remote.queue_batch);
}

/* --detach: the job is the server's from here; say how to find it (C20) */
static int print_detached(cli_state *st, const char *jid, const char *what, int has_output) {
    req r;
    reply rp;
    char state[24] = "queued", why[240] = "";
    begin(&r, "jobs.status"); /* queued, or held for room in the queue (S46) */
    nmzp_mw_kstr(&r.w, "id", jid);
    if (remote_call(st, &r, &rp) == 0) {
        snprintf(state, sizeof state, "%s", nmzp_get_str(rp.v, "state") ? nmzp_get_str(rp.v, "state") : "queued");
        if (!strcmp(state, "held") && nmzp_get_str(rp.v, "waiting"))
            snprintf(why, sizeof why, " (%s)", nmzp_get_str(rp.v, "waiting"));
    }
    reply_free(&rp);
    printf("Job %s (%s) %s on %s%s%s%s; detached: `jobs wait %s` follows it to the end%s\n", jid, what, cli_job_state_phrase(state),
           cli_remote_where(st), st->remote.queue_batch[0] ? ", in batch " : "", st->remote.queue_batch, why, jid,
           has_output ? ", `jobs output ID --out FILE` then fetches its rows" : "");
    cli_json_str("job", jid);
    cli_json_str("state", state);
    cli_json_bool("detached", 1);
    if (st->remote.queue_batch[0]) cli_json_str("batch", st->remote.queue_batch);
    return 0;
}

/* follow a job to its end on this connection (its progress lines unless quiet) */
static int follow_job(cli_state *st, const char *jid, follow *s) {
    req r;
    nmzp_error e;
    int st2;
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    cli_timing("%s: subscribed", r.op);
    st2 = nmzp_call_events(remote_client(st), &r.b, NULL, on_event, s, &e);
    nmzp_buf_free(&r.b);
    if (st2 != 0) {
        fprintf(stderr,
                "error: %s: the progress of job %s broke off: %s\n  (the job is the server's and goes on, or waits "
                "for a restart: `jobs show %s` tells what became of it)\n",
                cli_remote_where(st), jid, e.message, jid);
        return 1;
    }
    if (!s->ended) return cli_fail("the server ended the progress before the job finished%s", NULL);
    if (strcmp(s->state, "succeeded")) {
        char named[1600];
        fprintf(stderr, "error: job %s %s on %s: %s\n", jid, s->state, cli_remote_where(st),
                with_files(s->err_msg, named, sizeof named));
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

static int r_train(cli_state *st, int argc, char **argv) {
    const char *val = NULL, *device = st->device_set ? st->device : NULL, *norm_from = NULL, *groups = NULL;
    char ds[96], vds[96], nfds[96], jid[32] = "", **specs = NULL, **files = NULL, (*names)[96] = NULL;
    long limit = 0, every = 0;
    long long seed = -1;
    int i, k, header = -1, quiet = 0, rc = 1, seq, ce, n_specs = 0, n_files = 0, shuffle_files = 0;
    long shuffle_from = 0;
    req r;
    reply info, rp;
    follow s;
    cli_data_opts d;
    memset(&s, 0, sizeof s);
    cli_data_defaults(&d);
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    ce = cross_entropy(&info);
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
        else if (!strcmp(a, "--shuffle-files-from") && i + 1 < argc) shuffle_from = atol(argv[++i]);
        else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if (!strcmp(a, "--normalize-from") && i + 1 < argc) norm_from = argv[++i];
        else if (!strcmp(a, "--normalize-groups") && i + 1 < argc) groups = argv[++i];
        else if (!strcmp(a, "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(a, "--val-file") && i + 1 < argc) val = argv[++i];
        else if (!strcmp(a, "--header") || !strcmp(a, "--no-header")) header = !strcmp(a, "--header");
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--every") && i + 1 < argc) every = atol(argv[++i]);
        else if ((!strcmp(a, "--device") && i + 1 < argc) || !strncmp(a, "--device=", 9)) device = a[8] == '=' ? a + 9 : argv[++i];
        else if (cli_is_option(a)) {
            nmzp_mw_str(&r.w, a);
            if (takes_value(a) && i + 1 < argc) nmzp_mw_str(&r.w, argv[++i]); /* its value */
        } else {
            specs[n_specs++] = (char *)a;
        }
    }
    nmzp_mw_end_arr(&r.w);
    d.header = header;
    if (d.val_rows && (!val || !d.windowed)) { /* as locally (C43) */
        nmzp_buf_free(&r.b);
        free(specs);
        return cli_fail(!val ? "--val-window-rows is for the validation file: give it with --val-file FILE (it may be the "
                               "same file)%s"
                             : "--val-window-rows is for windows: give --window N too%s",
                        NULL);
    }
    if (!n_specs) {
        nmzp_buf_free(&r.b);
        free(specs);
        return cli_fail("usage: train DATA... [options]   DATA = FILE.csv, FILE.nmzd, a glob, @LIST, a text file, mnist, or "
                        "an IDX images file%s", NULL);
    }
    if (cli_expand_files(n_specs, specs, &files, &n_files) || selection_caps(st, &d) ||
        ((n_files > 1 || shuffle_files || norm_from || groups) && need_cap(st, "train-datasets", "several files, "
                                                                           "--shuffle-files, --normalize-from")) ||
        (shuffle_from > 0 && need_cap(st, "train-curriculum", "--shuffle-files-from")) ||
        !(names = calloc((size_t)n_files, sizeof *names)))
        goto fail;
    for (k = 0; k < n_files; k++)
        if (remote_data(st, files[k], 0, seq, names[k], sizeof names[k])) goto fail;
    snprintf(ds, sizeof ds, "%s", names[0]);
    if ((val && remote_data(st, val, 0, seq, vds, sizeof vds)) || (norm_from && remote_data(st, norm_from, 0, seq, nfds, sizeof nfds)))
        goto fail;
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
    if (shuffle_from > 0) nmzp_mw_kint(&r.w, "shuffle_files_from", shuffle_from); /* P70 */
    if (seed >= 0) nmzp_mw_kint(&r.w, "seed", seed);
    if (norm_from) nmzp_mw_kstr(&r.w, "normalize_from", nfds);
    if (groups) nmzp_mw_kstr(&r.w, "normalize_groups", groups);
    put_selection(&r.w, &d);
    keep_alive_arg(st, &r.w);
    if (val) nmzp_mw_kstr(&r.w, "validation", vds);
    if (device) nmzp_mw_kstr(&r.w, "device", device);
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    gpu_driver_arg(st, &r.w); /* C34 */
    job_extras(st, &r.w);
    if (remote_call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        goto out;
    }
    snprintf(jid, sizeof jid, "%s", nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    reply_free(&rp);
    if (n_files == 1)
        printf("Training model %s on %s: job %s, dataset %s%s%s\n", st->remote.model, cli_remote_where(st), jid, ds,
               device ? ", device " : "", device ? device : "");
    else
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
    s.t0 = cli_now();
    s.loss = s.acc = s.vloss = NAN;
    /* the progress is pushed by the server on this connection (PROTOCOL §9) */
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    cli_json_begin_arr("history");
    cli_timing("%s: subscribed", r.op);
    {
        nmzp_error e;
        int st2 = nmzp_call_events(remote_client(st), &r.b, NULL, on_event, &s, &e);
        nmzp_buf_free(&r.b);
        cli_json_end_arr();
        if (st2 != 0) {
            fprintf(stderr,
                    "error: %s: the progress of job %s broke off: %s\n  (the job is the server's and goes on, or waits "
                    "for a restart: `jobs show %s` tells what became of it)\n",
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
    cli_print_train_head(!strcmp(s.state, "cancelled"), s.converged, s.early, (long)s.epochs, (long)s.best, s.loss, s.target);
    cli_print_acc(s.acc);
    printf(" on the training set%s, %.1fs (on %s)\n", /* the same words as locally (C24) */
           s.best > 0 && s.best < s.epochs ? " (re-evaluated with the kept weights)" : "", cli_now() - s.t0,
           cli_remote_where(st));
    if (!isnan(s.vloss)) printf("  validation: loss %.6g\n", s.vloss);
    if (s.peak > 0) printf("  GPU memory: %.*f MiB at most for this job's tensors (on the server)\n", s.peak < 10 ? 1 : 0, s.peak);
    if (s.out[0] && strcmp(s.out, st->remote.model)) {
        printf("  (save=client: the trained model is %s; the stored %s is unchanged. `save FILE` keeps it)\n", s.out,
               st->remote.model);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", s.out);
    }
    st->remote.fetched = 0;
    {
        nmz_train_result tr;
        memset(&tr, 0, sizeof tr);
        tr.epochs = (int)s.epochs;
        tr.loss = s.loss;
        tr.accuracy = s.acc;
        tr.val_loss = s.vloss;
        tr.val_accuracy = NAN;
        tr.best_epoch = (int)s.best;
        tr.converged = s.converged;
        cli_json_train(&tr, n_files, 0);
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

static int r_trace(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    nmzp_buf lines;
    const char *text = NULL, *data = NULL, *json = NULL;
    long sample = 0;
    int i, rc = 1, full = 0, targets = 0, seq;
    nmz_trace_recorder *rec = NULL;
    print_opts po;
    if (!need_model(st) || fetch(st)) return 1; /* the model is needed here to print (vocabulary, layers) */
    seq = nmz_net_is_sequence(st->net);
    begin(&r, "models.trace");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--text") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(a, "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(a, "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(a, "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(a, "--full")) full = 1;
        else if (!strcmp(a, "--target") || !strcmp(a, "-t")) targets = i;
        else if (cli_is_option(a) && i + 1 < argc && !cli_is_option(argv[i + 1])) i++; /* a view option: printed here */
    }
    if (seq) {
        if (!text) {
            nmzp_buf_free(&r.b);
            return cli_fail("a text model: trace --text \"some text\" (in remote mode)%s", NULL);
        }
        nmzp_mw_kstr(&r.w, "text", text);
    } else if (sample > 0) {
        char ds[96];
        if (remote_data(st, data ? data : "mnist:test", 1, 0, ds, sizeof ds)) {
            nmzp_buf_free(&r.b);
            return 1;
        }
        nmzp_mw_kstr(&r.w, "dataset", ds);
        nmzp_mw_kint(&r.w, "sample", sample - 1);
    } else {
        int stop = targets ? targets : argc;
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        for (i = 1; i < stop; i++) {
            double d;
            if (cli_is_option(argv[i])) break;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                return cli_fail("trace X1 ... Xn --target T ...: '%s' is not a number", argv[i]);
            }
            nmzp_mw_float(&r.w, d);
        }
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_key(&r.w, "target");
        nmzp_mw_arr(&r.w);
        for (i = targets + 1; targets && i < argc && !cli_is_option(argv[i]); i++) {
            double d;
            if (cli_parse_double(argv[i], &d)) nmzp_mw_float(&r.w, d);
            else if (nmz_net_class_count(st->net) > 0) { /* a class name: one-hot */
                int c, n = nmz_net_output_size(st->net);
                for (c = 0; c < n; c++)
                    nmzp_mw_float(&r.w, nmz_net_class_name(st->net, c) && !strcmp(nmz_net_class_name(st->net, c), argv[i]));
            }
        }
        nmzp_mw_end_arr(&r.w);
    }
    device_arg(st, &r.w);
    nmzp_buf_init(&lines);
    if (remote_download(st, &r, &lines, &rp) != 0) { /* the library's JSON lines, carried as bytes */
        rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&lines);
        return rc;
    }
    if (json) {
        FILE *f = cli_fopen(json, "wb");
        if (!f || fwrite(lines.data ? lines.data : "", 1, lines.len, f) != lines.len) {
            if (f) fclose(f);
            reply_free(&rp);
            nmzp_buf_free(&lines);
            return cli_fail("cannot write %s", json);
        }
        fclose(f);
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) {
        reply_free(&rp);
        nmzp_buf_free(&lines);
        return cli_lib_fail("trace");
    }
    {
        const char *p = lines.data;
        while (p && *p) {
            const char *nl = strchr(p, '\n');
            size_t len = nl ? (size_t)(nl - p) : strlen(p);
            if (len && record_line(rec, p, len)) {
                cli_fail("the server's trace has a line this program cannot read%s", NULL);
                goto out;
            }
            p = nl ? nl + 1 : NULL;
        }
    }
    memset(&po, 0, sizeof po);
    po.full = full;
    po.max_rows = full ? 0 : 12;
    po.max_terms = full ? 0 : 6;
    {
        const char *dev = nmzp_get_str(rp.v, "device");
        int trunc = 0;
        nmzp_get_bool(rp.v, "truncated", &trunc);
        printf("TRACE computed on %s (device %s), printed here: every value of the forward and backward pass\n",
               cli_remote_where(st), dev ? dev : "?");
        if (trunc) printf("(the server cut the trace at its [trace] max_events)\n");
    }
    if (seq && net_has_attention(st->net)) print_attn_trace(rec, nmz_net_vocab(st->net), &po, -1, 1, -1, NULL, st->net);
    else if (seq) print_seq_trace(rec, nmz_net_vocab(st->net), &po, 0, -1, -1, NULL);
    else print_trace_all(rec, &po, 0);
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    reply_free(&rp);
    nmzp_buf_free(&lines);
    return rc;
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
    printf("Device on %s: %s (the server's default; --device or `set --device` asks for another)\n",
           cli_remote_where(st), nmzp_get_str(rp.v, "default_device"));
    b = nmzp_get(rp.v, "backends");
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
            else snprintf(free_s, sizeof free_s, "free not asked: released"); /* nil: asking would start it again (S38) */
            printf("  %-6s ready: %s, compute capability %s, %.0f MiB (%s; jobs hold %.1f MiB, may hold %.0f)\n",
                   nmzp_get_str(x, "name"), nmzp_get_str(x, "device"),
                   nmzp_get_str(x, "compute_capability") ? nmzp_get_str(x, "compute_capability") : "?", tot, free_s,
                   used, lim);
            { /* the server's per-thread GPU states (S39): as many as compute at once, never one per request */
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
            if (nmzp_get_str(x, "gpu_driver")) { /* the server's GPU driver and cuDNN (its S48; C34) */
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
            if (ck) { /* the server's CPU kernels (its S45; the library's decision 208) */
                printf(", CPU kernels %s (%s)", ck, nmzp_get_str(x, "cpu_isa") ? nmzp_get_str(x, "cpu_isa") : "?");
                cli_json_str("server_cpu_kernels", ck);
            }
            printf("\n");
        }
        { /* what the server holds on the GPU (S38) */
            const nmzp_val *h = nmzp_get(x, "holding");
            int rel = 0;
            double idle = 0, left = 0, keep = 0, total = 0;
            long long inuse = 0, mins = 0;
            const char *why = h ? nmzp_get_str(h, "release_reason") : NULL;
            double ago = -1;
            if (h && h->type == NMZP_MAP) {
                nmzp_get_bool(h, "released", &rel);
                nmzp_get_int(h, "in_use", &inuse);
                nmzp_get_int(h, "idle_release_minutes", &mins);
                nmzp_get_num(h, "released_mb_total", &total);
                char when[48] = "";
                if (nmzp_get_num(h, "released_s", &ago) && ago >= 0) snprintf(when, sizeof when, ", %.0f s ago", ago);
                if (rel && why && !strcmp(why, "request")) /* the reason the server gives (S64) */
                    printf("         holding: nothing (released by `release`%s; the next GPU job starts it again)\n", when);
                else if (rel && why)
                    printf("         holding: nothing (released after %lld idle minutes%s; the next GPU job starts it again)\n",
                           mins, when);
                else if (rel) /* an older server does not say why */
                    printf("         holding: nothing (released; the next GPU job starts it again)\n");
                else if (inuse)
                    printf("         holding: in use by %lld job(s) or request(s)\n", inuse);
                else if (nmzp_get_num(h, "idle_s", &idle)) {
                    printf("         holding: idle %.0f s", idle);
                    if (nmzp_get_num(h, "release_in_s", &left)) printf(", released in %.0f s", left);
                    else printf(" (never released: gpu_idle_release_minutes = 0)");
                    if (nmzp_get_num(h, "keep_alive_s", &keep)) printf(" (kept alive %.0f s more)", keep);
                    printf("\n");
                } else
                    printf("         holding: nothing yet (no GPU job since the start)\n");
                cli_json_bool("gpu_released", rel);
            }
        }
    }
    reply_free(&rp);
    begin(&r, "server.info");
    if (remote_call(st, &r, &rp) == 0)
        printf("Server: %s %s, protocol %s, library %s; you are %s (session %s)\n", nmzp_get_str(rp.v, "name"),
               nmzp_get_str(rp.v, "version"), nmzp_get_str(rp.v, "protocol"), nmzp_get_str(rp.v, "library"),
               nmzp_get_str(nmzp_get(rp.v, "user"), "name"), nmzp_get_str(rp.v, "session"));
    reply_free(&rp);
    return 0;
}

/* show importance: a job on the server, ranked and printed here (DESIGN C16) */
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
    imp->base_loss = num_or_nan(res, "base_loss");
    imp->scale_ratio = num_or_nan(res, "scale_ratio");
    imp->names = calloc(n, sizeof *imp->names);
    imp->size = calloc(n, sizeof *imp->size);
    imp->delta = calloc(n, sizeof *imp->delta);
    imp->ci = calloc(n, sizeof *imp->ci);
    imp->weight = calloc(n, sizeof *imp->weight);
    if (!imp->names || !imp->size || !imp->delta || !imp->ci || !imp->weight) return cli_fail("out of memory%s", NULL);
    /* a server with importance-outputs (P68): the seeds, each repeat, each target's term */
    if (seeds && seeds->type == NMZP_ARRAY && (int)seeds->n == imp->repeats && imp->repeats > 0 &&
        (imp->seeds = calloc(seeds->n, sizeof *imp->seeds)) != NULL &&
        (imp->repeat_delta = calloc(n * seeds->n, sizeof *imp->repeat_delta)) != NULL)
        for (k = 0; k < seeds->n; k++) imp->seeds[k] = nmzp_int(seeds->items[k], &v) ? (uint64_t)v : 0;
    if (tb && tb->type == NMZP_ARRAY && tb->n > 0 && (imp->target_base = calloc(tb->n, sizeof *imp->target_base)) != NULL &&
        (imp->target_delta = calloc(n * tb->n, sizeof *imp->target_delta)) != NULL) {
        imp->n_targets = (int)tb->n;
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
    }
    return 0;
}

static int r_importance(cli_state *st, int argc, char **argv) {
    const char *data = NULL, *groups = NULL;
    long repeats = 0, seed = -1, limit = 0;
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
        else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) d.header = !strcmp(argv[i], "--header");
        else return cli_fail("unknown argument '%s' for show importance", argv[i]);
    }
    if (!data)
        return cli_fail("usage: show importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N] [--limit N]%s",
                        NULL);
    if (groups && cli_groups_arg(groups, &gbuf)) return 1;
    if (remote_client(st) && fetch_caps(st)) goto out;
    if (need_cap(st, "importance-jobs", "show importance") || selection_caps(st, &d) ||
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
    if (!st->remote.quiet) printf("(computed on %s, job %s)\n", cli_remote_where(st), jid);
    rc = 0;
out:
    importance_clear(&imp);
    nmzp_val_free(res);
    nmzp_buf_free(&s.result);
    free(gbuf);
    return rc;
}

/* jobs wait ID...: each job followed to its end, its outcome printed as
 * the command that made it would (C20); 0 when every one succeeded */
int remote_jobs_wait(cli_state *st, int n, char **ids) {
    int k, ok = 0;
    for (k = 0; k < n; k++) {
        follow s;
        nmzp_val *res;
        memset(&s, 0, sizeof s);
        s.quiet = 1;
        s.loss = s.acc = s.vloss = s.target = NAN;
        s.t0 = cli_now();
        if (follow_job(st, ids[k], &s)) {
            nmzp_buf_free(&s.result);
            continue;
        }
        res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
        printf("Job %s (%s of %s on %s) succeeded on %s:\n  ", ids[k], s.type, s.model, s.dataset, cli_remote_where(st));
        if (!strcmp(s.type, "train")) {
            if (!s.has_early) s.early = s.best > 0 && s.best < s.epochs && s.max_epochs > 0 && s.epochs < s.max_epochs;
            cli_print_train_head(0, s.converged, s.early, (long)s.epochs, (long)s.best, s.loss, s.target);
            cli_print_acc(s.acc);
            printf(" on the training set\n");
            if (!isnan(s.vloss)) printf("  validation: loss %.6g\n", s.vloss);
            if (s.out[0]) printf("  trained model: %s\n", s.out);
            ok++;
        } else if (!strcmp(s.type, "predict")) {
            long long rows = 0;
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
            if (!importance_decode(res, &imp)) {
                cli_print_importance(&imp, s.dataset);
                ok++;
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

/* jobs output ID [--out FILE]: a predict job's rows (C20) */
int remote_jobs_output(cli_state *st, const char *id, const char *path) {
    req r;
    reply rp;
    nmzp_buf data;
    FILE *f;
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
    if (f != stdout) printf("Wrote the rows of job %s to %s (%.1f KiB)\n", id, path, data.len / 1024.0);
    cli_json_str("out", path ? path : "-");
    nmzp_buf_free(&data);
    return 0;
}

/* release (admin): the server gives the GPU's memory back now (S38) */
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

/* --detach and --queue-batch B: options of the program, not of the job (C20) */
static int job_options(cli_state *st, int *argc, char **argv) {
    int k = 1, j, is_job;
    const char *c = argv[0];
    st->remote.detach = 0;
    st->remote.queue_batch[0] = '\0';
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
        }
        if (!take) {
            k++;
            continue;
        }
        for (j = k; j + take < *argc; j++) argv[j] = argv[j + take];
        *argc -= take;
    }
    if (!st->remote.detach && !st->remote.queue_batch[0]) return 0;
    is_job = !strcmp(c, "train") || !strcmp(c, "test") || (!strcmp(c, "show") && *argc > 1 && !strcmp(argv[1], "importance"));
    if (!strcmp(c, "predict"))
        for (j = 1; j < *argc; j++) is_job |= !strcmp(argv[j], "--data");
    if (!is_job)
        return cli_fail("--detach and --queue-batch are for the commands that run as jobs on the server: train, test, "
                        "predict --data and show importance (not `%s`)", c);
    if (st->remote.queue_batch[0]) {
        if (remote_client(st) && fetch_caps(st)) return 1;
        if (need_cap(st, "batches", "--queue-batch")) return 1;
    }
    return 0;
}

int cli_remote_run(cli_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = 1;
    if (job_options(st, &argc, argv)) return 1;
    if (!strcmp(c, "new")) return r_new(st, argc, argv);
    if (!strcmp(c, "load")) return r_load(st, argc, argv);
    if (!strcmp(c, "save")) return r_save(st, argc, argv);
    if (!strcmp(c, "train")) return r_train(st, argc, argv);
    if (!strcmp(c, "test")) return r_test(st, argc, argv);
    if (!strcmp(c, "predict")) return r_predict(st, argc, argv);
    if (!strcmp(c, "generate")) return r_generate(st, argc, argv);
    if (!strcmp(c, "trace")) return r_trace(st, argc, argv);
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
        if (!strcmp(view, "gates") || !strcmp(view, "attention")) /* they run every weight over a text (C42) */
            return cli_fail("`show %s` runs the whole model over a text, here: a server's model is not downloaded "
                            "for it. Save it (`save FILE` downloads it), then show it with --profile local -m FILE",
                            view);
        if (!need_model(st) || fetch(st)) return 1; /* the structure (C42): names, shapes, vocabulary, classes */
        if (!strcmp(view, "weights") || !strcmp(view, "--weights")) { /* the values it prints, no more */
            int every = 0;
            for (a = 2; a < argc; a++) every |= !strcmp(argv[a], "--full") || !strcmp(argv[a], "--csv");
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
        printf("(model %s from %s, version %ld; %s, shown here)\n", st->remote.model, cli_remote_where(st),
               st->remote.fetched, nmz_net_is_structure_only(st->net) ? "its structure and the values shown" : "downloaded");
        *handled = 0; /* the program's own views (show sample predicts on the server: remote_predict_one) */
        return 0;
    }
    if (!strcmp(c, "set") && argc >= 2 && !strncmp(argv[1], "--device", 8)) {
        *handled = 0; /* the device asked of the server from now on */
        return 0;
    }
    if (!strcmp(c, "step") || !strcmp(c, "gradcheck") || !strcmp(c, "compare") || !strcmp(c, "reinit") ||
        !strcmp(c, "set") || !strcmp(c, "chat") || !strcmp(c, "import-gpt2")) {
        fprintf(stderr, "error: `%s` runs locally only (this is %s): `save FILE`, then use it with --profile local "
                        "(or a profile with mode = local)\n",
                c, cli_remote_where(st));
        return 1;
    }
    *handled = 0; /* help, quit, exit */
    return 0;
}
