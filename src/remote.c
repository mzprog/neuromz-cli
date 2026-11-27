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
 *     port = 8470
 *     token = nmz_...
 *     save = server            # or client
 *
 * The current model is a model on the server: `new` creates it there (the
 * server explains it, with the library's words), `load FILE` uploads a
 * file, `save FILE` downloads it. `train`, `test`, `predict`, `generate` and
 * `trace` compute on the server; a local data file is uploaded once (named
 * by its SHA-256, so the same file is never sent twice). `show` downloads
 * the model and shows it with the program's own views. Every command says
 * which server it used. Protocol 2 (PROTOCOL.md): one connection, the token
 * proved in the handshake and never sent, files in chunks with their
 * SHA-256, the training progress pushed by the server; no TLS yet (an SSH
 * tunnel or a VPN beyond a trusted network). */
#include "cli.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"

/* ------------------------------------------------------------ config */

static void config_path(char *out, size_t n) {
    const char *env = getenv("NEUROMZ_CLIENT_CONFIG");
#if defined(_WIN32)
    const char *appdata = getenv("APPDATA");
#endif
    if (env && *env) {
        snprintf(out, n, "%s", env);
        return;
    }
#if defined(_WIN32)
    snprintf(out, n, "%s\\NeuroMZ\\client.conf", appdata ? appdata : ".");
#else
    {
        const char *xdg = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
        if (xdg && *xdg) snprintf(out, n, "%s/neuromz/client.conf", xdg);
        else snprintf(out, n, "%s/.config/neuromz/client.conf", home ? home : ".");
    }
#endif
}

static char *trim(char *s) {
    char *e;
    while (*s == ' ' || *s == '\t') s++;
    e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = '\0';
    return s;
}

/* read the profile `want` ("" = the default one) into r; 0 = ok, 1 = no
 * such profile / no file (local), -1 = an error (printed) */
static int read_profile(const char *want, cli_remote *r, int *is_local) {
    char path[1024], line[1024], section[64] = "", def[64] = "", chosen[64];
    FILE *f;
    int line_no = 0, found = 0, pass;
    config_path(path, sizeof path);
    *is_local = 1;
    if (!(f = cli_fopen(path, "rb"))) {
        if (want && *want) {
            fprintf(stderr, "error: --profile %s: no client configuration at %s\n", want, path);
            return -1;
        }
        return 1;
    }
    /* first the default profile's name, then the profile */
    for (pass = 0; pass < 2; pass++) {
        rewind(f);
        line_no = 0;
        section[0] = '\0';
        if (pass == 1) {
            snprintf(chosen, sizeof chosen, "%s", want && *want ? want : def);
            if (!chosen[0]) break;
        }
        while (fgets(line, sizeof line, f)) {
            char *s = trim(line), *eq, *k, *v, *hash;
            line_no++;
            if (line_no == 1 && !strncmp(s, "\xEF\xBB\xBF", 3)) s += 3;
            if (!*s || *s == '#' || *s == ';') continue;
            if (*s == '[') {
                char *close = strchr(s, ']');
                if (!close || (size_t)(close - s - 1) >= sizeof section) {
                    fprintf(stderr, "error: %s:%d: a bad [profile] line\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                *close = '\0';
                snprintf(section, sizeof section, "%s", s + 1);
                continue;
            }
            if (!(eq = strchr(s, '='))) {
                fprintf(stderr, "error: %s:%d: expected KEY = VALUE\n", path, line_no);
                fclose(f);
                return -1;
            }
            *eq = '\0';
            k = trim(s);
            v = trim(eq + 1);
            if ((hash = strstr(v, " #")) != NULL) *hash = '\0', v = trim(v);
            if (pass == 0) {
                if (!section[0] && !strcmp(k, "default")) snprintf(def, sizeof def, "%s", v);
                continue;
            }
            if (strcmp(section, chosen)) continue;
            found = 1;
            if (!strcmp(k, "mode")) {
                if (strcmp(v, "local") && strcmp(v, "remote")) {
                    fprintf(stderr, "error: %s:%d: mode is local or remote\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                *is_local = !strcmp(v, "local");
            } else if (!strcmp(k, "host")) {
                if (nmzp_parse_hostport(v, r->host, sizeof r->host, &r->port)) {
                    fprintf(stderr, "error: %s:%d: host is HOST or HOST:PORT, not a URL (http:// was protocol 1)\n",
                            path, line_no);
                    fclose(f);
                    return -1;
                }
                *is_local = 0;
            } else if (!strcmp(k, "port")) {
                long p = atol(v);
                if (p < 1 || p > 65535) {
                    fprintf(stderr, "error: %s:%d: port is 1..65535\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                r->port = (int)p;
            } else if (!strcmp(k, "token")) {
                snprintf(r->token, sizeof r->token, "%s", v);
            } else if (!strcmp(k, "save")) {
                if (strcmp(v, "server") && strcmp(v, "client")) {
                    fprintf(stderr, "error: %s:%d: save is server or client\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                snprintf(r->save, sizeof r->save, "%s", v);
            } else {
                fprintf(stderr, "error: %s:%d: unknown key '%s' (mode, host, port, token, save)\n", path, line_no, k);
                fclose(f);
                return -1;
            }
        }
    }
    fclose(f);
    if (want && *want && !found) {
        fprintf(stderr, "error: --profile %s: no [%s] in %s\n", want, want, path);
        return -1;
    }
    if (found) snprintf(r->profile, sizeof r->profile, "%s", chosen);
    return found ? 0 : 1;
}

int cli_remote_setup(cli_state *st, const char *profile, const char *host, const char *token) {
    cli_remote *r = &st->remote;
    int local = 1, rc;
    memset(r, 0, sizeof *r);
    r->port = NMZP_DEFAULT_PORT;
    if ((rc = read_profile(profile, r, &local)) < 0) return 1;
    if (host) {
        if (nmzp_parse_hostport(host, r->host, sizeof r->host, &r->port)) {
            fprintf(stderr, "error: --host takes HOST or HOST:PORT (not a URL), got '%s'\n", host);
            return 1;
        }
        local = 0;
    }
    if (token) snprintf(r->token, sizeof r->token, "%s", token);
    if (local) {
        memset(r, 0, sizeof *r);
        return 0;
    }
    if (!r->host[0]) {
        fprintf(stderr, "error: the profile %s has no host\n", r->profile);
        return 1;
    }
    r->active = 1;
    if (nmzp_net_init()) {
        fprintf(stderr, "error: the socket library did not start\n");
        return 1;
    }
    return 0;
}

void cli_remote_free(cli_state *st) {
    if (st->remote.client) {
        nmzp_client_close((nmzp_client *)st->remote.client);
        free(st->remote.client);
    }
    st->remote.client = NULL;
}

const char *cli_remote_where(const cli_state *st) {
    static char b[400];
    if (st->remote.profile[0])
        snprintf(b, sizeof b, "server %s:%d (profile %s)", st->remote.host, st->remote.port, st->remote.profile);
    else
        snprintf(b, sizeof b, "server %s:%d", st->remote.host, st->remote.port);
    return b;
}

/* ---------------------------------------------------------- requests */

static nmzp_client *client(cli_state *st) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (!c) {
        c = calloc(1, sizeof *c);
        if (!c) return NULL;
        nmzp_client_init(c, st->remote.host, st->remote.port, st->remote.token);
        snprintf(c->name, sizeof c->name, "neuromz-cli");
        snprintf(c->version, sizeof c->version, "%s", NMZ_CLI_VERSION);
        c->timeout_ms = 600000; /* inference on a big model may take a while */
        st->remote.client = c;
    }
    return c;
}

/* a request map being written: "op" first */
typedef struct req {
    nmzp_buf b;
    nmzp_mw w;
} req;

static nmzp_mw *begin(req *r, const char *op) {
    nmzp_buf_init(&r->b);
    nmzp_mw_init(&r->w, &r->b);
    nmzp_mw_map(&r->w);
    nmzp_mw_kstr(&r->w, "op", op);
    return &r->w;
}

typedef struct reply {
    int status; /* 0 = the answer (v), 1 = the server's ERROR (e), -1 = no connection (e.message) */
    nmzp_val *v;
    nmzp_error e;
} reply;

static void reply_free(reply *rp) {
    nmzp_val_free(rp->v);
    memset(rp, 0, sizeof *rp);
}

/* an error answer, printed with where it came from; returns 1 */
static int server_error(cli_state *st, const reply *rp) {
    if (rp->status < 0 && rp->e.code <= 0) { /* no connection: the reason is in the message */
        fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), rp->e.message);
        return 1;
    }
    fprintf(stderr, "error: %s: %s: %s\n", cli_remote_where(st), rp->e.name, rp->e.message);
    if (rp->e.code == NMZP_E_UNAUTHORIZED)
        fprintf(stderr, "  (the token is missing or wrong: `token =` in the profile, or --token)\n");
    return 1;
}

/* send r (consumed) and wait for its answer */
static int call(cli_state *st, req *r, reply *rp) {
    nmzp_client *c = client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    if (!c) {
        nmzp_buf_free(&r->b);
        rp->status = -1;
        snprintf(rp->e.message, sizeof rp->e.message, "out of memory");
        return -1;
    }
    rp->status = nmzp_call(c, &r->b, &rp->v, &rp->e);
    nmzp_buf_free(&r->b);
    return rp->status;
}

static int upload(cli_state *st, req *r, const void *data, size_t n, reply *rp) {
    nmzp_client *c = client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_kint(&r->w, "size", (long long)n);
    nmzp_mw_end_map(&r->w);
    rp->status = c ? nmzp_call_upload_mem(c, &r->b, data, n, &rp->v, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    return rp->status;
}

/* a download (a model file, a trace) into out; rp->v = its head */
static int download(cli_state *st, req *r, nmzp_buf *out, reply *rp) {
    nmzp_client *c = client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    rp->status = c ? nmzp_call_download(c, &r->b, &rp->v, nmzp_write_to_buf, out, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    return rp->status;
}

static int need_model(cli_state *st) {
    if (st->remote.model[0]) return 1;
    fprintf(stderr, "error: no model selected on %s: create one with `new ...`, upload one with `load FILE`, or pick one "
                    "with `load NAME`\n",
            cli_remote_where(st));
    return 0;
}

static void random_name(char *out, size_t n, const char *prefix) {
    unsigned char r[3];
    char hex[7];
    nmzp_random(r, sizeof r);
    nmzp_hex(r, sizeof r, hex);
    snprintf(out, n, "%s-%s", prefix, hex);
}

/* a model name from a file name: its base name without .nmz, made valid */
static void name_from_file(const char *file, char *out, size_t n) {
    const char *b = file, *p;
    size_t w = 0;
    for (p = file; *p; p++)
        if (*p == '/' || *p == '\\') b = p + 1;
    for (p = b; *p && w + 1 < n && w < 64; p++) {
        char c = *p;
        if (!strcmp(p, ".nmz")) break;
        int keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                   (c == '.' && w > 0); /* a dot, but not first */
        out[w] = keep ? c : '-';
        w++;
    }
    while (w && out[w - 1] == '.') w--;
    out[w] = '\0';
    if (!nmzp_name_valid(out)) random_name(out, n, "model");
}

/* ---------------------------------------------------------- datasets */

static char *read_all(const char *path, size_t *n) {
    FILE *f = cli_fopen(path, "rb");
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (!f) return NULL;
    for (;;) {
        size_t k;
        if (len + 65536 + 1 > cap) {
            char *nb;
            cap = cap ? cap * 2 : 1 << 20;
            if (!(nb = realloc(buf, cap))) {
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = nb;
        }
        k = fread(buf + len, 1, 65536, f);
        len += k;
        if (k < 65536) break;
    }
    fclose(f);
    buf[len] = '\0';
    *n = len;
    return buf;
}

/* upload a local file as a dataset (once: named by its content); the name into out */
static int put_dataset(cli_state *st, const char *file, const char *format, const char *labels, char *out, size_t n) {
    char hex[65], base[48];
    size_t len, i, w = 0;
    char *data = read_all(file, &len);
    const char *b = file;
    req r;
    reply rp;
    if (!data) return fprintf(stderr, "error: cannot read %s\n", file), 1;
    nmzp_sha256_hex(data, len, hex);
    for (i = 0; file[i]; i++)
        if (file[i] == '/' || file[i] == '\\') b = file + i + 1;
    for (i = 0; b[i] && w < 32; i++) {
        char c = b[i];
        base[w++] = (char)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ? c : '-');
    }
    base[w] = '\0';
    snprintf(out, n, "%s-%.10s", w && base[0] != '-' ? base : "data", hex);
    begin(&r, "datasets.describe");
    nmzp_mw_kstr(&r.w, "name", out);
    if (call(st, &r, &rp) == 0 && nmzp_get_str(rp.v, "sha256") && !strcmp(nmzp_get_str(rp.v, "sha256"), hex)) {
        reply_free(&rp);
        free(data);
        return 0; /* the server has it already */
    }
    if (rp.status < 0) {
        server_error(st, &rp);
        reply_free(&rp);
        free(data);
        return 1;
    }
    reply_free(&rp);
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", out);
    nmzp_mw_kstr(&r.w, "format", format);
    if (labels) nmzp_mw_kstr(&r.w, "labels", labels);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    upload(st, &r, data, len, &rp);
    free(data);
    if (rp.status != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    printf("(uploaded %s, %.1f KiB, to %s as dataset %s)\n", file, len / 1024.0, cli_remote_where(st), out);
    reply_free(&rp);
    return 0;
}

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

/* the server's dataset for a local data spec (the same specs as local mode) */
static int remote_data(cli_state *st, const char *spec, int want_test, int sequence, char *out, size_t n) {
    if (!strcmp(spec, "mnist") || !strcmp(spec, "mnist:train") || !strcmp(spec, "mnist:test") || ends_with(spec, "idx3-ubyte")) {
        char img[1024], lab[1024], labname[96];
        if (ends_with(spec, "idx3-ubyte")) {
            char *p;
            snprintf(img, sizeof img, "%s", spec);
            snprintf(lab, sizeof lab, "%s", spec);
            if (!(p = strstr(lab, "images-idx3-ubyte")))
                return cli_fail("cannot guess the labels file for '%s' (expected a name like train-images-idx3-ubyte)", spec);
            memcpy(p, "labels-idx1-ubyte", 17);
        } else {
            const char *dir = getenv("NEUROMZ_DATA");
            int test = !strcmp(spec, "mnist:test") || (!strcmp(spec, "mnist") && want_test);
            if (!dir || !*dir) dir = "data";
            snprintf(img, sizeof img, "%s/%s-images-idx3-ubyte", dir, test ? "t10k" : "train");
            snprintf(lab, sizeof lab, "%s/%s-labels-idx1-ubyte", dir, test ? "t10k" : "train");
        }
        if (!cli_file_exists(img) || !cli_file_exists(lab))
            return fprintf(stderr, "error: %s or %s not found (`cmake --build build --target data` downloads MNIST)\n", img,
                           lab),
                   1;
        if (put_dataset(st, lab, "idx-labels", NULL, labname, sizeof labname)) return 1;
        return put_dataset(st, img, "idx-images", labname, out, n);
    }
    if (!cli_file_exists(spec)) return cli_fail("no such file: %s", spec);
    return put_dataset(st, spec, sequence ? "text" : "csv", NULL, out, n);
}

/* the server's description of the current model */
static int model_info(cli_state *st, reply *rp) {
    req r;
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (call(st, &r, rp) == 0) return 0;
    server_error(st, rp);
    reply_free(rp);
    return 1;
}

static int is_sequence(const reply *info) {
    int b = 0;
    nmzp_get_bool(info->v, "sequence", &b);
    return b;
}

static int cross_entropy(const reply *info) {
    const char *loss = nmzp_get_str(info->v, "loss");
    return loss && strstr(loss, "cross") != NULL;
}

/* the model on the server, downloaded into st->net (for views); cached by version */
static int fetch(cli_state *st) {
    reply info, file;
    req r;
    long long v = 0;
    char tmp[1100];
    FILE *f;
    nmz_net *net = NULL;
    nmzp_buf data;
    if (model_info(st, &info)) return 1;
    nmzp_get_int(info.v, "version", &v);
    reply_free(&info);
    if (st->net && st->remote.fetched == (long)v) return 0;
    nmzp_buf_init(&data);
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (download(st, &r, &data, &file) != 0) {
        int rc = server_error(st, &file);
        reply_free(&file);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&file);
    {
        const char *t = getenv("TEMP"), *t2 = getenv("TMPDIR");
        unsigned char rb[4];
        char hex[9];
        nmzp_random(rb, sizeof rb);
        nmzp_hex(rb, sizeof rb, hex);
        snprintf(tmp, sizeof tmp, "%s/neuromz-remote-%s.nmz", t ? t : t2 ? t2 : ".", hex);
    }
    f = cli_fopen(tmp, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write a temporary file for the downloaded model%s", NULL);
    }
    fclose(f);
    nmzp_buf_free(&data);
    if (nmz_net_load(&net, tmp) != NMZ_OK) {
        remove(tmp);
        return cli_lib_fail("the downloaded model");
    }
    remove(tmp);
    nmz_net_free(st->net);
    st->net = net;
    st->remote.fetched = (long)v;
    return 0;
}

/* ------------------------------------------------------------ commands */

static void device_arg(cli_state *st, nmzp_mw *w) {
    if (st->device_set) nmzp_mw_kstr(w, "device", st->device);
}

static int r_new(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    char name[80] = "", ds[96];
    int i, rc = 1;
    begin(&r, "models.create");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--name") && i + 1 < argc) {
            snprintf(name, sizeof name, "%s", argv[++i]);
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
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (call(st, &r, &rp) == 0) {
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
    if (call(st, &r, &rp) != 0) {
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
    reply_free(&rp);
    return 0;
}

static int r_save(cli_state *st, int argc, char **argv) {
    char file[1024];
    req r;
    reply rp;
    nmzp_buf data;
    FILE *f;
    if (!need_model(st)) return 1;
    if (argc > 2 && strcmp(argv[2], "--no-optimizer"))
        return cli_fail("usage: save [FILE] (downloads the model from the server)%s", NULL);
    if (argc >= 2 && strcmp(argv[1], "--no-optimizer")) snprintf(file, sizeof file, "%s", argv[1]);
    else snprintf(file, sizeof file, "%s.nmz", st->remote.model);
    nmzp_buf_init(&data);
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (download(st, &r, &data, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&rp);
    f = cli_fopen(file, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write %s", file);
    }
    fclose(f);
    printf("Saved model %s from %s to %s (%lu bytes; the same file on every device).\n", st->remote.model,
           cli_remote_where(st), file, (unsigned long)data.len);
    nmzp_buf_free(&data);
    return 0;
}

/* -------------------------------------------------------------- train */

typedef struct follow {
    int ce, has_val, ended, every, max_epochs, quiet, ran;
    double t0;
    /* the end: the final job object's parts */
    char state[16], out[80], err_name[40], err_msg[700];
    long long epochs, best;
    double loss, acc, vloss, peak;
    int converged;
} follow;

static double num_or_nan(const nmzp_val *j, const char *k) {
    double d;
    return nmzp_get_num(j, k, &d) ? d : NAN;
}

static int on_event(void *user, const char *event, long long seq, const nmzp_val *j) {
    follow *s = (follow *)user;
    (void)seq;
    if (!strcmp(event, "end")) {
        const nmzp_val *res = nmzp_get(j, "result"), *err = nmzp_get(j, "error");
        snprintf(s->state, sizeof s->state, "%s", nmzp_get_str(j, "state") ? nmzp_get_str(j, "state") : "?");
        snprintf(s->out, sizeof s->out, "%s", nmzp_get_str(j, "output_model") ? nmzp_get_str(j, "output_model") : "");
        snprintf(s->err_name, sizeof s->err_name, "%s", nmzp_get_str(err, "name") ? nmzp_get_str(err, "name") : "");
        snprintf(s->err_msg, sizeof s->err_msg, "%s", nmzp_get_str(err, "message") ? nmzp_get_str(err, "message") : "?");
        nmzp_get_int(res, "epochs", &s->epochs);
        nmzp_get_int(res, "best_epoch", &s->best);
        s->loss = num_or_nan(res, "loss");
        s->acc = num_or_nan(res, "accuracy");
        s->vloss = num_or_nan(res, "val_loss");
        nmzp_get_bool(res, "converged", &s->converged);
        if (!nmzp_get_num(j, "gpu_memory_peak_mb", &s->peak)) s->peak = 0;
        s->ended = 1;
        return 0;
    }
    if (!strcmp(event, "state")) {
        const char *state = nmzp_get_str(j, "state"), *cfg = nmzp_get_str(j, "config");
        if (state && !strcmp(state, "running") && !s->quiet) {
            long long e = 0;
            printf("  running on device %s%s%s\n", nmzp_get_str(j, "device") ? nmzp_get_str(j, "device") : "?",
                   cfg ? ": " : "", cfg ? cfg : "");
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &e)) s->max_epochs = (int)e;
            s->ran = 1;
        } else if (state && !strcmp(state, "queued") && s->ran && !s->quiet) {
            printf("  waiting again: out of GPU memory beside other jobs; it runs again when the GPU is free\n");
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

static int r_train(cli_state *st, int argc, char **argv) {
    const char *spec = NULL, *val = NULL, *device = st->device_set ? st->device : NULL;
    char ds[96], vds[96], jid[32] = "";
    long limit = 0, every = 0;
    int i, header = -1, quiet = 0, rc = 1, seq, ce;
    req r;
    reply info, rp;
    follow s;
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    ce = cross_entropy(&info);
    reply_free(&info);
    begin(&r, "jobs.train");
    nmzp_mw_key(&r.w, "args"); /* the training options as the program spells them: the server parses them the same way */
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(a, "--val-file") && i + 1 < argc) val = argv[++i];
        else if (!strcmp(a, "--header") || !strcmp(a, "--no-header")) header = !strcmp(a, "--header");
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--every") && i + 1 < argc) every = atol(argv[++i]);
        else if ((!strcmp(a, "--device") && i + 1 < argc) || !strncmp(a, "--device=", 9)) device = a[8] == '=' ? a + 9 : argv[++i];
        else if (cli_is_option(a)) {
            nmzp_mw_str(&r.w, a);
            if (takes_value(a) && i + 1 < argc) nmzp_mw_str(&r.w, argv[++i]); /* its value */
        } else if (!spec) {
            spec = a;
        } else {
            nmzp_buf_free(&r.b);
            return cli_fail("train takes one dataset; unexpected '%s'", a);
        }
    }
    nmzp_mw_end_arr(&r.w);
    if (!spec) {
        nmzp_buf_free(&r.b);
        return cli_fail("usage: train DATA [options]   DATA = FILE.csv, a text file, mnist, or an IDX images file%s", NULL);
    }
    if (remote_data(st, spec, 0, seq, ds, sizeof ds) || (val && remote_data(st, val, 0, seq, vds, sizeof vds))) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    nmzp_mw_kstr(&r.w, "model", st->remote.model);
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (val) nmzp_mw_kstr(&r.w, "validation", vds);
    if (device) nmzp_mw_kstr(&r.w, "device", device);
    if (st->remote.save[0]) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    if (call(st, &r, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    snprintf(jid, sizeof jid, "%s", nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    reply_free(&rp);
    printf("Training model %s on %s: job %s, dataset %s%s%s\n", st->remote.model, cli_remote_where(st), jid, ds,
           device ? ", device " : "", device ? device : "");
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
    {
        nmzp_error e;
        int st2 = nmzp_call_events(client(st), &r.b, NULL, on_event, &s, &e);
        nmzp_buf_free(&r.b);
        if (st2 != 0) {
            fprintf(stderr, "error: %s: the progress broke off: %s (the job goes on: jobs.status %s)\n", cli_remote_where(st),
                    e.message, jid);
            return 1;
        }
    }
    if (!s.ended) return cli_fail("the server ended the progress before the job finished%s", NULL);
    if (!strcmp(s.state, "failed")) {
        fprintf(stderr, "error: training failed on %s: %s\n", cli_remote_where(st), s.err_msg);
        if (!strcmp(s.err_name, "out_of_memory")) fprintf(stderr, "  (try a smaller --batch)\n");
        return 1;
    }
    if (!strcmp(s.state, "cancelled")) printf("Cancelled after %lld epoch(s): ", s.epochs);
    else if (s.converged) printf("Converged after %lld epoch(s): ", s.epochs);
    else if (s.best > 0 && s.best < s.epochs) printf("Early stop after %lld epoch(s), kept epoch %lld: ", s.epochs, s.best);
    else printf("Finished %lld epoch(s): ", s.epochs);
    printf("loss %.6g, ", s.loss);
    cli_print_acc(s.acc);
    printf(" on the training set, %.1fs (on %s)\n", cli_now() - s.t0, cli_remote_where(st));
    if (!isnan(s.vloss)) printf("  validation: loss %.6g\n", s.vloss);
    if (s.peak > 0) printf("  GPU memory: %.*f MiB at most (on the server)\n", s.peak < 10 ? 1 : 0, s.peak);
    if (s.out[0] && strcmp(s.out, st->remote.model)) {
        printf("  (save=client: the trained model is %s; the stored %s is unchanged. `save FILE` keeps it)\n", s.out,
               st->remote.model);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", s.out);
    }
    st->remote.fetched = 0;
    return 0;
}

/* ------------------------------------------------ test, predict, generate */

static int r_test(cli_state *st, int argc, char **argv) {
    const char *spec = NULL;
    long limit = 0;
    int i, header = -1, seq;
    char ds[96];
    req r;
    reply info, rp;
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    reply_free(&info);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) header = !strcmp(argv[i], "--header");
        else if (cli_is_option(argv[i])) return cli_fail("unknown option '%s' for test", argv[i]);
        else spec = argv[i];
    }
    if (!spec) return cli_fail("usage: test DATA [--limit N]%s", NULL);
    if (remote_data(st, spec, 1, seq, ds, sizeof ds)) return 1;
    begin(&r, "models.test");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    device_arg(st, &r.w);
    if (call(st, &r, &rp) != 0) {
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
        printf("Tested on %s: %lld samples (on %s, device %s)\n  loss %.6g   ", spec, n, cli_remote_where(st),
               dev ? dev : "?", loss);
        if (nmzp_get_num(rp.v, "perplexity", &ppl)) printf("perplexity %.3f (per character)   ", ppl);
        cli_print_acc(acc);
        printf("\n");
        if (cm && cm->type == NMZP_ARRAY && cm->n > 1) {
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

static int r_predict(cli_state *st, int argc, char **argv) {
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
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
    }
    begin(&r, "models.predict");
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
    if (call(st, &r, &rp) != 0) {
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
            else printf("  %.6g", y[k]);
        }
        printf("\n");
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
        printf("(computed on %s)\n", cli_remote_where(st));
        free(y);
        free(t);
    }
    reply_free(&rp);
    return 0;
}

static int r_generate(cli_state *st, int argc, char **argv) {
    static const struct {
        const char *flag, *key;
        int kind; /* 0 string, 1 number (int), 2 flag, 3 number (float) */
    } map[] = {{"--prime", "prime", 0},  {"--length", "length", 1},   {"--temperature", "temperature", 3},
               {"--top-k", "top_k", 1},  {"--seed", "seed", 1},       {"--count", "count", 1},
               {"--context", "context", 1}, {"--new-only", "new_only", 2}, {"--no-cache", "no_cache", 2},
               {NULL, NULL, 0}};
    req r;
    reply rp;
    int i, k;
    if (!need_model(st)) return 1;
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    for (i = 1; i < argc; i++) {
        for (k = 0; map[k].flag && strcmp(map[k].flag, argv[i]); k++) {
        }
        if (!strcmp(argv[i], "--data") && i + 1 < argc) {
            char ds[96];
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) {
                nmzp_buf_free(&r.b);
                return 1;
            }
            nmzp_mw_kstr(&r.w, "dataset", ds);
            continue;
        }
        if (!map[k].flag) {
            nmzp_buf_free(&r.b);
            return cli_fail("unknown option '%s' for generate (see `help generate`)", argv[i]);
        }
        if (map[k].kind == 2) {
            nmzp_mw_kbool(&r.w, map[k].key, 1);
            continue;
        }
        if (i + 1 >= argc) {
            nmzp_buf_free(&r.b);
            return cli_fail("option %s needs a value", argv[i]);
        }
        i++;
        if (map[k].kind == 0) {
            nmzp_mw_kstr(&r.w, map[k].key, argv[i]);
        } else {
            double d;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                return cli_fail("'%s' is not a number", argv[i]);
            }
            if (map[k].kind == 1 && d == (double)(long long)d) nmzp_mw_kint(&r.w, map[k].key, (long long)d);
            else nmzp_mw_kfloat(&r.w, map[k].key, d);
        }
    }
    device_arg(st, &r.w);
    if (call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    {
        const char *kind = nmzp_get_str(rp.v, "kind");
        size_t n;
        if (kind && !strcmp(kind, "items")) {
            const nmzp_val *it = nmzp_get(rp.v, "items");
            for (n = 0; it && n < it->n; n++) {
                int known = 0;
                nmzp_get_bool(it->items[n], "known", &known);
                printf("  %2lu. %s%s\n", (unsigned long)n + 1, nmzp_get_str(it->items[n], "text"),
                       known ? "   (in the training data)" : "");
            }
        } else {
            const nmzp_val *tx = nmzp_get(rp.v, "texts");
            for (n = 0; tx && n < tx->n; n++) {
                if (tx->n > 1) printf("--- text %lu\n", (unsigned long)n + 1);
                printf("%s\n", nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "");
            }
        }
        printf("(generated on %s)\n", cli_remote_where(st));
    }
    reply_free(&rp);
    return 0;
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
    if (download(st, &r, &lines, &rp) != 0) { /* the library's JSON lines, carried as bytes */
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
    if (call(st, &r, &rp) != 0) {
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
            nmzp_get_num(x, "memory_free_mb", &fr);
            nmzp_get_num(x, "memory_used_mb", &used);
            nmzp_get_num(x, "memory_limit_mb", &lim);
            printf("  %-6s ready: %s, compute capability %s, %.0f MiB (%.0f free; jobs hold %.1f MiB, may hold %.0f)\n",
                   nmzp_get_str(x, "name"), nmzp_get_str(x, "device"),
                   nmzp_get_str(x, "compute_capability") ? nmzp_get_str(x, "compute_capability") : "?", tot, fr, used,
                   lim);
        } else {
            printf("  %-6s ready: %s\n", nmzp_get_str(x, "name"), nmzp_get_str(x, "device"));
        }
    }
    reply_free(&rp);
    begin(&r, "server.info");
    if (call(st, &r, &rp) == 0)
        printf("Server: %s %s, protocol %s, library %s; you are %s (session %s)\n", nmzp_get_str(rp.v, "name"),
               nmzp_get_str(rp.v, "version"), nmzp_get_str(rp.v, "protocol"), nmzp_get_str(rp.v, "library"),
               nmzp_get_str(nmzp_get(rp.v, "user"), "name"), nmzp_get_str(rp.v, "session"));
    reply_free(&rp);
    return 0;
}

/* --------------------------------------------------------------- the dispatcher */

int cli_remote_run(cli_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = 1;
    if (!strcmp(c, "new")) return r_new(st, argc, argv);
    if (!strcmp(c, "load")) return r_load(st, argc, argv);
    if (!strcmp(c, "save")) return r_save(st, argc, argv);
    if (!strcmp(c, "train")) return r_train(st, argc, argv);
    if (!strcmp(c, "test")) return r_test(st, argc, argv);
    if (!strcmp(c, "predict")) return r_predict(st, argc, argv);
    if (!strcmp(c, "generate")) return r_generate(st, argc, argv);
    if (!strcmp(c, "trace")) return r_trace(st, argc, argv);
    if (!strcmp(c, "clear")) {
        st->remote.model[0] = '\0';
        st->remote.fetched = 0;
        cli_replace_net(st, NULL, NULL);
        printf("No model selected on %s.\n", cli_remote_where(st));
        return 0;
    }
    if (!strcmp(c, "show")) {
        if (argc > 1 && !strcmp(argv[1], "device")) return show_device_remote(st);
        if (!need_model(st) || fetch(st)) return 1;
        printf("(model %s from %s, version %ld; shown here)\n", st->remote.model, cli_remote_where(st), st->remote.fetched);
        *handled = 0; /* the program's own views of the downloaded model */
        return 0;
    }
    if (!strcmp(c, "set") && argc >= 2 && !strncmp(argv[1], "--device", 8)) {
        *handled = 0; /* the device asked of the server from now on */
        return 0;
    }
    if (!strcmp(c, "step") || !strcmp(c, "gradcheck") || !strcmp(c, "compare") || !strcmp(c, "reinit") ||
        !strcmp(c, "set")) {
        fprintf(stderr, "error: `%s` runs locally only (this is %s): `save FILE`, then use it with --profile local "
                        "(or a profile with mode = local)\n",
                c, cli_remote_where(st));
        return 1;
    }
    *handled = 0; /* help, quit, exit */
    return 0;
}
