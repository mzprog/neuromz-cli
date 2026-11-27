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
 *     host = 192.168.1.20      # host[:port]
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
 * which server it used. Plain HTTP: TLS through a reverse proxy. */
#include "cli.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"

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
                    fprintf(stderr, "error: %s:%d: host is HOST or HOST:PORT (plain HTTP; for TLS use a proxy)\n", path,
                            line_no);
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
            fprintf(stderr, "error: --host takes HOST or HOST:PORT (plain HTTP), got '%s'\n", host);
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
        snprintf(c->user_agent, sizeof c->user_agent, "neuromz-cli/%s", NMZ_VERSION_STRING);
        c->timeout_ms = 600000; /* inference on a big model may take a while */
        st->remote.client = c;
    }
    return c;
}

typedef struct reply {
    nmzp_response r;
    nmzp_json *j;
} reply;

static void reply_free(reply *rp) {
    nmzp_response_free(&rp->r);
    nmzp_json_free(rp->j);
    memset(rp, 0, sizeof *rp);
}

/* one request; -1 = the server could not be reached (printed) */
static int call(cli_state *st, const char *method, const char *path, const char *ctype, const void *body, size_t n,
                reply *rp) {
    nmzp_client *c = client(st);
    memset(rp, 0, sizeof *rp);
    if (!c) return cli_fail("out of memory%s", NULL), -1;
    if (nmzp_client_request(c, method, path, body ? (ctype ? ctype : "application/json") : NULL, body,
                            body ? (n ? n : strlen((const char *)body)) : 0, NULL, &rp->r)) {
        fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), c->err);
        return -1;
    }
    if (rp->r.body.len && rp->r.body.data[0] == '{') rp->j = nmzp_json_parse(rp->r.body.data, rp->r.body.len, 64, NULL, 0);
    return rp->r.status;
}

/* an error answer, printed with where it came from; returns 1 */
static int server_error(cli_state *st, const reply *rp) {
    char msg[900];
    nmzp_response_error(&rp->r, msg, sizeof msg);
    fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), msg);
    if (rp->r.status == 401)
        fprintf(stderr, "  (the token is missing or wrong: `token =` in the profile, or --token)\n");
    return 1;
}

static int need_model(cli_state *st) {
    if (st->remote.model[0]) return 1;
    fprintf(stderr, "error: no model selected on %s: create one with `new ...`, upload one with `load FILE`, or pick one "
                    "with `load NAME`\n",
            cli_remote_where(st));
    return 0;
}

static const char *mpath(cli_state *st, const char *suffix) {
    static char b[300];
    snprintf(b, sizeof b, "/v1/models/%s%s", st->remote.model, suffix);
    return b;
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
        out[w++] = (char)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                                  c == '_' || (c == '.' && w)
                              ? c
                              : '-');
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
    char hex[65], base[48], path[400];
    size_t len, i, w = 0;
    char *data = read_all(file, &len);
    const char *b = file;
    reply rp;
    int status;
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
    snprintf(path, sizeof path, "/v1/datasets/%s", out);
    status = call(st, "GET", path, NULL, NULL, 0, &rp);
    if (status == 200 && nmzp_json_get_str(rp.j, "sha256") && !strcmp(nmzp_json_get_str(rp.j, "sha256"), hex)) {
        reply_free(&rp);
        free(data);
        return 0; /* the server has it already */
    }
    reply_free(&rp);
    if (status < 0) {
        free(data);
        return 1;
    }
    snprintf(path, sizeof path, "/v1/datasets/%s?format=%s&overwrite=true%s%s", out, format, labels ? "&labels=" : "",
             labels ? labels : "");
    status = call(st, "PUT", path, "application/octet-stream", data, len, &rp);
    free(data);
    if (status != 200 && status != 201) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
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
    int status = call(st, "GET", mpath(st, ""), NULL, NULL, 0, rp);
    if (status == 200 && rp->j) return 0;
    if (status >= 0) server_error(st, rp);
    reply_free(rp);
    return 1;
}

static int is_sequence(const reply *info) {
    int b = 0;
    nmzp_json_get_bool(info->j, "sequence", &b);
    return b;
}

/* the model on the server, downloaded into st->net (for views); cached by version */
static int fetch(cli_state *st) {
    reply info, file;
    double v = 0;
    char tmp[1100];
    FILE *f;
    nmz_net *net = NULL;
    if (model_info(st, &info)) return 1;
    nmzp_json_get_num(info.j, "version", &v);
    reply_free(&info);
    if (st->net && st->remote.fetched == (long)v) return 0;
    if (call(st, "GET", mpath(st, "/file"), NULL, NULL, 0, &file) != 200) {
        int r = file.r.status ? server_error(st, &file) : 1;
        reply_free(&file);
        return r;
    }
    {
        const char *t = getenv("TEMP"), *t2 = getenv("TMPDIR");
        unsigned char r[4];
        char hex[9];
        nmzp_random(r, sizeof r);
        nmzp_hex(r, sizeof r, hex);
        snprintf(tmp, sizeof tmp, "%s/neuromz-remote-%s.nmz", t ? t : t2 ? t2 : ".", hex);
    }
    f = cli_fopen(tmp, "wb");
    if (!f || fwrite(file.r.body.data, 1, file.r.body.len, f) != file.r.body.len) {
        if (f) fclose(f);
        reply_free(&file);
        return cli_fail("cannot write a temporary file for the downloaded model%s", NULL);
    }
    fclose(f);
    reply_free(&file);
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

static void device_body(cli_state *st, nmzp_jw *w) {
    if (st->device_set) nmzp_jw_kstr(w, "device", st->device);
}

static int r_new(cli_state *st, int argc, char **argv) {
    nmzp_buf body;
    nmzp_jw w;
    reply rp;
    char name[80] = "", ds[96];
    int i, status, rc = 1;
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    nmzp_jw_key(&w, "args");
    nmzp_jw_arr(&w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--name") && i + 1 < argc) {
            snprintf(name, sizeof name, "%s", argv[++i]);
        } else if (!strcmp(a, "--data") && i + 1 < argc) { /* the text goes to the server */
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) goto out;
            nmzp_jw_str(&w, "--data");
            nmzp_jw_str(&w, ds);
        } else if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : cli_opt_value(argc, argv, &i);
            if (!v || cli_device_set(st, v, 1)) goto out;
        } else {
            nmzp_jw_str(&w, a);
        }
    }
    nmzp_jw_end_arr(&w);
    if (!name[0]) {
        if (st->output) name_from_file(st->output, name, sizeof name);
        else random_name(name, sizeof name, "model");
    }
    if (!nmzp_name_valid(name)) {
        cli_fail("'%s' is not a valid model name (letters, digits, . _ -; at most 64)", name);
        goto out;
    }
    nmzp_jw_kstr(&w, "name", name);
    if (st->remote.save[0]) nmzp_jw_kstr(&w, "save", st->remote.save);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", "/v1/models", NULL, body.data, body.len, &rp);
    if (status == 201 || status == 200) {
        const nmzp_json *ex = nmzp_json_get(rp.j, "explanation"), *m = nmzp_json_get(rp.j, "model");
        size_t k;
        for (k = 0; ex && k < ex->n; k++) printf("%s\n", nmzp_json_str(ex->items[k]) ? nmzp_json_str(ex->items[k]) : "");
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.fetched = 0;
        printf("(built on %s as model %s, kept %s)\n", cli_remote_where(st), name,
               nmzp_json_get_str(m, "storage") && !strcmp(nmzp_json_get_str(m, "storage"), "client")
                   ? "for this client: `save FILE` keeps it"
                   : "in the server's model store");
        rc = 0;
    } else if (status >= 0) {
        rc = server_error(st, &rp);
    }
    reply_free(&rp);
out:
    nmzp_buf_free(&body);
    return rc;
}

static int r_load(cli_state *st, int argc, char **argv) {
    char name[80], path[400];
    reply rp;
    int status;
    if (argc != 2) return cli_fail("usage: load FILE (uploads it) | load NAME (a model on the server)%s", NULL);
    if (cli_file_exists(argv[1])) {
        size_t n;
        char *data = read_all(argv[1], &n);
        if (!data) return cli_fail("cannot read %s", argv[1]);
        name_from_file(argv[1], name, sizeof name);
        snprintf(path, sizeof path, "/v1/models/%s/file?overwrite=true&save=%s", name,
                 st->remote.save[0] ? st->remote.save : "server");
        status = call(st, "PUT", path, "application/octet-stream", data, n, &rp);
        free(data);
        if (status != 200 && status != 201) {
            int r = status < 0 ? 1 : server_error(st, &rp);
            reply_free(&rp);
            return r;
        }
        reply_free(&rp);
        snprintf(st->remote.model, sizeof st->remote.model, "%s", name);
        st->remote.fetched = 0;
        printf("Uploaded %s to %s as model %s.\n", argv[1], cli_remote_where(st), name);
        return 0;
    }
    if (!nmzp_name_valid(argv[1])) return cli_fail("no file %s here, and it is not a model name on the server", argv[1]);
    snprintf(path, sizeof path, "/v1/models/%s", argv[1]);
    status = call(st, "GET", path, NULL, NULL, 0, &rp);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    snprintf(st->remote.model, sizeof st->remote.model, "%s", argv[1]);
    st->remote.fetched = 0;
    {
        double p = 0, v = 0;
        nmzp_json_get_num(rp.j, "params", &p);
        nmzp_json_get_num(rp.j, "version", &v);
        printf("Using model %s on %s (%.0f parameters, version %.0f).\n", argv[1], cli_remote_where(st), p, v);
    }
    reply_free(&rp);
    return 0;
}

static int r_save(cli_state *st, int argc, char **argv) {
    char file[1024];
    reply rp;
    FILE *f;
    int status;
    if (!need_model(st)) return 1;
    if (argc > 2 && strcmp(argv[2], "--no-optimizer"))
        return cli_fail("usage: save [FILE] (downloads the model from the server)%s", NULL);
    if (argc >= 2 && strcmp(argv[1], "--no-optimizer")) snprintf(file, sizeof file, "%s", argv[1]);
    else snprintf(file, sizeof file, "%s.nmz", st->remote.model);
    status = call(st, "GET", mpath(st, "/file"), NULL, NULL, 0, &rp);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    f = cli_fopen(file, "wb");
    if (!f || fwrite(rp.r.body.data, 1, rp.r.body.len, f) != rp.r.body.len) {
        if (f) fclose(f);
        reply_free(&rp);
        return cli_fail("cannot write %s", file);
    }
    fclose(f);
    printf("Saved model %s from %s to %s (%lu bytes; the same file on every device).\n", st->remote.model,
           cli_remote_where(st), file, (unsigned long)rp.r.body.len);
    reply_free(&rp);
    return 0;
}

/* -------------------------------------------------------------- train */

typedef struct stream {
    nmzp_sse sse;
    int ce, has_val, ended, every, max_epochs, quiet, ran;
    double t0;
    char final[16384];
    cli_state *st;
} stream;

static double num_or_nan(const nmzp_json *j, const char *k) {
    double d;
    return nmzp_json_get_num(j, k, &d) ? d : NAN;
}

static int on_event(const char *event, const char *id, const char *data, void *user) {
    stream *s = (stream *)user;
    nmzp_json *j;
    (void)id;
    if (!strcmp(event, "end")) {
        snprintf(s->final, sizeof s->final, "%s", data);
        s->ended = 1;
        return 1;
    }
    j = nmzp_json_parse(data, strlen(data), 64, NULL, 0);
    if (!strcmp(event, "state") && j) {
        const char *state = nmzp_json_get_str(j, "state"), *cfg = nmzp_json_get_str(j, "config");
        if (state && !strcmp(state, "running") && !s->quiet) {
            const nmzp_json *pr = nmzp_json_get(j, "progress");
            double e = 0;
            printf("  running on device %s%s%s\n", nmzp_json_get_str(j, "device") ? nmzp_json_get_str(j, "device") : "?",
                   cfg ? ": " : "", cfg ? cfg : "");
            if (nmzp_json_get_num(pr, "epochs", &e)) s->max_epochs = (int)e;
            s->ran = 1;
        } else if (state && !strcmp(state, "queued") && s->ran && !s->quiet) {
            printf("  waiting again: out of GPU memory beside other jobs; it runs again when the GPU is free\n");
        }
    } else if (!strcmp(event, "epoch") && j && !s->quiet) {
        nmz_epoch_info info;
        double d;
        int b = 0;
        memset(&info, 0, sizeof info);
        info.epoch = nmzp_json_get_num(j, "epoch", &d) ? (int)d : 0;
        info.loss = num_or_nan(j, "loss");
        info.accuracy = num_or_nan(j, "accuracy");
        info.val_loss = num_or_nan(j, "val_loss");
        info.val_accuracy = num_or_nan(j, "val_accuracy");
        info.learning_rate = (float)num_or_nan(j, "learning_rate");
        info.clipped_batches = nmzp_json_get_num(j, "clipped_batches", &d) ? (int)d : 0;
        if (nmzp_json_get_bool(j, "improved", &b)) info.improved = b;
        s->has_val = !isnan(info.val_loss);
        if (info.epoch == 1 || info.epoch % s->every == 0 || info.epoch == s->max_epochs || s->has_val)
            cli_print_epoch(&info, s->ce, s->has_val, s->t0);
    }
    nmzp_json_free(j);
    return 0;
}

static int on_bytes(const char *p, size_t n, void *user) {
    stream *s = (stream *)user;
    return nmzp_sse_feed(&s->sse, p, n) != 0;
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
    char ds[96], vds[96], jid[32] = "", path[96];
    long limit = 0, every = 0;
    int i, header = -1, quiet = 0, status, rc = 1, seq;
    nmzp_buf body;
    nmzp_jw w;
    reply info, rp;
    stream s;
    nmzp_response sr;
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    nmzp_jw_key(&w, "args"); /* the training options as the program spells them: the server parses them the same way */
    nmzp_jw_arr(&w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(a, "--val-file") && i + 1 < argc) val = argv[++i];
        else if (!strcmp(a, "--header") || !strcmp(a, "--no-header")) header = !strcmp(a, "--header");
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--every") && i + 1 < argc) every = atol(argv[++i]);
        else if ((!strcmp(a, "--device") && i + 1 < argc) || !strncmp(a, "--device=", 9)) device = a[8] == '=' ? a + 9 : argv[++i];
        else if (cli_is_option(a)) {
            nmzp_jw_str(&w, a);
            if (takes_value(a) && i + 1 < argc) nmzp_jw_str(&w, argv[++i]); /* its value */
        } else if (!spec) {
            spec = a;
        } else {
            nmzp_buf_free(&body);
            reply_free(&info);
            return cli_fail("train takes one dataset; unexpected '%s'", a);
        }
    }
    nmzp_jw_end_arr(&w);
    if (!spec) {
        nmzp_buf_free(&body);
        reply_free(&info);
        return cli_fail("usage: train DATA [options]   DATA = FILE.csv, a text file, mnist, or an IDX images file%s", NULL);
    }
    if (remote_data(st, spec, 0, seq, ds, sizeof ds) || (val && remote_data(st, val, 0, seq, vds, sizeof vds))) {
        nmzp_buf_free(&body);
        reply_free(&info);
        return 1;
    }
    nmzp_jw_kstr(&w, "type", "train");
    nmzp_jw_kstr(&w, "model", st->remote.model);
    nmzp_jw_kstr(&w, "dataset", ds);
    if (val) nmzp_jw_kstr(&w, "validation", vds);
    if (device) nmzp_jw_kstr(&w, "device", device);
    if (st->remote.save[0]) nmzp_jw_kstr(&w, "save", st->remote.save);
    if (limit > 0) nmzp_jw_kint(&w, "limit", limit);
    if (header >= 0) nmzp_jw_kbool(&w, "header", header);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", "/v1/jobs", NULL, body.data, body.len, &rp);
    nmzp_buf_free(&body);
    if (status != 202) {
        rc = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        reply_free(&info);
        return rc;
    }
    snprintf(jid, sizeof jid, "%s", nmzp_json_get_str(rp.j, "id") ? nmzp_json_get_str(rp.j, "id") : "");
    reply_free(&rp);
    printf("Training model %s on %s: job %s, dataset %s%s%s\n", st->remote.model, cli_remote_where(st), jid, ds,
           device ? ", device " : "", device ? device : "");
    memset(&s, 0, sizeof s);
    s.st = st;
    s.ce = nmzp_json_get_str(info.j, "loss") && strstr(nmzp_json_get_str(info.j, "loss"), "cross");
    s.every = every > 0 ? (int)every : 1;
    s.quiet = quiet;
    s.t0 = cli_now();
    reply_free(&info);
    nmzp_sse_init(&s.sse, on_event, &s);
    snprintf(path, sizeof path, "/v1/jobs/%s/events", jid);
    if (nmzp_client_stream(client(st), "GET", path, "Accept: text/event-stream\r\n", on_bytes, &s, &sr)) {
        fprintf(stderr, "error: %s: the progress stream broke: %s (the job goes on: GET /v1/jobs/%s)\n",
                cli_remote_where(st), client(st)->err, jid);
        nmzp_sse_free(&s.sse);
        return 1;
    }
    nmzp_response_free(&sr);
    nmzp_sse_free(&s.sse);
    if (!s.ended) return cli_fail("the server ended the progress stream before the job finished%s", NULL);
    {
        nmzp_json *j = nmzp_json_parse(s.final, strlen(s.final), 64, NULL, 0);
        const char *state = nmzp_json_get_str(j, "state"), *out = nmzp_json_get_str(j, "output_model");
        const nmzp_json *res = nmzp_json_get(j, "result"), *err = nmzp_json_get(j, "error");
        double ep = 0, loss = NAN, acc = NAN, vl = NAN, peak = 0, best = 0;
        int conv = 0;
        nmzp_json_get_num(res, "epochs", &ep);
        nmzp_json_get_num(res, "loss", &loss);
        nmzp_json_get_num(res, "accuracy", &acc);
        nmzp_json_get_num(res, "val_loss", &vl);
        nmzp_json_get_num(res, "best_epoch", &best);
        nmzp_json_get_bool(res, "converged", &conv);
        if (state && !strcmp(state, "failed")) {
            fprintf(stderr, "error: training failed on %s: %s\n", cli_remote_where(st),
                    nmzp_json_get_str(err, "message") ? nmzp_json_get_str(err, "message") : "?");
            if (nmzp_json_get_str(err, "code") && !strcmp(nmzp_json_get_str(err, "code"), "out_of_memory"))
                fprintf(stderr, "  (try a smaller --batch)\n");
        } else {
            if (state && !strcmp(state, "cancelled")) printf("Cancelled after %.0f epoch(s): ", ep);
            else if (conv) printf("Converged after %.0f epoch(s): ", ep);
            else if (best > 0 && best < ep) printf("Early stop after %.0f epoch(s), kept epoch %.0f: ", ep, best);
            else printf("Finished %.0f epoch(s): ", ep);
            printf("loss %.6g, ", loss);
            cli_print_acc(acc);
            printf(" on the training set, %.1fs (on %s)\n", cli_now() - s.t0, cli_remote_where(st));
            if (!isnan(vl)) printf("  validation: loss %.6g%s\n", vl, s.ce ? "" : "");
            if (nmzp_json_get_num(j, "gpu_memory_peak_mb", &peak) && peak > 0)
                printf("  GPU memory: %.*f MiB at most (on the server)\n", peak < 10 ? 1 : 0, peak);
            if (out && strcmp(out, st->remote.model)) {
                printf("  (save=client: the trained model is %s; the stored %s is unchanged. `save FILE` keeps it)\n", out,
                       st->remote.model);
                snprintf(st->remote.model, sizeof st->remote.model, "%s", out);
            }
            st->remote.fetched = 0;
            rc = 0;
        }
        nmzp_json_free(j);
    }
    return rc;
}

/* ------------------------------------------------ test, predict, generate */

static int r_test(cli_state *st, int argc, char **argv) {
    const char *spec = NULL;
    long limit = 0;
    int i, header = -1, status, seq;
    char ds[96];
    nmzp_buf body;
    nmzp_jw w;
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
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "dataset", ds);
    if (limit > 0) nmzp_jw_kint(&w, "limit", limit);
    if (header >= 0) nmzp_jw_kbool(&w, "header", header);
    device_body(st, &w);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", mpath(st, "/test"), NULL, body.data, body.len, &rp);
    nmzp_buf_free(&body);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    {
        double n = 0, loss = NAN, acc = NAN, ppl = NAN;
        const nmzp_json *cm = nmzp_json_get(rp.j, "confusion"), *cls = nmzp_json_get(rp.j, "classes");
        const char *dev = nmzp_http_header(&rp.r.head, "X-NeuroMZ-Device");
        nmzp_json_get_num(rp.j, "samples", &n);
        nmzp_json_get_num(rp.j, "loss", &loss);
        nmzp_json_get_num(rp.j, "accuracy", &acc);
        printf("Tested on %s: %.0f samples (on %s, device %s)\n  loss %.6g   ", spec, n, cli_remote_where(st),
               dev ? dev : "?", loss);
        if (nmzp_json_get_num(rp.j, "perplexity", &ppl)) printf("perplexity %.3f (per character)   ", ppl);
        cli_print_acc(acc);
        printf("\n");
        if (cm && cm->type == NMZP_JSON_ARRAY && cm->n > 1) {
            size_t r, c, k = cm->n;
            int named = cls && cls->type == NMZP_JSON_ARRAY && cls->n == k;
            printf("  confusion matrix (rows = true class, columns = predicted)\n  %14s", "");
            for (c = 0; c < k; c++) printf(" %*.10s", k > 8 ? 6 : 10, named ? nmzp_json_str(cls->items[c]) : "");
            printf("\n");
            for (r = 0; r < k; r++) {
                char lbl[32];
                snprintf(lbl, sizeof lbl, "%lu", (unsigned long)r + 1);
                printf("  %14.14s", named ? nmzp_json_str(cls->items[r]) : lbl);
                for (c = 0; c < k; c++) {
                    double v = 0;
                    nmzp_json_num(nmzp_json_at(nmzp_json_at(cm, r), c), &v);
                    printf(" %*.0f", k > 8 ? 6 : 10, v);
                }
                printf("\n");
            }
        }
    }
    reply_free(&rp);
    return 0;
}

static int r_predict(cli_state *st, int argc, char **argv) {
    nmzp_buf body;
    nmzp_jw w;
    reply info, rp;
    const char *data = NULL;
    long sample = 0;
    int i, status, seq, ce;
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    ce = nmzp_json_get_str(info.j, "loss") && strstr(nmzp_json_get_str(info.j, "loss"), "cross");
    reply_free(&info);
    if (seq) return cli_fail("predict takes numbers; for a text model use `generate` (or `trace --text`)%s", NULL);
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
    }
    if (sample > 0) {
        char ds[96];
        if (remote_data(st, data ? data : "mnist:test", 1, 0, ds, sizeof ds)) {
            nmzp_buf_free(&body);
            return 1;
        }
        nmzp_jw_kstr(&w, "dataset", ds);
        nmzp_jw_kint(&w, "sample", sample - 1); /* the program counts from 1, the protocol from 0 */
    } else {
        nmzp_jw_key(&w, "inputs");
        nmzp_jw_arr(&w);
        for (i = 1; i < argc; i++) {
            double d;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&body);
                return cli_fail("predict X1 ... Xn: '%s' is not a number (or --sample N [--data SPEC])", argv[i]);
            }
            nmzp_jw_num(&w, d);
        }
        nmzp_jw_end_arr(&w);
    }
    device_body(st, &w);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", mpath(st, "/predict"), NULL, body.data, body.len, &rp);
    nmzp_buf_free(&body);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    {
        const nmzp_json *out = nmzp_json_at(nmzp_json_get(rp.j, "outputs"), 0), *cls = nmzp_json_get(rp.j, "classes");
        const nmzp_json *tg = nmzp_json_at(nmzp_json_get(rp.j, "targets"), 0);
        size_t k, n = out ? out->n : 0, best = 0;
        int named = cls && cls->type == NMZP_JSON_ARRAY && cls->n == n;
        printf("output:");
        for (k = 0; k < n; k++) {
            double v = 0, bv = 0;
            nmzp_json_num(out->items[k], &v);
            nmzp_json_num(out->items[best], &bv);
            if (v > bv) best = k;
            if (named) printf("  %s %.4f", nmzp_json_str(cls->items[k]), v);
            else printf("  %.6g", v);
        }
        printf("\n");
        if (n > 1 && ce) {
            double bv = 0;
            nmzp_json_num(out->items[best], &bv);
            if (named) printf("predicted class: %s (%.1f%%)", nmzp_json_str(cls->items[best]), 100.0 * bv);
            else printf("predicted class: %lu (%.1f%%)", (unsigned long)best + 1, 100.0 * bv);
            if (tg && tg->n == n && named) {
                size_t t = 0;
                for (k = 1; k < n; k++) {
                    double a = 0, b = 0;
                    nmzp_json_num(tg->items[k], &a);
                    nmzp_json_num(tg->items[t], &b);
                    if (a > b) t = k;
                }
                printf("   true class: %s", nmzp_json_str(cls->items[t]));
            }
            printf("\n");
        }
        printf("(computed on %s)\n", cli_remote_where(st));
    }
    reply_free(&rp);
    return 0;
}

static int r_generate(cli_state *st, int argc, char **argv) {
    static const struct {
        const char *flag, *key;
        int kind; /* 0 string, 1 number, 2 flag */
    } map[] = {{"--prime", "prime", 0},  {"--length", "length", 1},   {"--temperature", "temperature", 1},
               {"--top-k", "top_k", 1},  {"--seed", "seed", 1},       {"--count", "count", 1},
               {"--context", "context", 1}, {"--new-only", "new_only", 2}, {"--no-cache", "no_cache", 2},
               {NULL, NULL, 0}};
    nmzp_buf body;
    nmzp_jw w;
    reply rp;
    const char *prime = "";
    int i, k, status;
    if (!need_model(st)) return 1;
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    for (i = 1; i < argc; i++) {
        for (k = 0; map[k].flag && strcmp(map[k].flag, argv[i]); k++) {
        }
        if (!strcmp(argv[i], "--data") && i + 1 < argc) {
            char ds[96];
            if (remote_data(st, argv[++i], 0, 1, ds, sizeof ds)) {
                nmzp_buf_free(&body);
                return 1;
            }
            nmzp_jw_kstr(&w, "dataset", ds);
            continue;
        }
        if (!map[k].flag) {
            nmzp_buf_free(&body);
            return cli_fail("unknown option '%s' for generate (see `help generate`)", argv[i]);
        }
        if (map[k].kind == 2) {
            nmzp_jw_kbool(&w, map[k].key, 1);
            continue;
        }
        if (i + 1 >= argc) {
            nmzp_buf_free(&body);
            return cli_fail("option %s needs a value", argv[i]);
        }
        i++;
        if (map[k].kind == 0) {
            nmzp_jw_kstr(&w, map[k].key, argv[i]);
            prime = argv[i];
        } else {
            double d;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&body);
                return cli_fail("'%s' is not a number", argv[i]);
            }
            nmzp_jw_knum(&w, map[k].key, d);
        }
    }
    device_body(st, &w);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", mpath(st, "/generate"), NULL, body.data, body.len, &rp);
    nmzp_buf_free(&body);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    (void)prime;
    {
        const char *kind = nmzp_json_get_str(rp.j, "kind");
        size_t n;
        if (kind && !strcmp(kind, "items")) {
            const nmzp_json *it = nmzp_json_get(rp.j, "items");
            for (n = 0; it && n < it->n; n++) {
                int known = 0;
                nmzp_json_get_bool(it->items[n], "known", &known);
                printf("  %2lu. %s%s\n", (unsigned long)n + 1, nmzp_json_get_str(it->items[n], "text"),
                       known ? "   (in the training data)" : "");
            }
        } else {
            const nmzp_json *tx = nmzp_json_get(rp.j, "texts");
            for (n = 0; tx && n < tx->n; n++) {
                if (tx->n > 1) printf("--- text %lu\n", (unsigned long)n + 1);
                printf("%s\n", nmzp_json_str(tx->items[n]) ? nmzp_json_str(tx->items[n]) : "");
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
    nmzp_buf body;
    nmzp_jw w;
    reply rp;
    const char *text = NULL, *data = NULL, *json = NULL;
    long sample = 0;
    int i, status, rc = 1, full = 0, targets = 0, seq;
    nmz_trace_recorder *rec = NULL;
    print_opts po;
    if (!need_model(st) || fetch(st)) return 1; /* the model is needed here to print (vocabulary, layers) */
    seq = nmz_net_is_sequence(st->net);
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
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
            nmzp_buf_free(&body);
            return cli_fail("a text model: trace --text \"some text\" (in remote mode)%s", NULL);
        }
        nmzp_jw_kstr(&w, "text", text);
    } else if (sample > 0) {
        char ds[96];
        if (remote_data(st, data ? data : "mnist:test", 1, 0, ds, sizeof ds)) {
            nmzp_buf_free(&body);
            return 1;
        }
        nmzp_jw_kstr(&w, "dataset", ds);
        nmzp_jw_kint(&w, "sample", sample - 1);
    } else {
        int stop = targets ? targets : argc;
        nmzp_jw_key(&w, "inputs");
        nmzp_jw_arr(&w);
        for (i = 1; i < stop; i++) {
            double d;
            if (cli_is_option(argv[i])) break;
            if (!cli_parse_double(argv[i], &d)) {
                nmzp_buf_free(&body);
                return cli_fail("trace X1 ... Xn --target T ...: '%s' is not a number", argv[i]);
            }
            nmzp_jw_num(&w, d);
        }
        nmzp_jw_end_arr(&w);
        nmzp_jw_key(&w, "target");
        nmzp_jw_arr(&w);
        for (i = targets + 1; targets && i < argc && !cli_is_option(argv[i]); i++) {
            double d;
            if (cli_parse_double(argv[i], &d)) nmzp_jw_num(&w, d);
            else if (nmz_net_class_count(st->net) > 0) { /* a class name: one-hot */
                int c, n = nmz_net_output_size(st->net);
                for (c = 0; c < n; c++) nmzp_jw_num(&w, nmz_net_class_name(st->net, c) && !strcmp(nmz_net_class_name(st->net, c), argv[i]));
            }
        }
        nmzp_jw_end_arr(&w);
    }
    device_body(st, &w);
    nmzp_jw_end_obj(&w);
    status = call(st, "POST", mpath(st, "/trace"), NULL, body.data, body.len, &rp);
    nmzp_buf_free(&body);
    if (status != 200) {
        rc = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    if (json) {
        FILE *f = cli_fopen(json, "wb");
        if (!f || fwrite(rp.r.body.data, 1, rp.r.body.len, f) != rp.r.body.len) {
            if (f) fclose(f);
            reply_free(&rp);
            return cli_fail("cannot write %s", json);
        }
        fclose(f);
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) {
        reply_free(&rp);
        return cli_lib_fail("trace");
    }
    {
        const char *p = rp.r.body.data;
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
        const char *dev = nmzp_http_header(&rp.r.head, "X-NeuroMZ-Device"), *trunc = nmzp_http_header(&rp.r.head, "X-Trace-Truncated");
        printf("TRACE computed on %s (device %s), printed here: every value of the forward and backward pass\n",
               cli_remote_where(st), dev ? dev : "?");
        if (trunc && atoi(trunc)) printf("(the server cut the trace at its [trace] max_events)\n");
    }
    if (seq && net_has_attention(st->net)) print_attn_trace(rec, nmz_net_vocab(st->net), &po, -1, 1, -1, NULL, st->net);
    else if (seq) print_seq_trace(rec, nmz_net_vocab(st->net), &po, 0, -1, -1, NULL);
    else print_trace_all(rec, &po, 0);
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    reply_free(&rp);
    return rc;
}

/* --------------------------------------------------------------- show */

static int show_device_remote(cli_state *st) {
    reply rp;
    const nmzp_json *b;
    size_t i;
    int status = call(st, "GET", "/v1/capabilities", NULL, NULL, 0, &rp);
    if (status != 200) {
        int r = status < 0 ? 1 : server_error(st, &rp);
        reply_free(&rp);
        return r;
    }
    printf("Device on %s: %s (the server's default; --device or `set --device` asks for another)\n",
           cli_remote_where(st), nmzp_json_get_str(rp.j, "default_device"));
    b = nmzp_json_get(rp.j, "backends");
    for (i = 0; b && i < b->n; i++) {
        const nmzp_json *x = b->items[i];
        int av = 0;
        double tot = 0, fr = 0, used = 0, lim = 0;
        nmzp_json_get_bool(x, "available", &av);
        if (!av) {
            printf("  %-6s not usable: %s\n", nmzp_json_get_str(x, "name"), nmzp_json_get_str(x, "reason"));
        } else if (nmzp_json_get_num(x, "memory_total_mb", &tot)) {
            nmzp_json_get_num(x, "memory_free_mb", &fr);
            nmzp_json_get_num(x, "memory_used_mb", &used);
            nmzp_json_get_num(x, "memory_limit_mb", &lim);
            printf("  %-6s ready: %s, compute capability %s, %.0f MiB (%.0f free; jobs hold %.1f MiB, may hold %.0f)\n",
                   nmzp_json_get_str(x, "name"), nmzp_json_get_str(x, "device"),
                   nmzp_json_get_str(x, "compute_capability") ? nmzp_json_get_str(x, "compute_capability") : "?", tot, fr,
                   used, lim);
        } else {
            printf("  %-6s ready: %s\n", nmzp_json_get_str(x, "name"), nmzp_json_get_str(x, "device"));
        }
    }
    {
        reply sv;
        if (call(st, "GET", "/v1/server", NULL, NULL, 0, &sv) == 200)
            printf("Server: %s %s, protocol %s, library %s; you are %s\n", nmzp_json_get_str(sv.j, "name"),
                   nmzp_json_get_str(sv.j, "version"), nmzp_json_get_str(sv.j, "protocol"),
                   nmzp_json_get_str(sv.j, "library"), nmzp_json_get_str(nmzp_json_get(sv.j, "user"), "name"));
        reply_free(&sv);
    }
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
