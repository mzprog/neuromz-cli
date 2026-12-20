/* remote_data.c — the remote mode's requests (remote.c): connecting,
 * calling, uploading and downloading files, and the data a command sends
 * (a local file uploaded once, named by its SHA-256). */
#include "cli.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ---------------------------------------------------------- requests */

nmzp_client *remote_client(cli_state *st) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (!c) {
        st->remote.no_login = 0;
        if (st->remote.user[0] && password_for(st)) { /* said why (no password_env, no terminal...) */
            st->remote.no_login = 1;
            return NULL;
        }
        c = calloc(1, sizeof *c);
        if (!c) return NULL;
        nmzp_client_init(c, st->remote.host, st->remote.port, st->remote.token);
        if (st->remote.user[0]) nmzp_client_login(c, st->remote.user, st->remote.password);
        snprintf(c->name, sizeof c->name, "neuromz-cli");
        snprintf(c->version, sizeof c->version, "%s", NMZ_CLI_VERSION);
        c->timeout_ms = 600000; /* inference on a big model may take a while */
        st->remote.client = c;
        /* the run's one provenance line, before the first request's result; the shell said it at its start */
        if (!st->remote.quiet && !cli_json_enabled() && !st->interactive) printf("=> %s\n", cli_remote_server(st));
        if (cli_timing_on()) { /* connect now, to time it apart (else the first request does) */
            nmzp_error e;
            int r = nmzp_client_connect(c, &e);
            cli_timing("connected to %s:%d (TCP, greeting, authentication)%s", c->host, c->port, r ? ": failed" : "");
        }
    }
    return c;
}

/* a request map being written: "op" first, then the project (where it applies) */
nmzp_mw *remote_begin(cli_state *st, req *r, const char *op) {
    snprintf(r->op, sizeof r->op, "%s", op);
    nmzp_buf_init(&r->b);
    nmzp_mw_init(&r->w, &r->b);
    nmzp_mw_map(&r->w);
    nmzp_mw_kstr(&r->w, "op", op);
    if (st->remote.project[0] && strncmp(op, "users.", 6) && strncmp(op, "tokens.", 7) && strncmp(op, "projects.", 9) &&
        strncmp(op, "settings.", 9) && strncmp(op, "server.", 7) && strcmp(op, "health"))
        nmzp_mw_kstr(&r->w, "project", st->remote.project);
    return &r->w;
}

void reply_free(reply *rp) {
    nmzp_val_free(rp->v);
    memset(rp, 0, sizeof *rp);
}

/* the datasets this run uploaded or found, and the files they came from:
 * a server's message names the dataset, the user's own file is clearer */
#define MAX_NAMES 256
static struct {
    char name[96];
    char *path;
} g_names[MAX_NAMES];
static int g_n_names;

static void remember_name(const char *name, const char *path) {
    int k;
    for (k = 0; k < g_n_names; k++)
        if (!strcmp(g_names[k].name, name)) return;
    if (g_n_names == MAX_NAMES) return;
    snprintf(g_names[g_n_names].name, sizeof g_names[0].name, "%s", name);
    if ((g_names[g_n_names].path = cli_strdup(path)) != NULL) g_n_names++;
}

const char *with_files(const char *msg, char *buf, size_t n) {
    size_t w = 0;
    const char *p = msg;
    if (!g_n_names) return msg;
    while (*p && w + 1 < n) {
        int k, hit = -1;
        size_t len = 0;
        for (k = 0; k < g_n_names; k++) {
            size_t l = strlen(g_names[k].name);
            if (l > len && !strncmp(p, g_names[k].name, l)) {
                hit = k;
                len = l;
            }
        }
        if (hit >= 0) {
            int m = snprintf(buf + w, n - w, "%s", g_names[hit].path);
            w += m > 0 ? (size_t)m : 0;
            if (w >= n) w = n - 1;
            p += len;
        } else {
            buf[w++] = *p++;
        }
    }
    buf[w] = '\0';
    return buf;
}

/* an error answer, printed with where it came from; returns 1 */
int server_error(cli_state *st, const reply *rp) {
    if (rp->status < 0 && rp->e.code <= 0 && st->remote.no_login) return 1; /* the missing password: said already */
    if (rp->status < 0 && rp->e.code <= 0) { /* no connection: the reason is in the message */
        fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), rp->e.message);
        if (strstr(rp->e.message, "lost"))
            fprintf(stderr, "  (the connection went: what the server did with the request can be asked once it is back%s)\n",
                    rp->e.job[0] ? ", `jobs show ID`" : "");
        return 1;
    }
    {
        char named[1600];
        fprintf(stderr, "error: %s: %s: %s\n", cli_remote_where(st), rp->e.name, with_files(rp->e.message, named, sizeof named));
    }
    if (rp->e.job[0]) fprintf(stderr, "  (job %s: `jobs show %s` tells what became of it)\n", rp->e.job, rp->e.job);
    if (rp->e.code == NMZP_E_CONFLICT && strstr(rp->e.message, "overwrite"))
        fprintf(stderr, "  (`new ... --overwrite` or `import ... --overwrite` replaces it, or `models delete NAME` removes "
                        "it)\n");
    if (rp->e.code == NMZP_E_UNAUTHORIZED)
        fprintf(stderr, st->remote.user[0] ? "  (the user name or the password is wrong)\n"
                                           : "  (the token is missing or wrong: `token =` in the profile, or --token)\n");
    if (rp->e.code == NMZP_E_TOO_MANY_FAILURES && rp->e.retry_after_s)
        fprintf(stderr, "  (locked after too many failed logins: try again in %ld s)\n", rp->e.retry_after_s);
    return 1;
}

/* send r (consumed) and wait for its answer */
int remote_call(cli_state *st, req *r, reply *rp) {
    nmzp_client *c = remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    if (!c) {
        nmzp_buf_free(&r->b);
        rp->status = -1;
        snprintf(rp->e.message, sizeof rp->e.message, "%s", st->remote.no_login ? "" : "out of memory");
        return -1;
    }
    cli_timing("%s: request built", r->op);
    rp->status = nmzp_call(c, &r->b, &rp->v, &rp->e);
    nmzp_buf_free(&r->b);
    cli_timing("%s: answered (round trip)", r->op);
    return rp->status;
}

int upload(cli_state *st, req *r, const void *data, size_t n, reply *rp) {
    nmzp_client *c = remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_kint(&r->w, "size", (long long)n);
    nmzp_mw_end_map(&r->w);
    cli_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_upload_mem(c, &r->b, data, n, &rp->v, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    cli_timing("%s: %.1f MiB sent, answered", r->op, (double)n / 1048576.0);
    return rp->status;
}

long file_read(void *user, void *buf, size_t max) {
    size_t k = fread(buf, 1, max, (FILE *)user);
    return k ? (long)k : (ferror((FILE *)user) ? -1 : 0);
}

int upload_file(cli_state *st, req *r, FILE *in, long long n, reply *rp) {
    nmzp_client *c = remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_kint(&r->w, "size", n);
    nmzp_mw_end_map(&r->w);
    cli_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_upload(c, &r->b, (uint64_t)n, file_read, in, &rp->v, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    cli_timing("%s: %.1f MiB sent, answered", r->op, (double)n / 1048576.0);
    return rp->status;
}

/* the bytes of a file from an offset, in the pieces the protocol asks for: no more than `left` (a file grown
 * since its size was taken is sent as it was); a read error is -1 */
typedef struct piece_rd {
    FILE *f;
    long long left;
} piece_rd;

static long piece_read(void *user, void *buf, size_t max) {
    piece_rd *p = (piece_rd *)user;
    size_t k;
    if ((long long)max > p->left) max = (size_t)p->left;
    if (max == 0) return 0;
    k = fread(buf, 1, max, p->f);
    if (k == 0) return ferror(p->f) ? -1 : 0;
    p->left -= (long long)k;
    return (long)k;
}

/* a dataset upload's request (§8.1): the file `file` of `total` bytes from `offset` on, read in pieces as it is
 * sent (never whole in memory); resumable from offset when the server can, compressed when it takes zstd and the
 * program may. Its SHA-256 goes with it, so that the server checks what it stored: a file changed since it was
 * hashed is refused, not stored under the old hash's name. */
static int upload_dataset(cli_state *st, const char *name, const char *format, const char *labels, int resume,
                          long long offset, const char *sha, const char *file, long long total, int zstd, reply *rp,
                          uint64_t *wire) {
    nmzp_client *c = remote_client(st);
    piece_rd in;
    req r;
    memset(rp, 0, sizeof *rp);
    *wire = 0;
    in.left = total - offset;
    if (!(in.f = cli_fopen(file, "rb")) || cli_fseek64(in.f, offset) != 0) { /* 2: the file, said here */
        if (in.f) fclose(in.f);
        cli_fail_file(NULL, file);
        return rp->status = 2;
    }
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", format);
    if (labels) nmzp_mw_kstr(&r.w, "labels", labels);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (resume) {
        nmzp_mw_kbool(&r.w, "resume", 1);
        nmzp_mw_kint(&r.w, "offset", offset);
    }
    nmzp_mw_kstr(&r.w, "sha256", sha);
    if (zstd) nmzp_mw_kstr(&r.w, "encoding", "zstd");
    nmzp_mw_kint(&r.w, "size", total);
    nmzp_mw_end_map(&r.w);
    cli_timing("%s: request built", r.op);
    if (!c) {
        rp->status = -1;
    } else if (zstd) {
        rp->status = nmzp_call_upload_zstd(c, &r.b, (uint64_t)(total - offset), st->remote.compress_level, piece_read, &in,
                                           &rp->v, &rp->e, wire);
    } else {
        rp->status = nmzp_call_upload(c, &r.b, (uint64_t)(total - offset), piece_read, &in, &rp->v, &rp->e);
        *wire = rp->status == 0 ? (uint64_t)(total - offset) : 0;
    }
    fclose(in.f);
    nmzp_buf_free(&r.b);
    cli_timing("%s: %.1f MiB sent%s, answered", r.op, (double)(total - offset) / 1048576.0, zstd ? " (zstd)" : "");
    return rp->status;
}

/* a download (a model file, a trace) into out; rp->v = its head */
int remote_download(cli_state *st, req *r, nmzp_buf *out, reply *rp) {
    nmzp_client *c = remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    cli_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_download(c, &r->b, &rp->v, nmzp_write_to_buf, out, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    cli_timing("%s: %.1f MiB received", r->op, (double)out->len / 1048576.0);
    return rp->status;
}

int remote_download_to(cli_state *st, req *r, nmzp_write_fn write, void *user, reply *rp) {
    nmzp_client *c = remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    rp->status = c ? nmzp_call_download(c, &r->b, &rp->v, write, user, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    return rp->status;
}

int need_model(cli_state *st) {
    if (st->remote.model[0]) return 1;
    fprintf(stderr, "error: no model selected on %s\nhint: -m FILE or `load FILE` uploads one, `load NAME` picks one there, "
                    "`new ...` creates one\n",
            cli_remote_where(st));
    return 0;
}

void random_name(char *out, size_t n, const char *prefix) {
    unsigned char r[3];
    char hex[7];
    nmzp_random(r, sizeof r);
    nmzp_hex(r, sizeof r, hex);
    snprintf(out, n, "%s-%s", prefix, hex);
}

/* a model name from a file name: its base name without .nmz, made valid */
void name_from_file(const char *file, char *out, size_t n) {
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

/* client.hashes beside client.state: "SIZE MTIME SHA256 PATH" lines, so a
 * file the server has already is not read and hashed again on every call
 * (0.3 s for 60 MB) */
static void hashes_path(char *out, size_t n) {
    char st[1100];
    size_t k;
    state_path(st, sizeof st);
    k = strlen(st);
    if (k >= 12 && !strcmp(st + k - 12, "client.state")) st[k - 12] = '\0';
    snprintf(out, n, "%sclient.hashes", st);
}

static int hash_lookup(const char *abs, long long size, long long mtime, char hex[65]) {
    char path[1200], *line;
    FILE *f;
    int found = 0;
    hashes_path(path, sizeof path);
    if (!(f = cli_fopen(path, "rb"))) return 0;
    while (!found && (line = cli_read_line(f)) != NULL) {
        long long s2, m2;
        char h[65];
        int off = 0;
        if (sscanf(line, "%lld %lld %64s %n", &s2, &m2, h, &off) == 3 && off > 0 && s2 == size && m2 == mtime &&
            !strcmp(line + off, abs) && strlen(h) == 64) {
            memcpy(hex, h, 65);
            found = 1;
        }
        free(line);
    }
    fclose(f);
    return found;
}

static void hash_store(const char *abs, long long size, long long mtime, const char *hex) {
    char path[1200], tmp[1300], *line;
    FILE *f, *g;
    int kept = 0;
    hashes_path(path, sizeof path);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    if (!(g = cli_fopen_private(tmp, "wb"))) return; /* no place to remember it: hashed again next time */
    fprintf(g, "%lld %lld %s %s\n", size, mtime, hex, abs);
    if ((f = cli_fopen(path, "rb")) != NULL) { /* the newest 500 other entries */
        while (kept < 500 && (line = cli_read_line(f)) != NULL) {
            long long s2, m2;
            char h[65];
            int off = 0;
            if (sscanf(line, "%lld %lld %64s %n", &s2, &m2, h, &off) == 3 && off > 0 && strcmp(line + off, abs)) {
                fprintf(g, "%s\n", line);
                kept++;
            }
            free(line);
        }
        fclose(f);
    }
    if (fclose(g) != 0 || cli_replace_file(tmp, path) != 0) cli_remove_file(tmp);
}

/* upload a local file as a dataset (once: named by its content); the name into out */
int need_cap(cli_state *st, const char *cap, const char *what);

/* the server refused the compressed stream itself (its window limit, or compressed uploads switched off) */
static int zstd_refused(const reply *rp) {
    return rp->status == 1 && ((!strcmp(rp->e.name, "payload_too_large") && strstr(rp->e.message, "window")) ||
                               (!strcmp(rp->e.name, "bad_request") && strstr(rp->e.message, "uncompressed")));
}

/* a file's SHA-256 (lowercase hex) through client.hashes: an unchanged file is not read again; 0 = ok */
int remote_file_sha256(const char *file, char hex[65]) {
    long long fsize = 0, mtime = 0;
    int stamped = cli_file_stamp(file, &fsize, &mtime) == 0;
    char *abs = cli_abspath(file), buf[1 << 16];
    unsigned char d[32];
    long long len = 0;
    size_t got;
    nmzp_sha256 sh;
    FILE *f;
    if (stamped && abs && hash_lookup(abs, fsize, mtime, hex)) {
        free(abs);
        cli_timing("%s: client.hashes hit (the file is not read)", file);
        return 0;
    }
    if (!(f = cli_fopen(file, "rb"))) { /* read in pieces: a model's weights may be gigabytes */
        free(abs);
        return 1;
    }
    nmzp_sha256_init(&sh);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
        nmzp_sha256_update(&sh, buf, got);
        len += (long long)got;
    }
    fclose(f);
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    cli_timing("%s: client.hashes miss, SHA-256 read in pieces (%.1f MiB)", file, (double)len / 1048576.0);
    if (stamped && abs && len == fsize) hash_store(abs, fsize, mtime, hex);
    free(abs);
    return 0;
}

/* file as a dataset, named after `as` (NULL: the file) */
static int put_dataset(cli_state *st, const char *file, const char *as, const char *format, const char *labels,
                       char *out, size_t n) {
    char hex[65], base[48];
    size_t i, w = 0;
    int zstd = 0;
    long long sent_from = 0, len = 0, mtime = 0;
    uint64_t wire = 0;
    double t0 = 0;
    const char *b = as ? as : file;
    req r;
    reply rp;
    /* float64 columns (.nmzd version 2): a server before them cannot read the file; say so before sending it */
    if (format && !strcmp(format, "nmzd") && cli_nmzd_version(file) >= 2 &&
        need_cap(st, "nmzd-f64", "a .nmzd file with float64 columns (version 2; repack it without --f64-columns)"))
        return 1;
    /* its size, then its SHA-256 read in pieces (client.hashes: an unchanged file is not read for it); the upload
     * reads it again in pieces as it sends: the file is never whole in memory */
    if (cli_file_stamp(file, &len, &mtime) != 0 || remote_file_sha256(file, hex) != 0) return cli_fail_file(NULL, file);
    for (i = 0; b[i]; i++)
        if (b[i] == '/' || b[i] == '\\') b += i + 1, i = (size_t)-1;
    for (i = 0; b[i] && w < 32; i++) {
        char c = b[i];
        base[w++] = (char)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ? c : '-');
    }
    base[w] = '\0';
    snprintf(out, n, "%s-%.10s", w && base[0] != '-' ? base : "data", hex);
    begin(&r, "datasets.describe");
    nmzp_mw_kstr(&r.w, "name", out);
    remember_name(out, as ? as : file);
    if (remote_call(st, &r, &rp) == 0 && nmzp_get_str(rp.v, "sha256") && !strcmp(nmzp_get_str(rp.v, "sha256"), hex)) {
        reply_free(&rp);
        return 0; /* the server has it already */
    }
    if (rp.status < 0) {
        server_error(st, &rp);
        reply_free(&rp);
        return 1;
    }
    reply_free(&rp);
    if (nmzp_client_has(remote_client(st), "storage")) { /* the same bytes under another name: that one */
        const nmzp_val *it;
        size_t k;
        int found = 0;
        begin(&r, "datasets.list");
        nmzp_mw_kstr(&r.w, "sha256", hex);
        if (remote_call(st, &r, &rp) == 0 && (it = nmzp_get(rp.v, "items")) != NULL)
            for (k = 0; k < it->n && !found; k++) {
                const char *nm = nmzp_get_str(it->items[k], "name"), *fm = nmzp_get_str(it->items[k], "format");
                const char *lb = nmzp_get_str(it->items[k], "labels");
                if (nm && fm && format && !strcmp(fm, format) && !(labels && *labels) == !(lb && *lb) &&
                    (!labels || !*labels || !strcmp(labels, lb))) {
                    snprintf(out, n, "%s", nm);
                    remember_name(out, as ? as : file);
                    found = 1;
                }
            }
        reply_free(&rp);
        if (found) {
            if (cli_verbose()) printf("  (%s holds this file already: no upload)\n", out);
            return 0;
        }
    }
    zstd = st->remote.compress && nmzp_client_has(remote_client(st), "upload-zstd"); /* compressed uploads */
    t0 = cli_now();
    if (nmzp_client_has(remote_client(st), "upload-resume")) { /* resumed from the server's bytes */
        static const int wait_s[] = {2, 5, 10};
        int attempt;
        for (attempt = 0;; attempt++) {
            long long offset = 0;
            begin(&r, "datasets.upload_offset");
            nmzp_mw_kstr(&r.w, "name", out);
            nmzp_mw_kint(&r.w, "size", len);
            nmzp_mw_kstr(&r.w, "sha256", hex);
            if (remote_call(st, &r, &rp) == 0) nmzp_get_int(rp.v, "offset", &offset);
            reply_free(&rp);
            if (offset < 0 || offset > len) offset = 0;
            if (offset > 0)
                printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", file,
                       offset / 1048576.0, (double)len / 1048576.0);
            cli_timing("%s: the server holds %lld bytes of it", file, offset);
            upload_dataset(st, out, format, labels, 1, offset, hex, file, len, zstd, &rp, &wire);
            sent_from = offset;
            if (zstd && zstd_refused(&rp)) { /* this server's window limit (or a switch): the same bytes, uncompressed */
                fprintf(stderr, "note: %s did not take the compressed stream (%s): sending %s uncompressed\n",
                        cli_remote_where(st), rp.e.message, file);
                reply_free(&rp);
                zstd = 0;
                continue;
            }
            if (rp.status >= 0 || attempt == 3) break;
            fprintf(stderr, "(the connection to %s was lost during the upload of %s: %s; trying again in %d s, from what the "
                            "server received)\n",
                    cli_remote_where(st), file, rp.e.message, wait_s[attempt]);
            reply_free(&rp);
            cli_sleep_ms(wait_s[attempt] * 1000);
        }
    } else {
        upload_dataset(st, out, format, labels, 0, 0, hex, file, len, zstd, &rp, &wire);
        if (zstd && zstd_refused(&rp)) {
            fprintf(stderr, "note: %s did not take the compressed stream (%s): sending %s uncompressed\n",
                    cli_remote_where(st), rp.e.message, file);
            reply_free(&rp);
            zstd = 0;
            upload_dataset(st, out, format, labels, 0, 0, hex, file, len, 0, &rp, &wire);
        }
    }
    if (rp.status != 0) {
        int rc = rp.status == 2 ? 1 : server_error(st, &rp); /* 2: the file could not be read (said) */
        if (rp.status < 0 && nmzp_client_has(remote_client(st), "upload-resume"))
            fprintf(stderr, "  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
        reply_free(&rp);
        return rc;
    }
    if (zstd && cli_verbose()) { /* what went over the wire; --verbose */
        double kib = (double)(len - sent_from) / 1024.0;
        printf("(uploaded %s, %.1f KiB, to %s as dataset %s: %.1f KiB%s sent zstd-compressed, %.0f%%, %s)\n", file,
               (double)len / 1024.0, cli_remote_where(st), out, (double)wire / 1024.0, sent_from ? " of the rest" : "",
               kib > 0 ? 100.0 * ((double)wire / 1024.0) / kib : 0.0, CLI_DUR(cli_now() - t0));
    } else if (!zstd) {
        if (cli_verbose()) printf("(uploaded %s, %.1f KiB, to %s as dataset %s)\n", file, (double)len / 1024.0, cli_remote_where(st), out);
    }
    cli_json_int("upload_bytes", len);
    cli_json_int("upload_wire_bytes", (long long)(zstd ? wire : (uint64_t)(len - sent_from)));
    reply_free(&rp);
    return 0;
}

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

/* ------------------------------------------------- an image model's CSV */

/* the server's model reads images (models.describe "image") */
static int image_model(cli_state *st) {
    reply rp;
    int yes;
    if (model_info(st, &rp)) return 0;
    yes = nmzp_get(rp.v, "image") != NULL && !nmzp_is_nil(nmzp_get(rp.v, "image"));
    reply_free(&rp);
    return yes;
}

typedef struct image_ref {
    char hex[65];
    const char *path;
    long long size;
} image_ref;

static int ref_cmp(const void *a, const void *b) { return strcmp(((const image_ref *)a)->hex, ((const image_ref *)b)->hex); }

typedef struct mem_rd {
    const char *p;
    size_t left;
} mem_rd;

static long mem_read(void *user, void *buf, size_t max) {
    mem_rd *m = user;
    if (max > m->left) max = m->left;
    memcpy(buf, m->p, max);
    m->p += max;
    m->left -= max;
    return (long)max;
}

#define IMAGES_A_CALL 1000          /* hashes in one images.missing or images.upload */
#define IMAGE_BYTES_A_CALL (32 << 20) /* the files in one images.upload */

/* images.upload of refs[0..k): their files one after another */
static int upload_images(cli_state *st, const image_ref *refs, size_t k) {
    long long total = 0;
    nmzp_buf data;
    size_t i;
    req r;
    reply rp;
    mem_rd m;
    nmzp_buf_init(&data);
    begin(&r, "images.upload");
    nmzp_mw_key(&r.w, "hashes");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < k; i++) nmzp_mw_str(&r.w, refs[i].hex);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_key(&r.w, "sizes");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < k; i++) nmzp_mw_int(&r.w, refs[i].size);
    nmzp_mw_end_arr(&r.w);
    for (i = 0; i < k; i++) total += refs[i].size;
    nmzp_mw_kint(&r.w, "size", total);
    nmzp_mw_end_map(&r.w);
    for (i = 0; i < k; i++) {
        size_t len = 0;
        char *b = cli_read_file(refs[i].path, &len);
        if (!b || len == (size_t)-1 || (long long)len != refs[i].size) {
            free(b);
            nmzp_buf_free(&data);
            nmzp_buf_free(&r.b);
            return cli_fail("%s changed while it was sent", refs[i].path);
        }
        if (nmzp_buf_add(&data, b, len)) len = (size_t)-1;
        free(b);
    }
    memset(&rp, 0, sizeof rp);
    m.p = data.data;
    m.left = data.len;
    rp.status = remote_client(st) ? nmzp_call_upload(remote_client(st), &r.b, data.len, mem_read, &m, &rp.v, &rp.e) : -1;
    nmzp_buf_free(&r.b);
    nmzp_buf_free(&data);
    if (rp.status != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        return rc;
    }
    reply_free(&rp);
    return 0;
}

/* an image model's CSV: the images it names that the server lacks go first, then the CSV, each image named by its
 * SHA-256 (sha256:HEX), as a dataset named after it */
static int put_image_csv(cli_state *st, const char *csv, char *out, size_t n) {
    char **vals = NULL, **names = NULL, path[1100], tmp[700] = "";
    image_ref *refs = NULL, *u = NULL;
    size_t nv = 0, k, nu = 0, sent = 0;
    int rc = 1;
    if (need_cap(st, "image-text", "an image model's CSV (its images)")) return 1;
    if (nmz_csv_column(csv, "image", &vals, &nv) != NMZ_OK) return cli_lib_fail("the image column");
    if (!(refs = calloc(nv ? nv : 1, sizeof *refs)) || !(u = calloc(nv ? nv : 1, sizeof *u)) ||
        !(names = calloc(nv ? nv : 1, sizeof *names))) {
        cli_fail("out of memory%s", "");
        goto done;
    }
    for (k = 0; k < nv; k++) { /* each row's file and its hash (small files: not in client.hashes) */
        size_t len = 0;
        char *b;
        if (nmz_image_path(csv, vals[k], path, sizeof path) != NMZ_OK) {
            fprintf(stderr, "error: %s, row %zu: %s\n", csv, k + 1, nmz_last_error());
            goto done;
        }
        if (!(refs[k].path = names[k] = cli_strdup(path)) || !(b = cli_read_file(path, &len))) {
            char what[1200];
            snprintf(what, sizeof what, "%s, row %zu, image '%s'", csv, k + 1, vals[k]);
            cli_fail_file(what, path);
            goto done;
        }
        nmzp_sha256_hex(b, len, refs[k].hex);
        refs[k].size = (long long)len;
        free(b);
        u[k] = refs[k];
    }
    qsort(u, nv, sizeof *u, ref_cmp); /* each image once */
    for (k = 0; k < nv; k++)
        if (!nu || strcmp(u[nu - 1].hex, u[k].hex)) u[nu++] = u[k];
    for (k = 0; k < nu; k += IMAGES_A_CALL) { /* the ones the server lacks, sent in calls of a few MiB */
        size_t i, m = nu - k < IMAGES_A_CALL ? nu - k : IMAGES_A_CALL, nm = 0;
        image_ref *miss = u + k; /* (compacted in place) */
        const nmzp_val *it;
        req r;
        reply rp;
        begin(&r, "images.missing");
        nmzp_mw_key(&r.w, "hashes");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < m; i++) nmzp_mw_str(&r.w, u[k + i].hex);
        nmzp_mw_end_arr(&r.w);
        if (remote_call(st, &r, &rp) != 0) {
            server_error(st, &rp);
            reply_free(&rp);
            goto done;
        }
        it = nmzp_get(rp.v, "missing");
        for (i = 0; i < m; i++) {
            size_t j;
            int lacks = 0;
            for (j = 0; it && j < it->n && !lacks; j++) lacks = nmzp_str(it->items[j]) && !strcmp(nmzp_str(it->items[j]), u[k + i].hex);
            if (lacks) miss[nm++] = u[k + i];
        }
        reply_free(&rp);
        for (i = 0; i < nm;) {
            size_t c = 0;
            long long bytes = 0;
            while (i + c < nm && (!c || bytes + miss[i + c].size <= IMAGE_BYTES_A_CALL)) bytes += miss[i + c++].size;
            if (upload_images(st, miss + i, c)) goto done;
            i += c;
            sent += c;
        }
    }
    if (cli_verbose() || sent) printf("(%zu image(s) of %s sent to %s, %zu there already)\n", sent, csv, cli_remote_where(st), nu - sent);
    { /* the CSV naming the images by their hashes */
        char t[600], rb_hex[9], *text = NULL;
        unsigned char rb[4];
        size_t len = 0;
        FILE *f;
        for (k = 0; k < nv; k++) { /* (names: now the values) */
            free(names[k]);
            if (!(names[k] = malloc(72))) {
                cli_fail("out of memory%s", "");
                goto done;
            }
            snprintf(names[k], 72, "sha256:%s", refs[k].hex);
        }
        if (nmz_csv_replace_column(csv, "image", (const char *const *)names, &text, &len) != NMZ_OK) {
            cli_lib_fail("the CSV");
            goto done;
        }
        if (cli_env_utf8("TEMP", t, sizeof t) && cli_env_utf8("TMPDIR", t, sizeof t)) snprintf(t, sizeof t, ".");
        nmzp_random(rb, sizeof rb);
        nmzp_hex(rb, sizeof rb, rb_hex);
        snprintf(tmp, sizeof tmp, "%s/neuromz-images-%s.csv", t, rb_hex);
        f = cli_fopen_private(tmp, "wb");
        if (!f || fwrite(text, 1, len, f) != len) {
            if (f) fclose(f);
            free(text);
            cli_fail("cannot write a temporary file for the CSV%s", "");
            goto done;
        }
        fclose(f);
        free(text);
        rc = put_dataset(st, tmp, csv, "csv", NULL, out, n);
    }
done:
    if (tmp[0]) cli_remove_file(tmp);
    for (k = 0; names && k < nv; k++) free(names[k]);
    free(names);
    free(refs);
    free(u);
    nmz_strings_free(vals, nv);
    return rc;
}

/* the server's dataset for a local data spec (the same specs as local mode) */
int remote_data(cli_state *st, const char *spec, int want_test, int kind, char *out, size_t n) {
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
            char dirb[960]; /* room for the file names after it in the 1024 of a path */
            const char *dir = cli_env_utf8("NEUROMZ_DATA", dirb, sizeof dirb) ? NULL : dirb; /* UTF-8 */
            int test = !strcmp(spec, "mnist:test") || (!strcmp(spec, "mnist") && want_test);
            if (!dir || !*dir) dir = "data";
            snprintf(img, sizeof img, "%s/%s-images-idx3-ubyte", dir, test ? "t10k" : "train");
            snprintf(lab, sizeof lab, "%s/%s-labels-idx1-ubyte", dir, test ? "t10k" : "train");
        }
        if (!cli_file_exists(img) || !cli_file_exists(lab)) {
            cli_fail_file("MNIST", cli_file_exists(img) ? lab : img);
            fprintf(stderr, "hint: " CLI_DATA_HINT("get_mnist", "data") " (~11 MB)\n");
            return 1;
        }
        if (put_dataset(st, lab, NULL, "idx-labels", NULL, labname, sizeof labname)) return 1;
        return put_dataset(st, img, NULL, "idx-images", labname, out, n);
    }
    if (!cli_file_exists(spec)) { /* a dataset already on the server, by its name (`datasets upload`) */
        req r;
        reply rp;
        int ok;
        if (!nmzp_name_valid(spec)) return cli_fail("no such file: %s", spec);
        begin(&r, "datasets.describe");
        nmzp_mw_kstr(&r.w, "name", spec);
        ok = remote_call(st, &r, &rp) == 0;
        if (rp.status < 0) {
            int rc = server_error(st, &rp);
            reply_free(&rp);
            return rc;
        }
        reply_free(&rp);
        if (!ok) return cli_fail("no such file here, and no dataset of that name on the server: %s", spec);
        snprintf(out, n, "%s", spec);
        return 0;
    }
    if ((kind & DATA_IMAGES) && cli_is_csv(spec)) return put_image_csv(st, spec, out, n);
    /* a text model's CSV is rows of input,output: a csv dataset */
    return put_dataset(st, spec, NULL, (kind & DATA_SEQUENCE) && !cli_is_csv(spec) ? "text" : cli_is_nmzd(spec) ? "nmzd" : "csv", NULL, out, n);
}

/* datasets upload: one file as a dataset, no job; format NULL = from the file; with an image model (-m NAME) a
 * CSV goes with its images, as its train would send it */
int remote_put_data(cli_state *st, const char *file, const char *format, char *out, size_t n) {
    if (!cli_file_exists(file)) return cli_fail("no such file: %s", file);
    if ((!format || !strcmp(format, "csv")) && cli_is_csv(file) && st->remote.model[0] && image_model(st))
        return put_image_csv(st, file, out, n);
    return put_dataset(st, file, NULL, format ? format : cli_is_nmzd(file) ? "nmzd" : "csv", NULL, out, n);
}

/* the server's description of the current model */
int model_info(cli_state *st, reply *rp) {
    req r;
    if (st->remote.info && !strcmp(st->remote.info_model, st->remote.model)) { /* `-m NAME` described it a moment
                                                                                  * ago, in this call: not asked again */
        memset(rp, 0, sizeof *rp);
        rp->v = (nmzp_val *)st->remote.info;
        st->remote.info = NULL;
        return 0;
    }
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (remote_call(st, &r, rp) == 0) return 0;
    server_error(st, rp);
    reply_free(rp);
    return 1;
}

int is_sequence(const reply *info) {
    int b = 0;
    nmzp_get_bool(info->v, "sequence", &b);
    return b;
}

int data_kind(const reply *info) {
    const nmzp_val *im = nmzp_get(info->v, "image");
    return (is_sequence(info) ? DATA_SEQUENCE : 0) | (im && !nmzp_is_nil(im) ? DATA_IMAGES : 0);
}

int image_output(const reply *info) { return nmzp_get(info->v, "image_output") != NULL; }

int is_diffusion(const reply *info) { return nmzp_get(info->v, "diffusion") != NULL; }

int cross_entropy(const reply *info) {
    const char *loss = nmzp_get_str(info->v, "loss");
    return loss && strstr(loss, "cross") != NULL;
}

/* the server's model for the program's own views (show, a trace's printing): its structure alone (layers,
 * parameter names and shapes, vocabulary, tokenizer, classes; no values: GPT-2 small in a few MiB instead of
 * 476), kept by version. The values a view prints come from fetch_values; what a view computes, the server
 * computes. Only `save` downloads the model itself. */
static int download_structure(cli_state *st, const char *name, nmz_net **out) {
    reply file;
    req r;
    char tmp[1100];
    FILE *f;
    nmz_net *net = NULL;
    nmzp_buf data;
    *out = NULL;
    if (fetch_caps(st) || need_cap(st, "model-structure", "a server's model shown here")) return 1;
    nmzp_buf_init(&data);
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kbool(&r.w, "parameters", 0);
    if (remote_download(st, &r, &data, &file) != 0) {
        int rc = server_error(st, &file);
        reply_free(&file);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&file);
    {
        char t[600]; /* UTF-8 (on Windows getenv gives the ANSI code page's bytes) */
        unsigned char rb[4];
        char hex[9];
        if (cli_env_utf8("TEMP", t, sizeof t) && cli_env_utf8("TMPDIR", t, sizeof t)) snprintf(t, sizeof t, ".");
        nmzp_random(rb, sizeof rb);
        nmzp_hex(rb, sizeof rb, hex);
        snprintf(tmp, sizeof tmp, "%s/neuromz-remote-%s.nmz", t, hex);
    }
    f = cli_fopen_private(tmp, "wb"); /* in the temporary folder: the user's only */
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write a temporary file for the model's structure%s", NULL);
    }
    fclose(f);
    nmzp_buf_free(&data);
    if (nmz_net_load_structure(&net, tmp) != NMZ_OK) { /* shaped, no values held: the views fetch what they print */
        cli_remove_file(tmp);
        return cli_lib_fail("the model's structure");
    }
    cli_remove_file(tmp);
    *out = net;
    return 0;
}

/* compare in remote mode: another model's structure */
int cli_remote_structure(cli_state *st, const char *name, nmz_net **out) { return download_structure(st, name, out); }

int fetch(cli_state *st) {
    reply info;
    long long v = 0;
    nmz_net *net = NULL;
    if (model_info(st, &info)) return 1;
    nmzp_get_int(info.v, "version", &v);
    reply_free(&info);
    if (st->net && st->remote.fetched == (long)v) return 0;
    if (download_structure(st, st->remote.model, &net)) return 1;
    cli_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = net;
    st->remote.fetched = (long)v;
    return 0;
}

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* the values of some parameters into the fetched structure: layers (NULL = every one), max_columns (0 =
 * every column; else the first N of each row: what `show weights` prints). The rest of a tensor is 0. */
int fetch_values(cli_state *st, const int *layers, int n_layers, int max_columns) {
    req r;
    reply rp;
    nmzp_buf data;
    const unsigned char *p, *end;
    int i, rc = 0;
    if (!st->net || !nmz_net_is_structure_only(st->net)) return 0; /* the whole model (an older server's) */
    nmzp_buf_init(&data);
    begin(&r, "models.parameters");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    if (layers) {
        nmzp_mw_key(&r.w, "layers");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < n_layers; i++) nmzp_mw_int(&r.w, layers[i]);
        nmzp_mw_end_arr(&r.w);
    }
    if (max_columns > 0) nmzp_mw_kint(&r.w, "max_columns", max_columns);
    if (remote_download(st, &r, &data, &rp) != 0) {
        rc = server_error(st, &rp);
        reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    reply_free(&rp);
    p = (const unsigned char *)data.data;
    end = p + data.len;
    while (p + 16 <= end) {
        uint32_t li = le32(p), pi = le32(p + 4), rank = le32(p + 8), d, keep;
        size_t cols, rows, rr, c;
        nmz_tensor *t;
        p += 12;
        if (rank > NMZ_MAX_RANK || p + 4 * (rank + 1) > end || (int)li >= nmz_net_layer_count(st->net) ||
            (int)pi >= nmz_layer_param_count(nmz_net_layer(st->net, (int)li)))
            break;
        t = nmz_layer_param_value(nmz_net_layer(st->net, (int)li), (int)pi);
        for (d = 0; d < rank; d++)
            if ((int)le32(p + 4 * d) != t->shape[d] || (int)rank != t->rank) t = NULL;
        p += 4 * rank;
        keep = le32(p);
        p += 4;
        if (!t) break;
        cols = rank ? (size_t)t->shape[rank - 1] : 1;
        rows = cols ? t->size / cols : 0;
        if (keep > cols || (size_t)(end - p) < rows * keep * 4) break;
        if (nmz_tensor_reshape((nmz_tensor *)t, t->rank, t->shape) != NMZ_OK) { /* a structure's tensor: allocated now */
            rc = cli_fail("out of memory%s", NULL);
            break;
        }
        memset(t->data, 0, t->size * sizeof(float));
        for (rr = 0; rr < rows; rr++)
            for (c = 0; c < keep; c++, p += 4) {
                uint32_t u = le32(p);
                memcpy(&t->data[rr * cols + c], &u, 4);
            }
    }
    if (p != end) rc = cli_fail("the server's parameters do not fit the model's structure%s", NULL);
    nmzp_buf_free(&data);
    return rc;
}

/* --json: a value of a server's answer as it is (lists, settings, progress), its keys kept */
void remote_json_val(const char *k, const nmzp_val *v) {
    size_t i;
    if (!cli_json_enabled()) return;
    if (!v || v->type == NMZP_NIL) {
        cli_json_null(k);
        return;
    }
    switch (v->type) {
    case NMZP_BOOL: cli_json_bool(k, v->b); break;
    case NMZP_INT: cli_json_int(k, v->i); break;
    case NMZP_FLOAT: cli_json_num(k, v->f); break;
    case NMZP_STR: cli_json_str(k, v->s); break;
    case NMZP_BIN: cli_json_int(k, (long long)v->len); break; /* bytes: their count */
    case NMZP_ARRAY:
        cli_json_begin_arr(k);
        for (i = 0; i < v->n; i++) remote_json_val(NULL, v->items[i]);
        cli_json_end_arr();
        break;
    case NMZP_MAP:
        cli_json_begin_obj(k);
        for (i = 0; i < v->n; i++) remote_json_val(v->items[i]->key, v->items[i]);
        cli_json_end_obj();
        break;
    default: cli_json_null(k); break;
    }
}
