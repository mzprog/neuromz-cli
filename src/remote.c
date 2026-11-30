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

/* ------------------------------------------------------------ config */

/* client.conf's cpu_kernels (top level, or the chosen profile's), "" = not set (C30) */
static char g_conf_kernels[16];
const char *cli_conf_cpu_kernels(void) { return g_conf_kernels; }
/* client.conf's gpu_driver and cudnn_path, the same way (C34) */
static char g_conf_gpu_driver[16], g_conf_cudnn_path[1024];
const char *cli_conf_gpu_driver(void) { return g_conf_gpu_driver; }
/* client.conf's compress and compress_level (C36): top level, or the profile's */
static char g_conf_compress[8], g_conf_compress_level[8];
const char *cli_conf_compress(void) { return g_conf_compress; }
const char *cli_conf_compress_level(void) { return g_conf_compress_level; }
const char *cli_conf_cudnn_path(void) { return g_conf_cudnn_path; }

static void config_path(char *out, size_t n) {
    /* UTF-8 (on Windows getenv gives the ANSI code page's bytes: a folder named in Arabic was not found) */
    if (cli_env_utf8("NEUROMZ_CLIENT_CONFIG", out, n)) cli_client_config_path(out, n); /* the platform's place */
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
/* top_only: the keys above every profile only (cpu_kernels, gpu_driver, cudnn_path, compress, compress_level), as with
 * --host and no --profile (C24, C36) */
static int read_profile(const char *want, cli_remote *r, int *is_local, int top_only) {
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
            if (top_only) break;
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
                if (!section[0] && !strcmp(k, "cpu_kernels")) snprintf(g_conf_kernels, sizeof g_conf_kernels, "%s", v);
                if (!section[0] && !strcmp(k, "gpu_driver")) snprintf(g_conf_gpu_driver, sizeof g_conf_gpu_driver, "%s", v);
                if (!section[0] && !strcmp(k, "cudnn_path")) snprintf(g_conf_cudnn_path, sizeof g_conf_cudnn_path, "%s", v);
                if (!section[0] && !strcmp(k, "compress")) snprintf(g_conf_compress, sizeof g_conf_compress, "%s", v);
                if (!section[0] && !strcmp(k, "compress_level")) snprintf(g_conf_compress_level, sizeof g_conf_compress_level, "%s", v);
                continue;
            }
            if (strcmp(section, chosen)) continue;
            found = 1;
            if (!strcmp(k, "cpu_kernels")) { /* this profile's (C30): wins over the top-level one */
                snprintf(g_conf_kernels, sizeof g_conf_kernels, "%s", v);
                continue;
            }
            if (!strcmp(k, "gpu_driver") || !strcmp(k, "cudnn_path")) { /* the same (C34) */
                if (k[0] == 'g') snprintf(g_conf_gpu_driver, sizeof g_conf_gpu_driver, "%s", v);
                else snprintf(g_conf_cudnn_path, sizeof g_conf_cudnn_path, "%s", v);
                continue;
            }
            if (!strcmp(k, "compress") || !strcmp(k, "compress_level")) { /* the same (C36) */
                if (!strcmp(k, "compress")) snprintf(g_conf_compress, sizeof g_conf_compress, "%s", v);
                else snprintf(g_conf_compress_level, sizeof g_conf_compress_level, "%s", v);
                continue;
            }
            if (!strcmp(k, "mode")) {
                if (strcmp(v, "local") && strcmp(v, "remote")) {
                    fprintf(stderr, "error: %s:%d: mode is local or remote\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                *is_local = !strcmp(v, "local");
            } else if (!strcmp(k, "host")) {
                if (nmzp_parse_hostport(v, r->host, sizeof r->host, &r->port)) {
                    fprintf(stderr, "error: %s:%d: host is HOST or HOST:PORT, not a URL (the server does not speak HTTP)\n",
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
            } else if (!strcmp(k, "user")) {
                if (!nmzp_name_valid(v)) {
                    fprintf(stderr, "error: %s:%d: user is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                snprintf(r->user, sizeof r->user, "%s", v);
            } else if (!strcmp(k, "password_env")) {
                snprintf(r->password_env, sizeof r->password_env, "%s", v);
            } else if (!strcmp(k, "password_command")) {
                snprintf(r->password_command, sizeof r->password_command, "%s", v);
            } else if (!strcmp(k, "project")) {
                if (!nmzp_name_valid(v)) {
                    fprintf(stderr, "error: %s:%d: project is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                snprintf(r->project, sizeof r->project, "%s", v);
                snprintf(r->project_from, sizeof r->project_from, "profile");
            } else if (!strcmp(k, "password")) {
                fprintf(stderr,
                        "error: %s:%d: a password is never kept in client.conf: use password_command = (a password "
                        "manager), password_env = VARIABLE, or let the program ask (README, \"Passwords\")\n",
                        path, line_no);
                fclose(f);
                return -1;
            } else if (!strcmp(k, "save")) {
                if (strcmp(v, "server") && strcmp(v, "client")) {
                    fprintf(stderr, "error: %s:%d: save is server or client\n", path, line_no);
                    fclose(f);
                    return -1;
                }
                snprintf(r->save, sizeof r->save, "%s", v);
            } else {
                fprintf(stderr,
                        "error: %s:%d: unknown key '%s' (mode, host, port, token, user, password_env, password_command, "
                        "project, save)\n",
                        path, line_no, k);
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

/* client.state beside client.conf: "PROFILE = PROJECT" lines (project use) */
static void state_path(char *out, size_t n) {
    char conf[1024];
    char *slash;
    config_path(conf, sizeof conf);
    slash = strrchr(conf, '/');
    if (!slash) slash = strrchr(conf, '\\');
    if (slash) {
        slash[1] = '\0';
        snprintf(out, n, "%sclient.state", conf);
    } else {
        snprintf(out, n, "client.state");
    }
}

static int state_project(const char *profile, char *out, size_t n) {
    char path[1100], line[256];
    FILE *f;
    int found = 0;
    state_path(path, sizeof path);
    if (!(f = cli_fopen(path, "rb"))) return 0;
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '='), *k, *v;
        if (!eq) continue;
        *eq = '\0';
        k = trim(line);
        v = trim(eq + 1);
        if (!strcmp(k, profile[0] ? profile : "-") && nmzp_name_valid(v)) {
            snprintf(out, n, "%s", v);
            found = 1;
        }
    }
    fclose(f);
    return found;
}

int remote_remember_project(cli_state *st, const char *project) {
    char path[1100], line[256], *text = NULL;
    size_t used = 0, cap = 0;
    FILE *f;
    const char *key = st->remote.profile[0] ? st->remote.profile : "-";
    state_path(path, sizeof path);
    if ((f = cli_fopen(path, "rb")) != NULL) { /* every other profile's line stays */
        while (fgets(line, sizeof line, f)) {
            char copy[256], *eq;
            size_t l = strlen(line);
            snprintf(copy, sizeof copy, "%s", line);
            if ((eq = strchr(copy, '=')) != NULL) {
                *eq = '\0';
                if (!strcmp(trim(copy), key)) continue;
            }
            if (used + l + 1 > cap) {
                char *nt = realloc(text, cap = (used + l + 1) * 2);
                if (!nt) break;
                text = nt;
            }
            memcpy(text + used, line, l);
            used += l;
        }
        fclose(f);
    }
    if (!(f = cli_fopen(path, "wb"))) {
        free(text);
        fprintf(stderr, "error: cannot write %s\n", path);
        return -1;
    }
    if (used) fwrite(text, 1, used, f);
    if (project && *project) fprintf(f, "%s = %s\n", key, project);
    free(text);
    return fclose(f) ? -1 : 0;
}

int cli_remote_setup(cli_state *st, const char *profile, const char *host, const char *token, const char *user,
                     const char *project) {
    cli_remote *r = &st->remote;
    int local = 1, rc;
    memset(r, 0, sizeof *r);
    r->port = NMZP_DEFAULT_PORT;
    /* --host without --profile: only the command line's settings, not the default profile's (C24): its
     * token is for its own server, and errors then name no profile that was not used. The keys above every
     * profile (the CPU kernels, the GPU driver, compression) still apply (C36). */
    if ((rc = read_profile(host && !profile ? NULL : profile, r, &local, host && !profile)) < 0) return 1;
    if (user) {
        if (!nmzp_name_valid(user)) {
            fprintf(stderr, "error: --user takes a user name, got '%s'\n", user);
            return 1;
        }
        snprintf(r->user, sizeof r->user, "%s", user);
        r->token[0] = '\0'; /* --user: a password login, whatever the profile's token */
    }
    if (token) r->user[0] = '\0';
    { /* the project: --project, NEUROMZ_PROJECT, `project use`, the profile's */
        const char *envp = getenv("NEUROMZ_PROJECT");
        char remembered[65];
        if (project) {
            snprintf(r->project, sizeof r->project, "%s", project);
            snprintf(r->project_from, sizeof r->project_from, "--project");
        } else if (envp && *envp) {
            snprintf(r->project, sizeof r->project, "%s", envp);
            snprintf(r->project_from, sizeof r->project_from, "NEUROMZ_PROJECT");
        } else if (state_project(r->profile, remembered, sizeof remembered)) {
            snprintf(r->project, sizeof r->project, "%s", remembered);
            snprintf(r->project_from, sizeof r->project_from, "project use");
        }
        if (r->project[0] && !nmzp_name_valid(r->project)) {
            fprintf(stderr, "error: the project '%s' (%s) is not a valid name\n", r->project, r->project_from);
            return 1;
        }
    }
    if (host) {
        if (nmzp_parse_hostport(host, r->host, sizeof r->host, &r->port)) {
            fprintf(stderr, "error: --host takes HOST or HOST:PORT (not a URL), got '%s'\n", host);
            return 1;
        }
        local = 0;
    }
    if (token) snprintf(r->token, sizeof r->token, "%s", token);
    if (local && user) local = 0; /* --user without a host: the profile's server */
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
    nmzp_val_free((nmzp_val *)st->remote.info);
    st->remote.info = NULL;
}

const char *cli_remote_where(const cli_state *st) {
    static char b[1000];
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    char who[160] = "", proj[120] = "";
    if (c && c->connected && c->user[0]) snprintf(who, sizeof who, ", user %s", c->user);
    else if (st->remote.user[0]) snprintf(who, sizeof who, ", user %s", st->remote.user);
    if (st->remote.project[0]) snprintf(proj, sizeof proj, ", project %s", st->remote.project);
    else if (c && c->connected && c->default_project[0]) snprintf(proj, sizeof proj, ", project %s", c->default_project);
    if (st->remote.profile[0])
        snprintf(b, sizeof b, "server %s:%d (profile %s)%s%s", st->remote.host, st->remote.port, st->remote.profile, who, proj);
    else
        snprintf(b, sizeof b, "server %s:%d%s%s", st->remote.host, st->remote.port, who, proj);
    return b;
}

const char *remote_project(const cli_state *st) {
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    if (st->remote.project[0]) return st->remote.project;
    if (c && c->default_project[0]) return c->default_project;
    return "(the user's default)";
}

/* the password of a password login: password_command, the variable, or a prompt; 0 = got it */
static int password_for(cli_state *st) {
    cli_remote *r = &st->remote;
    const char *var = r->password_env[0] ? r->password_env : "NEUROMZ_PASSWORD";
    if (r->password[0]) return 0;
    if (r->password_command[0]) {
        if (cli_command_line(r->password_command, r->password, sizeof r->password) || !r->password[0]) {
            fprintf(stderr, "error: password_command (%s) failed or printed nothing\n", r->password_command);
            return -1;
        }
        return 0;
    }
    if (!cli_env_utf8(var, r->password, sizeof r->password)) return 0;
    if (cli_stdin_is_tty()) {
        char prompt[400];
        snprintf(prompt, sizeof prompt, "password for %s on %s:%d: ", r->user, r->host, r->port);
        if (!cli_read_password(prompt, r->password, sizeof r->password) && r->password[0]) return 0;
    }
    fprintf(stderr,
            "error: no password for %s: set password_command or password_env in the profile, the variable %s, or run "
            "on a terminal to be asked\n",
            r->user, var);
    return -1;
}

/* ---------------------------------------------------------- requests */

nmzp_client *remote_client(cli_state *st) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (!c) {
        if (st->remote.user[0] && password_for(st)) return NULL;
        c = calloc(1, sizeof *c);
        if (!c) return NULL;
        nmzp_client_init(c, st->remote.host, st->remote.port, st->remote.token);
        if (st->remote.user[0]) nmzp_client_login(c, st->remote.user, st->remote.password);
        snprintf(c->name, sizeof c->name, "neuromz-cli");
        snprintf(c->version, sizeof c->version, "%s", NMZ_CLI_VERSION);
        c->timeout_ms = 600000; /* inference on a big model may take a while */
        st->remote.client = c;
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
#define begin(r, op) remote_begin(st, (r), (op))

void reply_free(reply *rp) {
    nmzp_val_free(rp->v);
    memset(rp, 0, sizeof *rp);
}

/* the datasets this run uploaded or found, and the files they came from:
 * a server's message names the dataset, the user's own file is clearer (C15) */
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

static const char *with_files(const char *msg, char *buf, size_t n) {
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
        fprintf(stderr, "  (`new ... --overwrite` replaces it, or `models delete NAME` removes it)\n");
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
        snprintf(rp->e.message, sizeof rp->e.message, "out of memory");
        return -1;
    }
    cli_timing("%s: request built", r->op);
    rp->status = nmzp_call(c, &r->b, &rp->v, &rp->e);
    nmzp_buf_free(&r->b);
    cli_timing("%s: answered (round trip)", r->op);
    return rp->status;
}

static int upload(cli_state *st, req *r, const void *data, size_t n, reply *rp) {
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

/* a dataset upload's request (§8.1): resumable from offset when the server can (P67), compressed when it takes
 * zstd and the program may (C36, P77); the stream is data[offset .. total) */
typedef struct memrd {
    const char *p;
    size_t left;
} memrd;

static long memrd_read(void *user, void *buf, size_t max) {
    memrd *m = (memrd *)user;
    size_t k = m->left < max ? m->left : max;
    memcpy(buf, m->p, k);
    m->p += k;
    m->left -= k;
    return (long)k;
}

static int upload_dataset(cli_state *st, const char *name, const char *format, const char *labels, int resume,
                          long long offset, const char *sha, const char *data, size_t total, int zstd, reply *rp,
                          uint64_t *wire) {
    nmzp_client *c = remote_client(st);
    req r;
    memset(rp, 0, sizeof *rp);
    *wire = 0;
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", format);
    if (labels) nmzp_mw_kstr(&r.w, "labels", labels);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (resume) {
        nmzp_mw_kbool(&r.w, "resume", 1);
        nmzp_mw_kint(&r.w, "offset", offset);
    }
    if (resume || zstd) nmzp_mw_kstr(&r.w, "sha256", sha); /* compressed: the server checks what it decoded */
    if (zstd) nmzp_mw_kstr(&r.w, "encoding", "zstd");
    nmzp_mw_kint(&r.w, "size", (long long)total);
    nmzp_mw_end_map(&r.w);
    cli_timing("%s: request built", r.op);
    if (!c) {
        rp->status = -1;
    } else if (zstd) {
        memrd m;
        m.p = data + offset;
        m.left = total - (size_t)offset;
        rp->status = nmzp_call_upload_zstd(c, &r.b, (uint64_t)(total - (size_t)offset), st->remote.compress_level, memrd_read,
                                           &m, &rp->v, &rp->e, wire);
    } else {
        rp->status = nmzp_call_upload_mem(c, &r.b, data + offset, total - (size_t)offset, &rp->v, &rp->e);
        *wire = rp->status == 0 ? (uint64_t)(total - (size_t)offset) : 0;
    }
    nmzp_buf_free(&r.b);
    cli_timing("%s: %.1f MiB sent%s, answered", r.op, (double)(total - (size_t)offset) / 1048576.0,
               zstd ? " (zstd)" : "");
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

/* client.hashes beside client.state: "SIZE MTIME SHA256 PATH" lines, so a
 * file the server has already is not read and hashed again on every call
 * (DESIGN C17: 0.3 s for 60 MB) */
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
    if (!(g = cli_fopen(tmp, "wb"))) return; /* no place to remember it: hashed again next time */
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
static int need_cap(cli_state *st, const char *cap, const char *what);

/* the server refused the compressed stream itself (its window limit, or compressed uploads switched off) */
static int zstd_refused(const reply *rp) {
    return rp->status == 1 && ((!strcmp(rp->e.name, "payload_too_large") && strstr(rp->e.message, "window")) ||
                               (!strcmp(rp->e.name, "bad_request") && strstr(rp->e.message, "uncompressed")));
}

static int put_dataset(cli_state *st, const char *file, const char *format, const char *labels, char *out, size_t n) {
    char hex[65], base[48], *abs;
    size_t len = 0, i, w = 0;
    int zstd = 0;
    long long sent_from = 0;
    uint64_t wire = 0;
    double t0 = 0;
    char *data = NULL;
    const char *b = file;
    long long fsize = 0, mtime = 0;
    int stamped = cli_file_stamp(file, &fsize, &mtime) == 0, known;
    req r;
    reply rp;
    /* float64 columns (.nmzd version 2, C35): a server before them cannot read the file; say so before sending it */
    if (format && !strcmp(format, "nmzd") && cli_nmzd_version(file) >= 2 &&
        need_cap(st, "nmzd-f64", "a .nmzd file with float64 columns (version 2; repack it without --f64-columns)"))
        return 1;
    abs = cli_abspath(file);
    cli_timing("%s: size and time read", file);
    known = stamped && abs && hash_lookup(abs, fsize, mtime, hex);
    cli_timing("%s: client.hashes %s", file, known ? "hit (the file is not read)" : "miss");
    if (!known) {
        if (!(data = read_all(file, &len))) {
            free(abs);
            return fprintf(stderr, "error: cannot read %s\n", file), 1;
        }
        cli_timing("%s: read (%.1f MiB)", file, (double)len / 1048576.0);
        nmzp_sha256_hex(data, len, hex);
        cli_timing("%s: SHA-256", file);
        if (stamped && abs && (long long)len == fsize) hash_store(abs, fsize, mtime, hex);
        cli_timing("%s: client.hashes written", file);
    }
    free(abs);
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
    remember_name(out, file);
    if (remote_call(st, &r, &rp) == 0 && nmzp_get_str(rp.v, "sha256") && !strcmp(nmzp_get_str(rp.v, "sha256"), hex)) {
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
    if (!data && !(data = read_all(file, &len))) return fprintf(stderr, "error: cannot read %s\n", file), 1;
    zstd = st->remote.compress && nmzp_client_has(remote_client(st), "upload-zstd"); /* C36, P77 */
    t0 = cli_now();
    if (nmzp_client_has(remote_client(st), "upload-resume")) { /* resumed from the server's bytes (C25, P67) */
        static const int wait_s[] = {2, 5, 10};
        int attempt;
        for (attempt = 0;; attempt++) {
            long long offset = 0;
            begin(&r, "datasets.upload_offset");
            nmzp_mw_kstr(&r.w, "name", out);
            nmzp_mw_kint(&r.w, "size", (long long)len);
            nmzp_mw_kstr(&r.w, "sha256", hex);
            if (remote_call(st, &r, &rp) == 0) nmzp_get_int(rp.v, "offset", &offset);
            reply_free(&rp);
            if (offset < 0 || offset > (long long)len) offset = 0;
            if (offset > 0)
                printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", file,
                       offset / 1048576.0, len / 1048576.0);
            cli_timing("%s: the server holds %lld bytes of it", file, offset);
            upload_dataset(st, out, format, labels, 1, offset, hex, data, len, zstd, &rp, &wire);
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
        upload_dataset(st, out, format, labels, 0, 0, hex, data, len, zstd, &rp, &wire);
        if (zstd && zstd_refused(&rp)) {
            fprintf(stderr, "note: %s did not take the compressed stream (%s): sending %s uncompressed\n",
                    cli_remote_where(st), rp.e.message, file);
            reply_free(&rp);
            zstd = 0;
            upload_dataset(st, out, format, labels, 0, 0, hex, data, len, 0, &rp, &wire);
        }
    }
    free(data);
    if (rp.status != 0) {
        int rc = server_error(st, &rp);
        if (rp.status < 0 && nmzp_client_has(remote_client(st), "upload-resume"))
            fprintf(stderr, "  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
        reply_free(&rp);
        return rc;
    }
    if (zstd) { /* what went over the wire (C36) */
        double kib = (double)(len - (size_t)sent_from) / 1024.0;
        printf("(uploaded %s, %.1f KiB, to %s as dataset %s: %.1f KiB%s sent zstd-compressed, %.0f%%, %.1fs)\n", file,
               len / 1024.0, cli_remote_where(st), out, (double)wire / 1024.0, sent_from ? " of the rest" : "",
               kib > 0 ? 100.0 * ((double)wire / 1024.0) / kib : 0.0, cli_now() - t0);
    } else {
        printf("(uploaded %s, %.1f KiB, to %s as dataset %s)\n", file, len / 1024.0, cli_remote_where(st), out);
    }
    cli_json_int("upload_bytes", (long long)len);
    cli_json_int("upload_wire_bytes", (long long)(zstd ? wire : (uint64_t)(len - (size_t)sent_from)));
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
            char dirb[960]; /* room for the file names after it in the 1024 of a path */
            const char *dir = cli_env_utf8("NEUROMZ_DATA", dirb, sizeof dirb) ? NULL : dirb; /* UTF-8 */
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
    if (!cli_file_exists(spec)) { /* a dataset already on the server, by its name (`datasets upload`, C29) */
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
    return put_dataset(st, spec, sequence ? "text" : cli_is_nmzd(spec) ? "nmzd" : "csv", NULL, out, n);
}

/* datasets upload: one file as a dataset, no job (C29); format NULL = from the file */
int remote_put_data(cli_state *st, const char *file, const char *format, char *out, size_t n) {
    if (!cli_file_exists(file)) return cli_fail("no such file: %s", file);
    return put_dataset(st, file, format ? format : cli_is_nmzd(file) ? "nmzd" : "csv", NULL, out, n);
}

/* the server's description of the current model */
static int model_info(cli_state *st, reply *rp) {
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
    f = cli_fopen(tmp, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return cli_fail("cannot write a temporary file for the downloaded model%s", NULL);
    }
    fclose(f);
    nmzp_buf_free(&data);
    if (nmz_net_load(&net, tmp) != NMZ_OK) {
        cli_remove_file(tmp);
        return cli_lib_fail("the downloaded model");
    }
    cli_remove_file(tmp);
    cli_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = net;
    st->remote.fetched = (long)v;
    return 0;
}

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

static void device_arg(cli_state *st, nmzp_mw *w) {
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

typedef struct follow {
    int ce, has_val, ended, every, max_epochs, quiet, ran, held; /* held: it waited for room in the queue (S46) */
    double t0;
    /* the end: the final job object's parts */
    char state[16], out[80], err_name[40], err_msg[700];
    long long epochs, best;
    double loss, acc, vloss, peak, target, setup;
    int converged, early, has_early, detached;
    char type[16], model[80], dataset[80];
    nmzp_buf result; /* the end's "result", encoded (predict and importance jobs) */
} follow;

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
static int fetch_caps(cli_state *st) {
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
static int need_cap(cli_state *st, const char *cap, const char *what) {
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
static void put_selection(nmzp_mw *w, const cli_data_opts *d) {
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
    nmzp_mw_end_map(w);
}

static int selection_caps(cli_state *st, const cli_data_opts *d) {
    if ((d->inputs || d->targets) && need_cap(st, "data-columns", "--inputs/--targets")) return 1;
    if (d->windowed && need_cap(st, "data-windows", "--window")) return 1;
    if (d->windowed && (d->win.has_range || d->win.scale_only || d->win.target_modes || d->win.rows) &&
        need_cap(st, "data-windows-2", "--window-scale minmax:LO,HI, --scale-only, a --scale-targets mode per target or --window-rows"))
        return 1;
    return 0;
}

static void keep_alive_arg(cli_state *st, nmzp_mw *w) {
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
    printf("Job %s (%s) is %s on %s%s%s%s; detached: `jobs wait %s` follows it to the end%s\n", jid, what, state,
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
static int predict_job(cli_state *st, const char *ds, const cli_data_opts *d, int with_targets, long limit,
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
    if (s.peak > 0) printf("  GPU memory: %.*f MiB at most (on the server)\n", s.peak < 10 ? 1 : 0, s.peak);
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

/* ------------------------------------------------ test, predict, generate */

static int r_test(cli_state *st, int argc, char **argv) {
    const char *spec = NULL, *out_path = NULL;
    long limit = 0;
    int i, header = -1, seq;
    char ds[96];
    req r;
    reply info, rp;
    cli_data_opts d;
    cli_data_defaults(&d);
    if (!need_model(st) || model_info(st, &info)) return 1;
    seq = is_sequence(&info);
    reply_free(&info);
    for (i = 1; i < argc; i++) {
        int dr = cli_is_option(argv[i]) ? cli_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) return 1;
        if (dr) continue;
        if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) header = !strcmp(argv[i], "--header");
        else if (cli_is_option(argv[i])) return cli_fail("unknown option '%s' for test", argv[i]);
        else spec = argv[i];
    }
    d.header = header;
    if (!spec) return cli_fail("usage: test DATA [--limit N] [--out FILE.csv]%s", NULL);
    if (selection_caps(st, &d) || remote_data(st, spec, 1, seq, ds, sizeof ds)) return 1;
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
        printf("Tested on %s: %lld samples (on %s, a predict job)\n  loss %.6g   ", spec, rows, cli_remote_where(st), loss);
        cli_print_acc(acc);
        printf("\n");
        if (strcmp(out_path, "-")) printf("  per-row predictions and targets: %s (%lld rows)\n", out_path, rows);
        cli_json_int("samples", rows);
        cli_json_num("loss", loss);
        cli_json_num("accuracy", acc);
        cli_json_str("out", out_path);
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
        printf("Tested on %s: %lld samples (on %s, device %s)\n  loss %.6g   ", spec, n, cli_remote_where(st),
               dev ? dev : "?", loss);
        cli_json_int("samples", n);
        cli_json_num("loss", loss);
        cli_json_num("accuracy", acc);
        if (nmzp_get_num(rp.v, "perplexity", &ppl)) {
            printf("perplexity %.3f (per character)   ", ppl);
            cli_json_num("perplexity", ppl);
        }
        cli_print_acc(acc);
        printf("\n");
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
 * max_frame, and their answers in its max_frame_out (C23, PROTOCOL §12.5) */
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
        if (p < 1) {
            cli_fail("one row of the model's inputs does not fit the server's max_frame: use predict --data FILE (a job)%s", NULL);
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
    if (!st->remote.quiet && !st->remote.shown_where)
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
    if (argc == 3 && !strcmp(argv[1], "--rows")) return r_predict_rows(st, argv[2], ce);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atol(argv[++i]);
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
    }
    if (sample <= 0) {
        int batch = 0;
        for (i = 1; i < argc; i++) batch |= !strcmp(argv[i], "--data") || !strcmp(argv[i], "--out");
        if (batch) { /* every row of a file: a predict job, the rows downloaded (DESIGN C15) */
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
                if (out_path)
                    printf("Predicted %lld rows of %s into %s (%.2fs, %.0f rows/s, on %s)\n", rows, data, out_path, dt,
                           dt > 0 ? (double)rows / dt : 0.0, cli_remote_where(st));
                cli_json_int("rows", rows);
                cli_json_str("out", out_path ? out_path : "-");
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
            else printf("  %s", cli_fmt_output(y[k])); /* as locally (C13) */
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
        if (!st->remote.quiet && !st->remote.shown_where) /* once a session, none with --quiet (C22) */
            printf("(computed on %s)\n", cli_remote_where(st));
        st->remote.shown_where = 1;
        free(y);
        free(t);
    }
    reply_free(&rp);
    return 0;
}

/* a streamed generation's text (C37): printed as it comes */
static int r_piece(void *user, const void *p, size_t n) {
    (void)user;
    fwrite(p, 1, n, stdout);
    fflush(stdout);
    return 0;
}

/* where the server's net came from (its model cache, S55; C38): "" from an older server */
static void model_source(const nmzp_val *v, char *out, size_t n) {
    const char *mc = nmzp_get_str(v, "model_cache");
    double s = 0;
    out[0] = '\0';
    if (!mc) return;
    nmzp_get_num(v, "load_s", &s);
    if (!strcmp(mc, "hit")) snprintf(out, n, "; the model was in the server's memory");
    else snprintf(out, n, "; the model was read from its file in %.1f s", s);
    cli_timing("model: %s (%.3f s)", !strcmp(mc, "hit") ? "from the server's model cache" : "read from its file", s);
}

static int r_generate(cli_state *st, int argc, char **argv) {
    static const struct {
        const char *flag, *key;
        int kind; /* 0 string, 1 number (int), 2 flag, 3 number (float) */
    } map[] = {{"--prime", "prime", 0},  {"--length", "length", 1},   {"--temperature", "temperature", 3},
               {"--top-k", "top_k", 1},  {"--seed", "seed", 1},       {"--count", "count", 1},
               {"--context", "context", 1}, {"--new-only", "new_only", 2}, {"--no-cache", "no_cache", 2},
               {"--top-p", "top_p", 3}, {"--repetition-penalty", "repetition_penalty", 3}, {"--end", "end", 2},
               {NULL, NULL, 0}};
    req r;
    reply rp;
    int i, k, continuation = 0, n_stops = 0, count = 0, newer = 0, stream;
    char *stops[16], *prime_buf = NULL, how[96] = "";
    const char *prime = NULL;
    if (!need_model(st)) return 1;
    for (i = 1; i < argc; i++) { /* first: what the request needs from the server */
        if (!strcmp(argv[i], "--top-p") || !strcmp(argv[i], "--repetition-penalty") || !strcmp(argv[i], "--stop") ||
            !strcmp(argv[i], "--end"))
            newer = 1;
        if (!strcmp(argv[i], "--count") && i + 1 < argc) count = atoi(argv[i + 1]);
    }
    if (newer && need_cap(st, "generate-2", "top-p, several stops, the repetition penalty or --end (generate)")) return 1;
    stream = nmzp_client_has(remote_client(st), "generate-stream") && count <= 1 && !cli_json_enabled();
again:
    begin(&r, stream ? "models.generate_stream" : "models.generate");
    nmzp_mw_kstr(&r.w, "name", st->remote.model);
    n_stops = 0;
    for (i = 1; i < argc; i++) {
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
        if ((!strcmp(argv[i], "--stop") || !strcmp(argv[i], "--prime-file")) && i + 1 < argc) {
            if (argv[i][2] == 's') { /* repeatable, \n escapes (C37) */
                size_t j, q = 0, len = strlen(argv[i + 1]);
                char *t = malloc(len + 1);
                if (!t || n_stops == 16) {
                    free(t);
                    nmzp_buf_free(&r.b);
                    cli_fail("at most 16 --stop texts%s", "");
                    goto fail;
                }
                for (j = 0; j < len; j++) {
                    if (argv[i + 1][j] == '\\' && argv[i + 1][j + 1] == 'n') {
                        t[q++] = '\n';
                        j++;
                    } else {
                        t[q++] = argv[i + 1][j];
                    }
                }
                t[q] = '\0';
                stops[n_stops++] = t;
            } else {
                size_t len = 0;
                free(prime_buf);
                if (!(prime_buf = cli_read_file(argv[i + 1], &len))) {
                    nmzp_buf_free(&r.b);
                    cli_fail("--prime-file: cannot read '%s'", argv[i + 1]);
                    goto fail;
                }
                prime = prime_buf;
                nmzp_mw_kstr(&r.w, "prime", prime_buf);
            }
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
            if (!strcmp(map[k].key, "prime")) prime = argv[i];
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
    if (n_stops) {
        nmzp_mw_key(&r.w, "stop");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_stops; k++) nmzp_mw_str(&r.w, stops[k]);
        nmzp_mw_end_arr(&r.w);
    }
    device_arg(st, &r.w);
    if (stream) { /* the text as the server produces it (P78), as a download's DATA frames */
        nmzp_client *c = remote_client(st);
        nmzp_val *head = NULL;
        nmzp_error e;
        int rc2;
        nmzp_mw_end_map(&r.w);
        if (!continuation && prime) fputs(prime, stdout);
        fflush(stdout);
        memset(&rp, 0, sizeof rp);
        memset(&e, 0, sizeof e); /* no client: e is what rp.e reports below (as remote_call) */
        if (!c) snprintf(e.message, sizeof e.message, "out of memory");
        rc2 = c ? nmzp_call_download(c, &r.b, &head, r_piece, NULL, &e) : -1;
        nmzp_buf_free(&r.b);
        model_source(head, how, sizeof how);
        nmzp_val_free(head);
        if (rc2 == 1 && strstr(e.message, "not a model of items")) { /* an items model: the answer whole */
            stream = 0;
            for (k = 0; k < n_stops; k++) free(stops[k]);
            goto again;
        }
        printf("\n");
        if (rc2 != 0) {
            rp.status = rc2;
            rp.e = e;
            k = server_error(st, &rp);
            goto done_rc;
        }
        if (!st->remote.quiet) printf("(generated on %s%s)\n", cli_remote_where(st), how);
        k = 0;
        goto done_rc;
    }
    if (remote_call(st, &r, &rp) != 0) {
        int rc = server_error(st, &rp);
        reply_free(&rp);
        k = rc;
        goto done_rc;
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
            size_t skip = continuation && prime ? strlen(prime) : 0;
            for (n = 0; tx && n < tx->n; n++) {
                const char *t = nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "";
                if (tx->n > 1) printf("--- text %lu\n", (unsigned long)n + 1);
                printf("%s\n", strlen(t) >= skip ? t + skip : t);
            }
        }
        model_source(rp.v, how, sizeof how);
        printf("(generated on %s%s)\n", cli_remote_where(st), how);
    }
    reply_free(&rp);
    k = 0;
done_rc:
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return k;
fail:
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return 1;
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
            if (h && h->type == NMZP_MAP) {
                nmzp_get_bool(h, "released", &rel);
                nmzp_get_int(h, "in_use", &inuse);
                nmzp_get_int(h, "idle_release_minutes", &mins);
                nmzp_get_num(h, "released_mb_total", &total);
                if (rel)
                    printf("         holding: nothing (released after %lld idle minutes; the next GPU job starts it again)\n",
                           mins);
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
            printf("%lld rows predicted; `jobs output %s --out FILE.csv` fetches them", rows, ids[k]);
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
        !strcmp(c, "set") || !strcmp(c, "chat") || !strcmp(c, "import-gpt2")) {
        fprintf(stderr, "error: `%s` runs locally only (this is %s): `save FILE`, then use it with --profile local "
                        "(or a profile with mode = local)\n",
                c, cli_remote_where(st));
        return 1;
    }
    *handled = 0; /* help, quit, exit */
    return 0;
}
