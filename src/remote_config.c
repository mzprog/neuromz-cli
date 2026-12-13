/* remote_config.c — the remote mode's client.conf (remote.c): profiles,
 * hosts, tokens, the server's state file and the password prompt. */
#include "cli.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------------------ config */

/* client.conf's cpu_kernels (top level, or the chosen profile's), "" = not set */
static char g_conf_kernels[16];
const char *cli_conf_cpu_kernels(void) { return g_conf_kernels; }
/* client.conf's gpu_driver and cudnn_path, the same way */
static char g_conf_gpu_driver[16], g_conf_cudnn_path[1024];
const char *cli_conf_gpu_driver(void) { return g_conf_gpu_driver; }
/* client.conf's compress and compress_level: top level, or the profile's */
static char g_conf_compress[8], g_conf_compress_level[8];
const char *cli_conf_compress(void) { return g_conf_compress; }
const char *cli_conf_compress_level(void) { return g_conf_compress_level; }
const char *cli_conf_cudnn_path(void) { return g_conf_cudnn_path; }
/* client.conf's cuda_module (above every profile): where the CUDA module is when it is not next to the program */
static char g_conf_cuda_module[1024];
const char *cli_conf_cuda_module(void) { return g_conf_cuda_module; }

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
 * --host and no --profile */
static int read_profile(const char *want, cli_remote *r, int *is_local, int top_only) {
    char path[1024], line[1024], section[64] = "", def[64] = "", chosen[64];
    FILE *f;
    int line_no = 0, found = 0, pass;
    config_path(path, sizeof path);
    *is_local = 1;
    if (!(f = cli_fopen(path, "rb"))) {
        if (want && !strcmp(want, "local")) return 1; /* `--profile local` needs no client.conf (2.1.0) */
        if (want && *want) {
            fprintf(stderr, "error: --profile %s: no client configuration at %s\n", want, path);
            return -1;
        }
        return 1;
    }
    { /* tokens and passwords: a client.conf others can read gives them away; said once per run */
        static int warned;
        unsigned m;
        if (!warned && cli_open_to_others(path, &m)) {
            warned = 1;
            fprintf(stderr, "warning: %s can be read by other users of this computer (mode %04o); it may hold tokens "
                    "or passwords: chmod 600 %s\n", path, m, path);
        }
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
                if (!section[0] && !strcmp(k, "cuda_module")) snprintf(g_conf_cuda_module, sizeof g_conf_cuda_module, "%s", v);
                if (!section[0] && !strcmp(k, "compress")) snprintf(g_conf_compress, sizeof g_conf_compress, "%s", v);
                if (!section[0] && !strcmp(k, "compress_level")) snprintf(g_conf_compress_level, sizeof g_conf_compress_level, "%s", v);
                continue;
            }
            if (strcmp(section, chosen)) continue;
            found = 1;
            if (!strcmp(k, "cpu_kernels")) { /* this profile's: wins over the top-level one */
                snprintf(g_conf_kernels, sizeof g_conf_kernels, "%s", v);
                continue;
            }
            if (!strcmp(k, "gpu_driver") || !strcmp(k, "cudnn_path")) { /* the same */
                if (k[0] == 'g') snprintf(g_conf_gpu_driver, sizeof g_conf_gpu_driver, "%s", v);
                else snprintf(g_conf_cudnn_path, sizeof g_conf_cudnn_path, "%s", v);
                continue;
            }
            if (!strcmp(k, "compress") || !strcmp(k, "compress_level")) { /* the same */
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
                        "error: %s:%d: a password is never kept in client.conf\nhint: password_command = (a password "
                        "manager), password_env = VARIABLE, or let the program ask\n",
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
    if (want && *want && !found && strcmp(want, "local")) { /* local: built in, a [local] of its own aside */
        fprintf(stderr, "error: --profile %s: no [%s] in %s\n", want, want, path);
        return -1;
    }
    if (found) snprintf(r->profile, sizeof r->profile, "%s", chosen);
    return found ? 0 : 1;
}

/* client.state beside client.conf: "PROFILE = PROJECT" lines (project use) */
void state_path(char *out, size_t n) {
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
    if (!(f = cli_fopen_private(path, "wb"))) { /* client.state: the user's only */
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
    /* --host without --profile: only the command line's settings, not the default profile's: its
     * token is for its own server, and errors then name no profile that was not used. The keys above every
     * profile (the CPU kernels, the GPU driver, compression) still apply. */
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

/* "server HOST:PORT (profile P)": the one provenance line of a run */
const char *cli_remote_server(const cli_state *st) {
    static char b[400];
    if (st->remote.profile[0])
        snprintf(b, sizeof b, "server %s:%d (%s)", st->remote.host, st->remote.port, st->remote.profile);
    else
        snprintf(b, sizeof b, "server %s:%d", st->remote.host, st->remote.port);
    return b;
}

/* " (on server ..., EXTRA)" after a result with --verbose, "" without (the run's => line says it) */
const char *cli_remote_on(const cli_state *st, const char *extra) {
    static char b[1200];
    if (!cli_verbose()) return "";
    snprintf(b, sizeof b, " (on %s%s%s)", cli_remote_where(st), extra && *extra ? ", " : "", extra ? extra : "");
    return b;
}

/* in messages: "server HOST:PORT"; with --verbose also the profile, the user and the project */
const char *cli_remote_where(const cli_state *st) {
    static char b[1000];
    if (!cli_verbose()) {
        snprintf(b, sizeof b, "server %s:%d", st->remote.host, st->remote.port);
        return b;
    }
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
int password_for(cli_state *st) {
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
            "error: no password for %s\nhint: password_command or password_env in the profile, the variable %s, or a "
            "terminal to be asked on\n",
            r->user, var);
    return -1;
}
