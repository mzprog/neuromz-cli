/* cmd_server.c — the commands that only a server has (DESIGN C9–C11):
 *
 *   user create NAME [--admin] [--password-stdin] | list | show [NAME] | delete NAME | passwd [NAME]
 *   grant USER reader|trainer|owner [--project P]      revoke USER [--project P]
 *   project create NAME [--owner U] | list | show [NAME] | delete NAME [--force] | use NAME|-
 *   quota show | set MB|unlimited|inherit                 [--user U | --project P]
 *   retention show | set datasets|models|client-models POLICY|inherit   [--user U | --project P]
 *   settings show [--system] | set KEY VALUE|inherit     [--user U | --project P]
 *   token create NAME [--scope read|train|admin] [--expires-hours H] [--user U] | list [--user U|--all] | delete NAME
 *   jobs list [--state S] [--batch B] [--all-projects] [--limit N] | show ID | cancel ID | retry ID
 *   datasets list | delete NAME          models list | delete NAME
 *   show server                          show progress-status [--limit N]
 *
 * Every command says which server, user and project it acted on. A
 * password is never sent: `user create` and `user passwd` compute the
 * verifier (salt, PBKDF2, StoredKey, ServerKey) here, and `token create`
 * draws the token here and sends its SHA-256 (PROTOCOL §6.2, §12.7). */
#include <stdlib.h>
#include <string.h>

#include "remote.h"

#define begin(r, op) remote_begin(st, (r), (op))

/* ------------------------------------------------------------ helpers */

/* --project P / --user U / --system / ... : the value after flag, removed from argv; NULL if absent */
static const char *take(int *argc, char **argv, const char *flag, int has_value) {
    int i;
    for (i = 1; i < *argc; i++)
        if (!strcmp(argv[i], flag) && (!has_value || i + 1 < *argc)) {
            const char *v = has_value ? argv[i + 1] : argv[i];
            int k, drop = has_value ? 2 : 1;
            for (k = i; k + drop < *argc; k++) argv[k] = argv[k + drop];
            *argc -= drop;
            return v;
        }
    return NULL;
}

static int fail_reply(cli_state *st, reply *rp) {
    int rc = server_error(st, rp);
    reply_free(rp);
    return rc;
}

static const char *str_or(const nmzp_val *m, const char *k, const char *def) {
    const char *s = nmzp_get_str(m, k);
    return s ? s : def;
}

static long long int_or(const nmzp_val *m, const char *k, long long def) {
    long long v;
    return nmzp_get_int(m, k, &v) ? v : def;
}

static void fmt_time(long long t, char *out, size_t n) {
    char iso[32];
    if (!t) {
        snprintf(out, n, "-");
        return;
    }
    nmzp_time_rfc3339(t, iso);
    snprintf(out, n, "%.16s", iso); /* YYYY-MM-DDTHH:MM */
    if (out[10] == 'T') out[10] = ' ';
}

static void fmt_bytes(long long b, char *out, size_t n) {
    if (b < 1024) snprintf(out, n, "%lld B", b);
    else if (b < 1048576) snprintf(out, n, "%.1f KiB", b / 1024.0);
    else if (b < 1073741824LL) snprintf(out, n, "%.1f MiB", b / 1048576.0);
    else snprintf(out, n, "%.2f GiB", b / 1073741824.0);
}

/* the server's PBKDF2 iterations for new passwords */
static long long pw_iterations(cli_state *st) {
    req r;
    reply rp;
    long long it = 600000;
    begin(&r, "server.capabilities");
    if (remote_call(st, &r, &rp) == 0) it = int_or(nmzp_get(rp.v, "authentication"), "password_iterations", it);
    reply_free(&rp);
    if (it < (long long)NMZP_PW_MIN_ITERATIONS) it = NMZP_PW_MIN_ITERATIONS;
    return it;
}

/* a new password: twice on a terminal, or one line of stdin (--password-stdin) */
static int new_password(const char *who, int from_stdin, char *out, size_t n) {
    char again[512];
    char prompt[160];
    snprintf(prompt, sizeof prompt, "new password for %s: ", who);
    if (!from_stdin && !cli_stdin_is_tty()) {
        fprintf(stderr, "error: a new password is asked on a terminal, or given with --password-stdin (one line)\n");
        return -1;
    }
    if (cli_read_password(prompt, out, n) || !out[0]) {
        fprintf(stderr, "error: no password\n");
        return -1;
    }
    if (!from_stdin) {
        if (cli_read_password("again: ", again, sizeof again) || strcmp(out, again)) {
            memset(again, 0, sizeof again);
            fprintf(stderr, "error: the two passwords differ\n");
            return -1;
        }
        memset(again, 0, sizeof again);
    }
    if (strlen(out) < 8) {
        fprintf(stderr, "error: a password of at least 8 characters\n");
        return -1;
    }
    return 0;
}

/* the verifier of a password into the request: salt, iterations, stored_key, server_key */
static int put_verifier(cli_state *st, nmzp_mw *w, const char *password) {
    unsigned char salt[16];
    nmzp_pw_key k;
    long long it = pw_iterations(st);
    if (nmzp_random(salt, sizeof salt)) return -1;
    nmzp_pw_keys(password, strlen(password), salt, sizeof salt, (unsigned long)it, &k);
    nmzp_mw_kbin(w, "salt", salt, 16);
    nmzp_mw_kint(w, "iterations", it);
    nmzp_mw_kbin(w, "stored_key", k.stored_key, 32);
    nmzp_mw_kbin(w, "server_key", k.server_key, 32);
    memset(&k, 0, sizeof k);
    return 0;
}

/* ------------------------------------------------------------- users */

static void user_line(const nmzp_val *u) {
    const nmzp_val *p = nmzp_get(u, "projects");
    char when[32], projects[400] = "";
    size_t i, w = 0;
    int b = 0;
    fmt_time(int_or(u, "created", 0), when, sizeof when);
    for (i = 0; p && i < p->n && w < sizeof projects - 80; i++)
        w += (size_t)snprintf(projects + w, sizeof projects - w, "%s%s (%s)", i ? ", " : "", str_or(p->items[i], "name", "?"),
                              str_or(p->items[i], "role", "?"));
    nmzp_get_bool(u, "admin", &b);
    printf("  %-20s %-6s %-9s default %-16s %s\n", str_or(u, "name", "?"), b ? "admin" : "", nmzp_get(u, "password") &&
           nmzp_get(u, "password")->b ? "password" : "token-only", str_or(u, "default_project", "-"), projects);
    (void)when;
}

static int c_user(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(sub, "list")) {
        begin(&r, "users.list");
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Users on %s:\n", cli_remote_where(st));
        {
            const nmzp_val *it = nmzp_get(rp.v, "items");
            size_t i;
            for (i = 0; it && i < it->n; i++) user_line(it->items[i]);
        }
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "show")) {
        begin(&r, "users.describe");
        if (argc > 2) nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("User on %s:\n", cli_remote_where(st));
        user_line(rp.v);
        printf("  API tokens: %lld\n", int_or(rp.v, "tokens", 0));
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "create")) {
        int admin = take(&argc, argv, "--admin", 0) != NULL, from_stdin = take(&argc, argv, "--password-stdin", 0) != NULL;
        int no_pw = take(&argc, argv, "--no-password", 0) != NULL;
        char pw[512] = "";
        if (argc < 3) return cli_fail("usage: user create NAME [--admin] [--password-stdin | --no-password]%s", "");
        if (!no_pw && new_password(argv[2], from_stdin, pw, sizeof pw)) return 1;
        begin(&r, "users.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (admin) nmzp_mw_kbool(&r.w, "admin", 1);
        if (!no_pw && put_verifier(st, &r.w, pw)) {
            nmzp_buf_free(&r.b);
            return cli_fail("the random generator failed%s", "");
        }
        memset(pw, 0, sizeof pw);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Created user %s on %s (own project %s%s); the password did not travel, its verifier did.\n", argv[2],
               cli_remote_where(st), str_or(rp.v, "default_project", "?"), admin ? ", admin" : "");
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "passwd")) {
        int from_stdin = take(&argc, argv, "--password-stdin", 0) != NULL;
        const char *who = argc > 2 ? argv[2] : st->remote.user[0] ? st->remote.user : NULL;
        char pw[512];
        if (!who) return cli_fail("usage: user passwd [NAME] [--password-stdin] (a token session names the user)%s", "");
        if (new_password(who, from_stdin, pw, sizeof pw)) return 1;
        begin(&r, "users.passwd");
        if (argc > 2) nmzp_mw_kstr(&r.w, "name", argv[2]);
        put_verifier(st, &r.w, pw);
        memset(pw, 0, sizeof pw);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Changed the password of %s on %s.\n", who, cli_remote_where(st));
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (argc < 3) return cli_fail("usage: user delete NAME%s", "");
        begin(&r, "users.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Deleted user %s on %s (their projects now belong to you; their tokens are gone).\n", argv[2],
               cli_remote_where(st));
        reply_free(&rp);
        return 0;
    }
    return cli_fail("usage: user create|list|show|delete|passwd ... (got '%s')", sub);
}

/* ---------------------------------------------------------- projects */

static void project_line(const nmzp_val *p) {
    const nmzp_val *m = nmzp_get(p, "members");
    char members[400] = "", size[32] = "-";
    size_t i, w = 0;
    int def = 0;
    for (i = 0; m && i < m->n && w < sizeof members - 80; i++)
        w += (size_t)snprintf(members + w, sizeof members - w, "%s%s (%s)", i ? ", " : "", str_or(m->items[i], "user", "?"),
                              str_or(m->items[i], "role", "?"));
    if (nmzp_get(p, "usage") && !nmzp_is_nil(nmzp_get(p, "usage"))) fmt_bytes(int_or(p, "usage", 0), size, sizeof size);
    nmzp_get_bool(p, "default", &def);
    printf("  %s%-20s owner %-14s %-10s %s\n", def ? "*" : " ", str_or(p, "name", "?"), str_or(p, "owner", "-"), size, members);
}

static int c_project(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(sub, "use")) {
        if (argc < 3) return cli_fail("usage: project use NAME (or - for the user's own)%s", "");
        if (!strcmp(argv[2], "-")) {
            if (remote_remember_project(st, NULL)) return 1;
            st->remote.project[0] = '\0';
            printf("Requests use the user's default project on %s from now on (profile %s).\n", cli_remote_where(st),
                   st->remote.profile[0] ? st->remote.profile : "-");
            return 0;
        }
        if (!nmzp_name_valid(argv[2])) return cli_fail("'%s' is not a valid project name", argv[2]);
        snprintf(st->remote.project, sizeof st->remote.project, "%s", argv[2]);
        begin(&r, "projects.describe");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (remote_call(st, &r, &rp)) {
            st->remote.project[0] = '\0';
            return fail_reply(st, &rp);
        }
        reply_free(&rp);
        if (remote_remember_project(st, argv[2])) return 1;
        snprintf(st->remote.project_from, sizeof st->remote.project_from, "project use");
        printf("Using project %s on %s from now on (remembered for profile %s; --project or NEUROMZ_PROJECT override it).\n",
               argv[2], cli_remote_where(st), st->remote.profile[0] ? st->remote.profile : "-");
        return 0;
    }
    if (!strcmp(sub, "list")) {
        begin(&r, "projects.list");
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Projects you can see on %s (* = your default):\n", cli_remote_where(st));
        {
            const nmzp_val *it = nmzp_get(rp.v, "items");
            size_t i;
            for (i = 0; it && i < it->n; i++) project_line(it->items[i]);
        }
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "show")) {
        begin(&r, "projects.describe");
        nmzp_mw_kstr(&r.w, "name", argc > 2 ? argv[2] : remote_project(st)[0] == '(' ? NULL : remote_project(st));
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Project on %s:\n", cli_remote_where(st));
        project_line(rp.v);
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "create")) {
        const char *owner = take(&argc, argv, "--owner", 1);
        if (argc < 3) return cli_fail("usage: project create NAME [--owner USER]%s", "");
        begin(&r, "projects.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (owner) nmzp_mw_kstr(&r.w, "owner", owner);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Created project %s on %s (owner %s). `project use %s` works in it.\n", argv[2], cli_remote_where(st),
               str_or(rp.v, "owner", "?"), argv[2]);
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        int force = take(&argc, argv, "--force", 0) != NULL;
        if (argc < 3) return cli_fail("usage: project delete NAME [--force] (--force: with its models and datasets)%s", "");
        begin(&r, "projects.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (force) nmzp_mw_kbool(&r.w, "force", 1);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Deleted project %s on %s%s.\n", argv[2], cli_remote_where(st), force ? " with its models and datasets" : "");
        reply_free(&rp);
        return 0;
    }
    return cli_fail("usage: project create|list|show|delete|use ... (got '%s')", sub);
}

static int c_grant(cli_state *st, int argc, char **argv, int revoke) {
    req r;
    reply rp;
    const char *proj = take(&argc, argv, "--project", 1);
    if (!proj) proj = st->remote.project[0] ? st->remote.project : NULL;
    if (argc < (revoke ? 2 : 3)) return cli_fail(revoke ? "usage: revoke USER [--project P]%s" : "usage: grant USER reader|trainer|owner [--project P]%s", "");
    if (!proj) {
        nmzp_client *c = remote_client(st);
        if (c && !c->connected) { /* the default project is told in WELCOME */
            begin(&r, "health");
            remote_call(st, &r, &rp);
            reply_free(&rp);
        }
        proj = c && c->default_project[0] ? c->default_project : "default";
    }
    begin(&r, revoke ? "projects.revoke" : "projects.grant");
    nmzp_mw_kstr(&r.w, "name", proj);
    nmzp_mw_kstr(&r.w, "user", argv[1]);
    if (!revoke) nmzp_mw_kstr(&r.w, "role", argv[2]);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    if (revoke) printf("%s is no longer a member of project %s on %s.\n", argv[1], proj, cli_remote_where(st));
    else printf("%s is %s of project %s on %s now.\n", argv[1], argv[2], proj, cli_remote_where(st));
    reply_free(&rp);
    return 0;
}

/* ---------------------------------------------------------- settings */

/* --user U, --project P, --system: the target of settings.show / settings.set */
static void target(req *r, const char *user, const char *proj, int sys) {
    if (user) nmzp_mw_kstr(&r->w, "user", user);
    else if (proj) nmzp_mw_kstr(&r->w, "project", proj);
    else if (sys) nmzp_mw_kbool(&r->w, "system", 1);
}

static void setting_line(const char *k, const nmzp_val *v) {
    char val[64];
    const nmzp_val *x = nmzp_get(v, "value"), *here = nmzp_get(v, "set");
    long long n;
    if (nmzp_str(x)) snprintf(val, sizeof val, "%s", nmzp_str(x));
    else if (nmzp_int(x, &n)) snprintf(val, sizeof val, "%lld%s", n, n == 0 && (strstr(k, "quota") || strstr(k, "gpu")) ? " (unlimited)" : "");
    else snprintf(val, sizeof val, "?");
    printf("  %-24s %-26s from %-22s%s\n", k, val, str_or(v, "source", "?"), nmzp_is_nil(here) ? "" : "  (set here)");
}

static int show_settings(cli_state *st, const char *user, const char *proj, int sys, const char *only) {
    req r;
    reply rp;
    const nmzp_val *set;
    size_t i;
    begin(&r, "settings.show");
    target(&r, user, proj ? proj : user || sys ? NULL : st->remote.project[0] ? st->remote.project : NULL, sys);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("Settings of %s %s on %s (each value as strict as the level above allows: system -> user -> project):\n",
           str_or(rp.v, "level", "?"), str_or(rp.v, "target", ""), cli_remote_where(st));
    set = nmzp_get(rp.v, "settings");
    for (i = 0; set && i < set->n; i++)
        if (!only || strstr(set->items[i]->key, only)) setting_line(set->items[i]->key, set->items[i]);
    if (nmzp_get(rp.v, "usage")) {
        char b[32];
        fmt_bytes(int_or(rp.v, "usage", 0), b, sizeof b);
        printf("  usage now: %s\n", b);
    }
    reply_free(&rp);
    return 0;
}

static int set_setting(cli_state *st, const char *user, const char *proj, const char *key, const char *value) {
    req r;
    reply rp;
    char *end;
    long v;
    begin(&r, "settings.set");
    target(&r, user, proj ? proj : user ? NULL : st->remote.project[0] ? st->remote.project : NULL, 0);
    nmzp_mw_kstr(&r.w, "key", key);
    if (!strcmp(value, "inherit")) nmzp_mw_knil(&r.w, "value");
    else if (!strcmp(value, "unlimited")) nmzp_mw_kint(&r.w, "value", 0);
    else if ((v = strtol(value, &end, 10)), *value && !*end) nmzp_mw_kint(&r.w, "value", v);
    else nmzp_mw_kstr(&r.w, "value", value);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    {
        const nmzp_val *s = nmzp_get(nmzp_get(rp.v, "settings"), key);
        printf("Set %s of %s %s on %s:\n", key, str_or(rp.v, "level", "?"), str_or(rp.v, "target", ""), cli_remote_where(st));
        if (s) setting_line(key, s);
    }
    reply_free(&rp);
    return 0;
}

static int c_settings(cli_state *st, int argc, char **argv, const char *word) {
    const char *user = take(&argc, argv, "--user", 1), *proj = take(&argc, argv, "--project", 1);
    int sys = take(&argc, argv, "--system", 0) != NULL;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(word, "quota")) {
        if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, "quota");
        if (!strcmp(sub, "set") && argc > 2) return set_setting(st, user, proj, "quota_mb", argv[2]);
        return cli_fail("usage: quota show | quota set MB|unlimited|inherit [--user U | --project P]%s", "");
    }
    if (!strcmp(word, "retention")) {
        if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, "retention");
        if (!strcmp(sub, "set") && argc > 3) {
            const char *k = !strcmp(argv[2], "datasets") ? "dataset_retention"
                            : !strcmp(argv[2], "models") ? "model_retention"
                            : !strcmp(argv[2], "client-models") ? "client_model_retention"
                                                                 : NULL;
            if (!k) return cli_fail("retention set datasets|models|client-models POLICY, got '%s'", argv[2]);
            return set_setting(st, user, proj, k, argv[3]);
        }
        return cli_fail("usage: retention show | retention set datasets|models|client-models POLICY|inherit [--user U | "
                        "--project P]\n  POLICY: keep, or delete_after_training, downloaded, ttl:HOURS (comma-separated)%s", "");
    }
    if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, NULL);
    if (!strcmp(sub, "set") && argc > 3) return set_setting(st, user, proj, argv[2], argv[3]);
    return cli_fail("usage: settings show [--user U | --project P | --system] | settings set KEY VALUE|inherit%s", "");
}

/* ------------------------------------------------------------ tokens */

static int c_token(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *user = take(&argc, argv, "--user", 1), *scope = take(&argc, argv, "--scope", 1);
    const char *hours = take(&argc, argv, "--expires-hours", 1);
    int all = take(&argc, argv, "--all", 0) != NULL;
    const char *sub = argc > 1 ? argv[1] : "list";
    if (!strcmp(sub, "create")) {
        unsigned char rnd[24], key[32];
        char hex[49], token[60];
        if (argc < 3) return cli_fail("usage: token create NAME [--scope read|train|admin] [--expires-hours H] [--user U]%s", "");
        if (nmzp_random(rnd, sizeof rnd)) return cli_fail("the random generator failed%s", "");
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(token, sizeof token, "nmz_%s", hex); /* drawn here: only its SHA-256 travels */
        nmzp_auth_key(token, strlen(token), key);
        begin(&r, "tokens.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "scope", scope ? scope : "train");
        nmzp_mw_kbin(&r.w, "key", key, 32);
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (hours) nmzp_mw_kint(&r.w, "expires_hours", atol(hours));
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Created API token %s (scope %s) on %s:\n  %s\nIt is shown this once and stored hashed on the server: put it in "
               "a profile (`token = ...`).\n",
               argv[2], scope ? scope : "train", cli_remote_where(st), token);
        memset(token, 0, sizeof token);
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "list")) {
        const nmzp_val *it;
        size_t i;
        begin(&r, "tokens.list");
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (all) nmzp_mw_kbool(&r.w, "all", 1);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("API tokens on %s:\n", cli_remote_where(st));
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) {
            char used[32], exp[32];
            fmt_time(int_or(it->items[i], "last_used", 0), used, sizeof used);
            fmt_time(int_or(it->items[i], "expires", 0), exp, sizeof exp);
            printf("  %-14s %-16s %-16s key id %s  expires %s  last used %s\n", str_or(it->items[i], "user", "?"),
                   str_or(it->items[i], "name", "?"), str_or(it->items[i], "scope", "?"), str_or(it->items[i], "key_id", "?"),
                   exp, used);
        }
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (argc < 3) return cli_fail("usage: token delete NAME [--user U]%s", "");
        begin(&r, "tokens.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Deleted API token %s on %s.\n", argv[2], cli_remote_where(st));
        reply_free(&rp);
        return 0;
    }
    return cli_fail("usage: token create|list|delete ... (got '%s')", sub);
}

/* -------------------------------------------------------------- jobs */

/* the progress unit in words: a training job's mini-batches, a predict
 * job's rows, an importance job's passes over the data (C21) */
static const char *unit_words(const char *unit) {
    if (!unit || !strcmp(unit, "batches")) return "mini-batches";
    return unit;
}

static void job_line(const nmzp_val *j) {
    char when[32], frac[64], state[32];
    long long done = int_or(j, "done", 0), total = int_or(j, "total", 0);
    const char *batch = nmzp_get_str(j, "batch"), *unit = unit_words(nmzp_get_str(j, "unit"));
    double setup = 0;
    fmt_time(int_or(j, "created", 0), when, sizeof when);
    if (total > 0) snprintf(frac, sizeof frac, "%lld/%lld %s (%.0f%%)", done, total, unit, 100.0 * (double)done / (double)total);
    else snprintf(frac, sizeof frac, "%lld/? %s", done, unit);
    snprintf(state, sizeof state, "%s", str_or(j, "state", "?"));
    if (!strcmp(state, "preparing") && nmzp_get_num(j, "setup_s", &setup)) /* the setup, visible (S41) */
        snprintf(state, sizeof state, "preparing %.1fs", setup);
    printf("  %-8s %-11s %-11s %-30s %-18s %-18s %s%s%s\n", str_or(j, "id", "?"), str_or(j, "type", "train"), state, frac,
           str_or(j, "model", "?"), str_or(j, "dataset", "?"), when, batch ? "  in batch " : "", batch ? batch : "");
    if (nmzp_get_str(j, "waiting")) printf("           waiting %s\n", nmzp_get_str(j, "waiting"));
    if (nmzp_get(j, "error") && !nmzp_is_nil(nmzp_get(j, "error")))
        printf("           %s: %s\n", str_or(nmzp_get(j, "error"), "name", "?"), str_or(nmzp_get(j, "error"), "message", ""));
}

static int list_jobs(cli_state *st, const char *state, const char *batch, int all, long limit, const char *heading) {
    req r;
    reply rp;
    char cursor[32] = "";
    long shown = 0;
    int first = 1;
    do { /* page after page (the server sends at most 1000 at a time) */
        const nmzp_val *it;
        size_t i;
        long want = limit - shown > 1000 ? 1000 : limit - shown;
        begin(&r, "jobs.list");
        if (state) nmzp_mw_kstr(&r.w, "state", state);
        if (batch) nmzp_mw_kstr(&r.w, "batch", batch);
        if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
        nmzp_mw_kint(&r.w, "limit", want);
        if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        if (first) { /* the count is of the jobs the filters let through (C21) */
            char what[160] = "";
            if (state) snprintf(what, sizeof what, " with state %s", state);
            if (batch) snprintf(what + strlen(what), sizeof what - strlen(what), " in batch %s", batch);
            printf("%s on %s (%lld%s, newest first):\n", heading, cli_remote_where(st), int_or(rp.v, "total", 0),
                   what[0] ? what : " in all");
            printf("  %-8s %-11s %-11s %-30s %-18s %-18s %s\n", "job", "type", "state", "progress", "model", "dataset",
                   "created");
            first = 0;
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) job_line(it->items[i]);
        shown += it ? (long)it->n : 0;
        snprintf(cursor, sizeof cursor, "%s", str_or(rp.v, "next", ""));
        if (cursor[0] && shown >= limit) printf("  ... more: --limit N shows more\n");
        reply_free(&rp);
    } while (cursor[0] && shown < limit);
    return 0;
}

static int job_op(cli_state *st, const char *op, const char *id, const char *verb) {
    req r;
    reply rp;
    begin(&r, op);
    nmzp_mw_kstr(&r.w, "id", id);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("%s %s on %s:\n", verb, id, cli_remote_where(st));
    job_line(rp.v);
    if (!strcmp(op, "jobs.status") && nmzp_get(rp.v, "result") && !nmzp_is_nil(nmzp_get(rp.v, "result"))) {
        const nmzp_val *res = nmzp_get(rp.v, "result");
        double loss = 0, su = 0;
        const char *type = str_or(rp.v, "type", "train");
        nmzp_get_num(res, "loss", &loss);
        if (!strcmp(type, "train"))
            printf("           result: %lld epoch%s, loss %g\n", int_or(res, "epochs", 0), CLI_S(int_or(res, "epochs", 0)), loss);
        else if (!strcmp(type, "predict"))
            printf("           result: %lld row%s (`jobs output %s --out FILE` fetches %s)\n", int_or(res, "rows", 0),
                   CLI_S(int_or(res, "rows", 0)), id, int_or(res, "rows", 0) == 1 ? "it" : "them");
        else
            printf("           result: %lld group%s (`jobs wait %s` prints the ranking)\n",
                   (long long)(nmzp_get(res, "groups") ? nmzp_get(res, "groups")->n : 0),
                   CLI_S(nmzp_get(res, "groups") ? nmzp_get(res, "groups")->n : 0), id);
        if (nmzp_get_num(rp.v, "setup_s", &su)) printf("           setup (model and data): %.2fs\n", su);
    } else if (!strcmp(op, "jobs.status")) {
        double su = 0;
        if (nmzp_get_num(rp.v, "setup_s", &su))
            printf("           setup (model and data): %.2fs%s\n", su,
                   !strcmp(str_or(rp.v, "state", ""), "preparing") ? " so far" : "");
    }
    if (nmzp_get_str(rp.v, "output_model")) printf("           trained model: %s\n", nmzp_get_str(rp.v, "output_model"));
    printf("           attempt %lld, project %s, owner %s\n", int_or(rp.v, "attempt", 1), str_or(rp.v, "project", "?"),
           str_or(rp.v, "owner", "?"));
    reply_free(&rp);
    return 0;
}

#define JOBS_USAGE                                                                                                     \
    "usage: jobs list [--state S] [--queue-batch B] [--all-projects] [--limit N] | jobs show|wait|cancel|retry|delete "   \
    "ID... | jobs output ID [--out FILE]"

/* the server can do it, or a clear error (an older server) */
static int has_cap(cli_state *st, const char *cap, const char *what) {
    nmzp_client *c = remote_client(st);
    nmzp_error e;
    if (c && !c->connected && nmzp_client_connect(c, &e) != 0)
        return fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), e.message), 0;
    if (c && !nmzp_client_has(c, cap)) {
        char lacks[600];
        cli_server_lacks(st, lacks, sizeof lacks);
        fprintf(stderr, "error: %s cannot do %s: it has no capability %s. It runs %s, older than this program, and "
                        "lacks: %s (update the server)\n",
                cli_remote_where(st), what, cap, cli_server_build(st), lacks);
        return 0;
    }
    return 1;
}

static int delete_jobs(cli_state *st, int n, char **ids, int batches) {
    int k, rc = 0;
    if (!has_cap(st, "jobs-delete", batches ? "batch delete" : "jobs delete")) return 1;
    for (k = 0; k < n; k++) {
        req r;
        reply rp;
        begin(&r, batches ? "batches.delete" : "jobs.delete");
        nmzp_mw_kstr(&r.w, "id", ids[k]);
        if (remote_call(st, &r, &rp)) {
            rc = fail_reply(st, &rp);
            continue;
        }
        if (batches) printf("Deleted batch %s and its %lld job(s) on %s.\n", ids[k], int_or(rp.v, "jobs", 0), cli_remote_where(st));
        else printf("Deleted job %s on %s.\n", ids[k], cli_remote_where(st));
        reply_free(&rp);
    }
    return rc;
}

static int c_jobs(cli_state *st, int argc, char **argv) {
    const char *state = take(&argc, argv, "--state", 1), *batch = take(&argc, argv, "--queue-batch", 1);
    const char *lim = take(&argc, argv, "--limit", 1), *out = take(&argc, argv, "--out", 1);
    int all = take(&argc, argv, "--all-projects", 0) != NULL;
    const char *sub = argc > 1 ? argv[1] : "list";
    long limit = lim ? atol(lim) : 50;
    if (!batch) batch = take(&argc, argv, "--batch", 1); /* the older spelling: a queue's batch here, never a mini-batch */
    if (limit < 1) limit = 1;
    if (!strcmp(sub, "list")) return list_jobs(st, state, batch, all, limit, "Jobs");
    if (argc < 3) return cli_fail(JOBS_USAGE "%s", "");
    if (!strcmp(sub, "show")) return job_op(st, "jobs.status", argv[2], "Job");
    if (!strcmp(sub, "cancel")) return job_op(st, "jobs.cancel", argv[2], "Cancelling job");
    if (!strcmp(sub, "retry")) return job_op(st, "jobs.retry", argv[2], "Queued again: job");
    if (!strcmp(sub, "wait")) return remote_jobs_wait(st, argc - 2, argv + 2);
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 0);
    if (!strcmp(sub, "output")) return remote_jobs_output(st, argv[2], out ? out : argc > 3 ? argv[3] : "-");
    return cli_fail(JOBS_USAGE " (got '%s')", sub);
}

/* ", N held for room in the queue" when a batch has jobs past the queue's limits (S46) */
static const char *held_words(const nmzp_val *b, char *buf, size_t n) {
    long long h = int_or(nmzp_get(b, "counts"), "held", 0);
    buf[0] = '\0';
    if (h > 0) snprintf(buf, n, ", %lld held for room in the queue", h);
    return buf;
}

static void batch_line(const nmzp_val *b) {
    long long done = int_or(b, "done", 0), total = int_or(b, "total", 0);
    char when[32], held[64];
    fmt_time(int_or(b, "created", 0), when, sizeof when);
    printf("  %-8s %-11s jobs %lld/%lld finished%s, %lld/%lld%s mini-batches  %s  %s%s%s\n", str_or(b, "id", "?"),
           str_or(b, "state", "?"), int_or(b, "jobs_finished", 0), int_or(b, "jobs", 0), held_words(b, held, sizeof held),
           done, total, int_or(b, "total_unknown", 0) ? "+" : "", str_or(b, "owner", "?"), when,
           nmzp_get_str(b, "label") ? "  " : "", str_or(b, "label", ""));
}

#define BATCH_USAGE "usage: batch create [LABEL] | batch list [--limit N] | batch show|cancel|delete B..."

/* batch: a queue's batch of jobs (C20; never the mini-batch size, --batch) */
static int c_batch(cli_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list", *lim = take(&argc, argv, "--limit", 1);
    req r;
    reply rp;
    if (!has_cap(st, "batches", "batch")) return 1;
    if (!strcmp(sub, "create")) {
        begin(&r, "batches.create");
        if (argc > 2) nmzp_mw_kstr(&r.w, "label", argv[2]);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Created batch %s on %s%s%s: `--queue-batch %s` puts a job into it\n",
               str_or(nmzp_get(rp.v, "batch"), "id", "?"), cli_remote_where(st), argc > 2 ? ", label " : "",
               argc > 2 ? argv[2] : "", str_or(nmzp_get(rp.v, "batch"), "id", "?"));
        cli_json_str("batch", str_or(nmzp_get(rp.v, "batch"), "id", "?"));
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "list")) {
        const nmzp_val *it;
        size_t i;
        long limit = lim ? atol(lim) : 50;
        begin(&r, "batches.list");
        nmzp_mw_kint(&r.w, "limit", limit > 0 && limit <= 1000 ? limit : 50);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        it = nmzp_get(rp.v, "items");
        printf("Batches on %s (%lld, newest first):\n", cli_remote_where(st),
               int_or(rp.v, "total", it ? (long long)it->n : 0));
        for (i = 0; it && i < it->n; i++) batch_line(it->items[i]);
        if (nmzp_get_str(rp.v, "next")) printf("  ... more: --limit N shows more\n");
        reply_free(&rp);
        return 0;
    }
    if (argc < 3) return cli_fail(BATCH_USAGE "%s", "");
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 1);
    if (!strcmp(sub, "show") || !strcmp(sub, "cancel")) {
        int rc;
        begin(&r, !strcmp(sub, "show") ? "batches.status" : "batches.cancel");
        nmzp_mw_kstr(&r.w, "id", argv[2]);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("%s %s on %s:\n", !strcmp(sub, "show") ? "Batch" : "Cancelled the queued and running jobs of batch", argv[2],
               cli_remote_where(st));
        batch_line(rp.v);
        reply_free(&rp);
        rc = list_jobs(st, NULL, argv[2], 0, 1000, "Its jobs");
        return rc;
    }
    return cli_fail(BATCH_USAGE " (got '%s')", sub);
}

/* show progress-status: one line per batch and per job */
static int progress_status(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *lim = take(&argc, argv, "--limit", 1);
    long limit = lim ? atol(lim) : 20;
    const nmzp_val *it;
    size_t i;
    begin(&r, "batches.list");
    nmzp_mw_kint(&r.w, "limit", limit > 0 && limit <= 1000 ? limit : 20);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("Progress on %s:\n", cli_remote_where(st));
    it = nmzp_get(rp.v, "items");
    for (i = 0; it && i < it->n; i++) {
        const nmzp_val *b = it->items[i];
        long long done = int_or(b, "done", 0), total = int_or(b, "total", 0);
        char held[64];
        printf("  batch %-6s %-11s jobs %lld/%lld finished%s, %lld/%lld%s mini-batches%s%s\n", str_or(b, "id", "?"),
               str_or(b, "state", "?"), int_or(b, "jobs_finished", 0), int_or(b, "jobs", 0),
               held_words(b, held, sizeof held), done, total, int_or(b, "total_unknown", 0) ? "+" : "",
               nmzp_get_str(b, "label") ? "  " : "", str_or(b, "label", ""));
    }
    reply_free(&rp);
    return list_jobs(st, NULL, NULL, 0, limit > 0 ? limit : 20, "Jobs");
}

/* ---------------------------------------------- datasets, models, server */

static int c_store(cli_state *st, int argc, char **argv, int models) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "list";
    if (!strcmp(sub, "list")) {
        char cursor[80] = "";
        int first = 1;
        do {
            const nmzp_val *it;
            size_t i;
            begin(&r, models ? "models.list" : "datasets.list");
            nmzp_mw_kint(&r.w, "limit", 1000);
            if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
            if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
            if (first) printf("%s in %s on %s (%lld):\n", models ? "Models" : "Datasets", remote_project(st), cli_remote_where(st),
                              int_or(rp.v, "total", 0));
            first = 0;
            it = nmzp_get(rp.v, "items");
            for (i = 0; it && i < it->n; i++) {
                const nmzp_val *x = it->items[i];
                char size[32], when[32], exp[48] = "";
                fmt_bytes(int_or(x, "size", 0), size, sizeof size);
                fmt_time(int_or(x, models ? "updated" : "created", 0), when, sizeof when);
                if (int_or(x, "expires", 0)) {
                    char t[32];
                    fmt_time(int_or(x, "expires", 0), t, sizeof t);
                    snprintf(exp, sizeof exp, "  expires %s", t);
                }
                if (models)
                    printf("  %-28s %-7s v%-4lld %-10s %-14s %s%s\n", str_or(x, "name", "?"), str_or(x, "storage", "?"),
                           int_or(x, "version", 0), size, str_or(x, "owner", "?"), when, exp);
                else
                    printf("  %-28s %-10s %-10s %-14s %s%s\n", str_or(x, "name", "?"), str_or(x, "format", "?"), size,
                           str_or(x, "owner", "?"), when, exp);
            }
            snprintf(cursor, sizeof cursor, "%s", str_or(rp.v, "next", ""));
            reply_free(&rp);
        } while (cursor[0]);
        return 0;
    }
    if (!strcmp(sub, "delete") && argc > 2) {
        int i, rc = 0;
        for (i = 2; i < argc; i++) {
            begin(&r, models ? "models.delete" : "datasets.delete");
            nmzp_mw_kstr(&r.w, "name", argv[i]);
            if (remote_call(st, &r, &rp)) {
                rc = fail_reply(st, &rp);
                continue;
            }
            printf("Deleted %s %s in %s on %s.\n", models ? "model" : "dataset", argv[i], remote_project(st), cli_remote_where(st));
            if (models && !strcmp(argv[i], st->remote.model)) st->remote.model[0] = '\0';
            reply_free(&rp);
        }
        return rc;
    }
    if (!models && !strcmp(sub, "upload")) { /* data on the server without a job (C29) */
        const char *format = take(&argc, argv, "--format", 1);
        char **files = NULL;
        int nf = 0, k, rc = 0;
        if (format && strcmp(format, "csv") && strcmp(format, "nmzd") && strcmp(format, "text"))
            return cli_fail("--format is csv, nmzd or text, not '%s'", format);
        if (argc < 3) return cli_fail("usage: datasets upload FILE... (globs and @LIST too) [--format csv|nmzd|text]%s", "");
        if (cli_expand_files(argc - 2, argv + 2, &files, &nf)) return 1;
        cli_json_begin_arr("datasets");
        for (k = 0; k < nf; k++) {
            char name[96];
            /* the file's object first: the upload writes its figures (upload_bytes, upload_wire_bytes; C36) in it,
             * not loose in the array */
            cli_json_begin_obj(NULL);
            cli_json_str("file", files[k]);
            if (remote_put_data(st, files[k], format, name, sizeof name)) {
                cli_json_bool("ok", 0);
                cli_json_end_obj();
                rc = 1;
                continue;
            }
            printf("Dataset %s: %s\n", name, files[k]);
            cli_json_str("name", name);
            cli_json_bool("ok", 1);
            cli_json_end_obj();
        }
        cli_json_end_arr();
        if (nf > 1 || rc) printf("%d of %d file(s) on %s; job commands take the names (train NAME ...)\n", nf - rc, nf,
                                 cli_remote_where(st));
        cli_free_files(files, nf);
        return rc;
    }
    return cli_fail(models ? "usage: models list | models delete NAME...%s"
                           : "usage: datasets list | datasets upload FILE... | datasets delete NAME...%s", "");
}

static int show_server(cli_state *st) {
    req r;
    reply rp;
    const nmzp_val *lim, *au, *caps, *set;
    size_t i;
    begin(&r, "server.info");
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    { /* the builds (C32, P73): an older server names none */
        char b[96], lb[96];
        snprintf(b, sizeof b, "%s%s", nmzp_get_str(rp.v, "build") ? "build " : "build not reported: older than build ids",
                 str_or(rp.v, "build", ""));
        snprintf(lb, sizeof lb, "%s%s", nmzp_get_str(rp.v, "library_build") ? ", build " : "",
                 str_or(rp.v, "library_build", ""));
        printf("%c%s: %s %s (%s), protocol %s, library %s%s, up %lld s; authentication %s\n", /* "Server 127.0.0.1:...", once */
               cli_remote_where(st)[0] == 's' ? 'S' : cli_remote_where(st)[0], cli_remote_where(st) + 1,
               str_or(rp.v, "name", "?"), str_or(rp.v, "version", "?"), b, str_or(rp.v, "protocol", "?"),
               str_or(rp.v, "library", "?"), lb, int_or(rp.v, "uptime_s", 0), str_or(rp.v, "mode", "?"));
        cli_json_str("server_build", nmzp_get_str(rp.v, "build"));
    }
    {
        const nmzp_val *u = nmzp_get(rp.v, "user");
        printf("You: %s (%s%s%s), default project %s\n", str_or(u, "name", "?"), str_or(u, "auth", "?"),
               nmzp_get_str(u, "token") ? ", token " : "", str_or(u, "token", ""), str_or(u, "project", "?"));
    }
    reply_free(&rp);
    begin(&r, "server.capabilities");
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    lim = nmzp_get(rp.v, "limits");
    printf("Limits (the server's):\n");
    for (i = 0; lim && i < lim->n; i++) {
        long long v;
        if (nmzp_int(lim->items[i], &v)) printf("  %-24s %lld\n", lim->items[i]->key, v);
    }
    { /* the datasets its jobs and requests hold, and the limit for one job's (its S65; C43) */
        const nmzp_val *dm = nmzp_get(rp.v, "datasets");
        if (dm && dm->type == NMZP_MAP) {
            double mb = 0, peak = 0;
            long long held = int_or(dm, "held", 0);
            nmzp_get_num(dm, "mb", &mb);
            nmzp_get_num(dm, "peak_mb", &peak);
            printf("Datasets in memory: %.1f MiB in %lld job%s or request%s now (at most %.1f MiB so far); a job's at most "
                   "%lld MiB (windows: the series and their targets; each batch's windows are cut when needed)\n",
                   mb, held, CLI_S(held), CLI_S(held), peak, int_or(dm, "limit_mb", 0));
            cli_json_num("datasets_mb", mb);
        }
    }
    { /* the models it keeps loaded for inference (its S55; C38) */
        const nmzp_val *mc = nmzp_get(rp.v, "model_cache");
        if (mc && mc->type == NMZP_MAP) {
            long long cap = int_or(mc, "limit_mb", 0), n = int_or(mc, "models", 0), idle = int_or(mc, "idle_minutes", 0);
            double mb = 0;
            nmzp_get_num(mc, "mb", &mb);
            if (cap <= 0)
                printf("Model cache: off (model_cache_mb = 0: every request reads its model file)\n");
            else {
                char idle_s[64];
                if (idle > 0) snprintf(idle_s, sizeof idle_s, "freed after %lld unused minutes", idle);
                else snprintf(idle_s, sizeof idle_s, "no idle release");
                printf("Model cache: %lld model%s held (%lld in use), %.1f MiB of %lld MiB, %s; %lld hit%s, %lld miss%s\n",
                       n, n == 1 ? "" : "s", int_or(mc, "in_use", 0), mb, cap, idle_s, int_or(mc, "hits", 0),
                       int_or(mc, "hits", 0) == 1 ? "" : "s", int_or(mc, "misses", 0),
                       int_or(mc, "misses", 0) == 1 ? "" : "es");
            }
            cli_json_int("model_cache_models", n);
            cli_json_num("model_cache_mb", mb);
        }
    }
    au = nmzp_get(rp.v, "authentication");
    if (au) {
        const nmzp_val *m = nmzp_get(au, "methods");
        printf("Authentication: mode %s, methods", str_or(au, "mode", "?"));
        for (i = 0; m && i < m->n; i++) printf(" %s", nmzp_str(m->items[i]) ? nmzp_str(m->items[i]) : "?");
        printf("; PBKDF2 %lld iterations; %lld failures lock a name for %lld s\n", int_or(au, "password_iterations", 0),
               int_or(au, "max_failures", 0), int_or(au, "lockout_s", 0));
    }
    set = nmzp_get(nmzp_get(rp.v, "settings"), "values");
    if (set && set->n) {
        printf("In force for you in project %s (system -> user -> project):\n", str_or(nmzp_get(rp.v, "settings"), "project", "?"));
        for (i = 0; i < set->n; i++) setting_line(set->items[i]->key, set->items[i]);
    }
    caps = nmzp_get(rp.v, "capabilities");
    printf("Capabilities:");
    for (i = 0; caps && i < caps->n; i++) printf(" %s", nmzp_str(caps->items[i]) ? nmzp_str(caps->items[i]) : "?");
    printf("\n");
    reply_free(&rp);
    {
        char lacks[600];
        int n = cli_server_lacks(st, lacks, sizeof lacks);
        if (n)
            printf("Older than this program (neuromz-cli %s, build %s): it lacks %d capabilit%s it uses: %s\n",
                   NMZ_CLI_VERSION, cli_build_id(), n, n == 1 ? "y" : "ies", lacks);
    }
    return 0;
}

/* ------------------------------------------------------------ dispatch */

static int is_server_word(int argc, char **argv) {
    static const char *const words[] = {"user", "grant", "revoke", "project", "quota", "retention", "settings",
                                        "token", "jobs", "batch", "datasets", "models", NULL};
    int i;
    if (argc >= 2 && !strcmp(argv[0], "show") && (!strcmp(argv[1], "server") || !strcmp(argv[1], "progress-status"))) return 1;
    for (i = 0; words[i]; i++)
        if (!strcmp(argv[0], words[i])) return 1;
    return 0;
}

int cmd_server_run(cli_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = is_server_word(argc, argv);
    if (!*handled) return 0;
    if (!strcmp(c, "show")) return !strcmp(argv[1], "server") ? show_server(st) : progress_status(st, argc - 1, argv + 1);
    if (!strcmp(c, "user")) return c_user(st, argc, argv);
    if (!strcmp(c, "grant")) return c_grant(st, argc, argv, 0);
    if (!strcmp(c, "revoke")) return c_grant(st, argc, argv, 1);
    if (!strcmp(c, "project")) return c_project(st, argc, argv);
    if (!strcmp(c, "quota") || !strcmp(c, "retention") || !strcmp(c, "settings")) return c_settings(st, argc, argv, c);
    if (!strcmp(c, "token")) return c_token(st, argc, argv);
    if (!strcmp(c, "jobs")) return c_jobs(st, argc, argv);
    if (!strcmp(c, "batch")) return c_batch(st, argc, argv);
    if (!strcmp(c, "datasets")) return c_store(st, argc, argv, 0);
    return c_store(st, argc, argv, 1);
}

int cmd_server_local(cli_state *st, int argc, char **argv, int *handled) {
    (void)st;
    *handled = is_server_word(argc, argv);
    if (!*handled) return 0;
    fprintf(stderr,
            "error: `%s%s%s` is a command of a neuromz-server: this is local mode. Use --profile NAME (a profile with a "
            "host), or --host HOST with --token or --user.\n",
            argv[0], argc > 1 ? " " : "", argc > 1 ? argv[1] : "");
    return 1;
}
