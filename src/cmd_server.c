/* cmd_server.c — the commands that only a server has:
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
#include <math.h>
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

/* models grow [NAME] --add N [--as NEW]: NAME the current model (-m) when left out */
static int grow_args(int *argc, char **argv, const char *current, const char **name, long *add, const char **as) {
    const char *n = take(argc, argv, "--add", 1);
    *as = take(argc, argv, "--as", 1);
    *name = *argc == 3 ? argv[2] : current && *current ? current : NULL;
    if (!n || *argc > 3 || !*name) return cli_fail("usage: models grow [NAME] --add N [--as NEW] (NAME: the model, -m)%s", "");
    if (!cli_parse_int(n, 1, 1000, add)) return cli_fail("--add N: the blocks to add, 1 .. 1000, not '%s'", n);
    return 0;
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

static int set_setting(cli_state *st, const char *user, const char *proj, const char *key, const char *value);
static int has_cap(cli_state *st, const char *cap, const char *what);

static void size_words(long long b, char *out, size_t n) {
    if (b < 1024) snprintf(out, n, "%lld B", b);
    else if (b < 1048576) snprintf(out, n, "%.1f KiB", b / 1024.0);
    else if (b < 1073741824LL) snprintf(out, n, "%.1f MiB", b / 1048576.0);
    else snprintf(out, n, "%.2f GiB", b / 1073741824.0);
}

typedef struct {
    const nmzp_val *v;
    long long size;
} sitem;

static int cmp_sitem(const void *a, const void *b) {
    long long x = ((const sitem *)a)->size, y = ((const sitem *)b)->size;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* show storage [--detail] [--user U]: a user's storage against the quota */
int remote_show_storage(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *user = take(&argc, argv, "--user", 1);
    int detail = take(&argc, argv, "--detail", 0) != NULL || cli_full();
    long long used = 0, quota = 0, disk = -1;
    char a[32], b[32];
    static const struct {
        const char *key, *label, *note;
    } kinds[] = {{"models", "models", "every version"},
                 {"datasets", "datasets", ""},
                 {"jobs", "jobs", "their events and outputs"},
                 {"uploads", "unfinished uploads", "deleted 24 hours after their last bytes"},
                 {"imports", "import files", "kept for an import that has not succeeded"}};
    size_t k;
    if (argc > 2) return cli_fail("usage: show storage [--detail] [--user U]  (got '%s')", argv[2]);
    if (!has_cap(st, "storage", "show storage")) return 1;
    begin(&r, "storage.usage");
    if (user) nmzp_mw_kstr(&r.w, "user", user);
    if (detail) nmzp_mw_kbool(&r.w, "detail", 1);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzp_get_int(rp.v, "used", &used);
    nmzp_get_int(rp.v, "quota_mb", &quota);
    nmzp_get_int(rp.v, "disk_free", &disk);
    size_words(used, a, sizeof a);
    if (quota > 0)
        printf("Storage of %s on %s: %s of %lld MiB (%.1f%%)", str_or(rp.v, "user", "?"), cli_remote_where(st), a, quota,
               100.0 * (double)used / ((double)quota * 1048576.0));
    else
        printf("Storage of %s on %s: %s (no quota: the disk is the limit)", str_or(rp.v, "user", "?"), cli_remote_where(st), a);
    if (disk >= 0) {
        size_words(disk, b, sizeof b);
        printf(", %s free on the server's disk", b);
    }
    printf("\n");
    cli_json_str("user", str_or(rp.v, "user", "?"));
    cli_json_int("quota_mb", quota);
    cli_json_int("used", used);
    if (disk >= 0) cli_json_int("disk_free", disk);
    for (k = 0; k < sizeof kinds / sizeof *kinds; k++) { /* every kind counts against the quota */
        long long v = 0, cm = 0;
        char note[96];
        nmzp_get_int(rp.v, kinds[k].key, &v);
        cli_json_int(kinds[k].key, v);
        snprintf(note, sizeof note, "%s", kinds[k].note);
        if (!strcmp(kinds[k].key, "models") && nmzp_get_int(rp.v, "client_models", &cm)) {
            cli_json_int("client_models", cm);
            if (cm > 0) {
                size_words(cm, b, sizeof b);
                snprintf(note, sizeof note, "every version; client models %s", b);
            }
        }
        size_words(v, a, sizeof a);
        printf("  %-20s %10s%s%s%s\n", kinds[k].label, a, note[0] ? "   (" : "", note, note[0] ? ")" : "");
    }
    if (!detail) printf("  (--detail lists them)\n");
    if (detail) {
        const nmzp_val *it = nmzp_get(rp.v, "items");
        size_t i, n = it ? it->n : 0;
        sitem *v = calloc(n ? n : 1, sizeof *v);
        for (i = 0; v && i < n; i++) {
            v[i].v = it->items[i];
            v[i].size = int_or(it->items[i], "size", 0);
        }
        if (v) qsort(v, n, sizeof *v, cmp_sitem);
        for (i = 0; v && i < n; i++) {
            size_words(v[i].size, a, sizeof a);
            printf("  %-8s %-12s %-40s %10s\n", str_or(v[i].v, "kind", "?"), str_or(v[i].v, "project", "?"),
                   str_or(v[i].v, "name", "?"), a);
        }
        free(v);
        remote_json_val("items", it);
    }
    reply_free(&rp);
    return 0;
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
            remote_json_val("users", it);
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
    if (!strcmp(sub, "quota")) { /* an admin sets (or shows) a user's storage quota */
        if (argc < 3 || argc > 4) return cli_fail("usage: user quota NAME [MB|unlimited|inherit]%s", "");
        if (argc == 3) {
            char *av[4] = {"show", "storage", "--user", argv[2]};
            return remote_show_storage(st, 4, av);
        }
        return set_setting(st, argv[2], NULL, "quota_mb", argv[3]);
    }
    return cli_fail("usage: user create|list|show|delete|passwd|quota ... (got '%s')", sub);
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
            remote_json_val("projects", it);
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
    remote_json_val("level", nmzp_get(rp.v, "level"));
    remote_json_val("target", nmzp_get(rp.v, "target"));
    remote_json_val("settings", set);
    if (nmzp_get(rp.v, "usage")) remote_json_val("usage", nmzp_get(rp.v, "usage"));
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
        remote_json_val("tokens", it);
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

/* a job's progress in a few words: how far a running one is and its time left, what a waiting one waits for
 * ("after jN": the earlier job on its model), how long a finished one took (`jobs show` says the rest) */
static const char *job_progress(const nmzp_val *j, char *out, size_t n) {
    const char *state = str_or(j, "state", "?");
    long long done = int_or(j, "done", 0), total = int_or(j, "total", 0);
    int paused = 0;
    double el = 0, su = 0;
    nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &el);
    if (!strcmp(state, "preparing")) {
        nmzp_get_num(j, "setup_s", &su);
        snprintf(out, n, "preparing %s", CLI_DUR(su));
    } else if (!strcmp(state, "running") || !strcmp(state, "cancelling")) {
        if (total > 0 && done > 0)
            snprintf(out, n, "%d%%, %s left", (int)(100 * done / total), CLI_DUR(el * (double)(total - done) / (double)done));
        else snprintf(out, n, "starting");
    } else if (!strcmp(state, "queued") || !strcmp(state, "held")) {
        if (nmzp_bool(nmzp_get(j, "paused"), &paused) && paused) snprintf(out, n, "paused");
        else if (nmzp_get_str(j, "after")) snprintf(out, n, "after %s", nmzp_get_str(j, "after"));
        else snprintf(out, n, "%s", nmzp_get_str(j, "waiting") ? "waiting" : "next");
    } else if (!strcmp(state, "succeeded")) {
        snprintf(out, n, "done in %s", CLI_DUR(el));
    } else {
        snprintf(out, n, total > 0 && done > 0 ? "stopped at %d%%" : "-", (int)(total > 0 ? 100 * done / total : 0));
    }
    return out;
}

/* one line a job: id, type, state, progress, model, dataset, created */
static void job_line(const nmzp_val *j) {
    char when[32], prog[64];
    fmt_time(int_or(j, "created", 0), when, sizeof when);
    printf("  %-7s %-10s %-11s %-22s %-18s %-24.24s %s\n", str_or(j, "id", "?"), str_or(j, "type", "train"),
           str_or(j, "state", "?"), job_progress(j, prog, sizeof prog), str_or(j, "model", "?"), str_or(j, "dataset", "?"),
           strlen(when) > 5 ? when + 5 : when); /* MM-DD HH:MM */
}

#define JOB_HEAD "  %-7s %-10s %-11s %-22s %-18s %-24s %s\n", "job", "type", "state", "progress", "model", "dataset", "created"

static int list_jobs(cli_state *st, const char *state, const char *batch, const char *tag, int all, long limit,
                     const char *heading) {
    req r;
    reply rp;
    char cursor[32] = "";
    long shown = 0;
    int first = 1;
    cli_json_begin_arr("jobs");
    do { /* page after page (the server sends at most 1000 at a time) */
        const nmzp_val *it;
        size_t i;
        long want = limit - shown > 1000 ? 1000 : limit - shown;
        begin(&r, "jobs.list");
        if (state) nmzp_mw_kstr(&r.w, "state", state);
        if (batch) nmzp_mw_kstr(&r.w, "batch", batch);
        if (tag) nmzp_mw_kstr(&r.w, "tag", tag);
        if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
        nmzp_mw_kint(&r.w, "limit", want);
        if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        if (first) { /* the count is of the jobs the filters let through */
            char what[160] = "";
            if (state) snprintf(what, sizeof what, " with state %s", state);
            if (batch) snprintf(what + strlen(what), sizeof what - strlen(what), " in batch %s", batch);
            if (tag) snprintf(what + strlen(what), sizeof what - strlen(what), " tagged %s", tag);
            printf("%s on %s (%lld%s, newest first):\n", heading, cli_remote_where(st), int_or(rp.v, "total", 0),
                   what[0] ? what : " in all");
            printf(JOB_HEAD);
            first = 0;
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) {
            job_line(it->items[i]);
            remote_json_val(NULL, it->items[i]);
        }
        shown += it ? (long)it->n : 0;
        snprintf(cursor, sizeof cursor, "%s", str_or(rp.v, "next", ""));
        if (cursor[0] && shown >= limit) printf("  ... more: --limit N shows more\n");
        reply_free(&rp);
    } while (cursor[0] && shown < limit);
    cli_json_end_arr();
    return 0;
}

/* a job's newest --sample text on one line (line ends shown as such), at most `max` characters of it */
static void sample_line(const nmzp_val *j, const char *indent, size_t max) {
    const nmzp_val *t = nmzp_get(nmzp_get(j, "sample"), "texts");
    const nmzp_val *last = t && t->type == NMZP_ARRAY && t->n ? nmzp_at(t, t->n - 1) : NULL;
    const char *p = last ? nmzp_get_str(last, "text") : NULL;
    size_t k;
    if (!p) return;
    printf("%ssample after epoch %lld: %s", indent, int_or(last, "epoch", 0), str_or(nmzp_get(j, "sample"), "prime", ""));
    for (k = 0; p[k] && k < max; k++) {
        if (p[k] == '\n') printf("%s", cli_char_label('\n', (char[8]){0}, 8));
        else if (p[k] == '\r' || p[k] == '\t') putchar(' ');
        else putchar(p[k]);
    }
    printf("%s\n", p[k] ? " ..." : "");
}

/* how a job was resumed after a restart, and its place in a plan */
static void plan_lines(const nmzp_val *j, const char *indent) {
    const nmzp_val *rs = nmzp_get(j, "resumed"), *sg = nmzp_get(j, "stage");
    if (nmzp_get(sg, "k")) printf("%sstage %lld of %lld of its plan\n", indent, int_or(sg, "k", 0), int_or(sg, "n", 0));
    if (nmzp_get(rs, "epoch")) {
        long long b = int_or(rs, "batch", 0), t = int_or(rs, "times", 1);
        printf("%sresumed after a server restart from its checkpoint: epoch %lld", indent, int_or(rs, "epoch", 0));
        if (b > 0) printf(" after batch %lld", b);
        else printf(" from its start");
        if (t > 1) printf(" (resumed %lld times)", t);
        printf("\n");
    }
}

static int job_op(cli_state *st, const char *op, const char *id, const char *verb) {
    req r;
    reply rp;
    begin(&r, op);
    nmzp_mw_kstr(&r.w, "id", id);
    if (!strcmp(op, "jobs.status") && cli_json_enabled()) { /* --json has every epoch, as "history" */
        nmzp_client *c = remote_client(st);
        nmzp_error ce;
        if (c && (c->connected || nmzp_client_connect(c, &ce) == 0) && nmzp_client_has(c, "job-metrics"))
            nmzp_mw_kbool(&r.w, "history", 1);
    }
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("%s %s:\n", verb, id);
    job_line(rp.v);
    remote_json_val("job", rp.v);
    { /* the details the list leaves out: what it waits for, its error, its batch and tags */
        const nmzp_val *tv = nmzp_get(rp.v, "tags");
        int paused = 0;
        size_t t;
        if (nmzp_bool(nmzp_get(rp.v, "paused"), &paused) && paused) {
            const char *wt = nmzp_get_str(rp.v, "waiting");
            if (wt && !strncmp(wt, "paused: ", 8)) printf("           %s\n", wt); /* the server's: refused for memory, or it failed (2.3.0) */
            else printf("           paused: `jobs resume %s` lets it start\n", id);
        }
        else if (nmzp_get_str(rp.v, "waiting")) printf("           waiting %s\n", nmzp_get_str(rp.v, "waiting"));
        if (nmzp_get(rp.v, "error") && !nmzp_is_nil(nmzp_get(rp.v, "error")))
            printf("           %s: %s\n", str_or(nmzp_get(rp.v, "error"), "name", "?"),
                   str_or(nmzp_get(rp.v, "error"), "message", ""));
        if (nmzp_get_str(rp.v, "batch")) printf("           in batch %s\n", nmzp_get_str(rp.v, "batch"));
        for (t = 0; tv && t < tv->n; t++)
            printf("%s%s%s", t ? "," : "           tags: ", nmzp_str(tv->items[t]) ? nmzp_str(tv->items[t]) : "",
                   t + 1 == tv->n ? "\n" : "");
    }
    if (!strcmp(op, "jobs.status") && nmzp_get(rp.v, "result") && !nmzp_is_nil(nmzp_get(rp.v, "result"))) {
        const nmzp_val *res = nmzp_get(rp.v, "result");
        double loss = 0, su = 0;
        const char *type = str_or(rp.v, "type", "train");
        nmzp_get_num(res, "loss", &loss);
        if (!strcmp(type, "train")) {
            long long bs = int_or(res, "batch_size", 0), acc = int_or(res, "accumulate", 1);
            printf("           result: %lld epoch%s, loss %g", int_or(res, "epochs", 0), CLI_S(int_or(res, "epochs", 0)), loss);
            if (bs > 0 && acc > 1) printf(", batch %lld x %lld = %lld an update", bs, acc, bs * acc);
            printf("\n");
        }
        else if (!strcmp(type, "predict"))
            printf("           result: %lld row%s (`jobs output %s --out FILE` fetches %s)\n", int_or(res, "rows", 0),
                   CLI_S(int_or(res, "rows", 0)), id, int_or(res, "rows", 0) == 1 ? "it" : "them");
        else { /* a cancel's: the groups it finished, of groups_total */
            long long ng = nmzp_get(res, "groups") ? (long long)nmzp_get(res, "groups")->n : 0;
            long long total = int_or(res, "groups_total", ng);
            printf("           result: %lld group%s", ng, CLI_S(ng));
            if (total > ng) printf(" of %lld", total);
            printf(" (`jobs output %s` ranks them)\n", id);
        }
        if (nmzp_get_num(rp.v, "setup_s", &su)) printf("           setup (model and data): %s\n", CLI_DUR(su));
    } else if (!strcmp(op, "jobs.status")) {
        double su = 0;
        if (nmzp_get_num(rp.v, "setup_s", &su))
            printf("           setup (model and data): %s%s\n", CLI_DUR(su),
                   !strcmp(str_or(rp.v, "state", ""), "preparing") ? " so far" : "");
    }
    { /* a running importance job: the groups finished so far, each final (all its repeats) */
        const nmzp_val *pv = nmzp_get(rp.v, "partial"), *gv = nmzp_get(pv, "groups");
        size_t g;
        if (gv && gv->type == NMZP_ARRAY) {
            printf("           groups finished: %lu of %lld, loss increase [95%% interval] over %lld repeat%s "
                   "(`jobs output %s` ranks them):\n",
                   (unsigned long)gv->n, int_or(pv, "groups_total", 0), int_or(pv, "repeats", 0),
                   CLI_S(int_or(pv, "repeats", 0)), id);
            for (g = 0; g < gv->n && g < 40; g++) {
                double d = NAN, c = NAN;
                nmzp_get_num(gv->items[g], "delta", &d);
                nmzp_get_num(gv->items[g], "ci95", &c);
                if (isnan(c)) printf("             %-24.24s %.4g\n", str_or(gv->items[g], "name", "?"), d);
                else printf("             %-24.24s %.4g [%.4g, %.4g]\n", str_or(gv->items[g], "name", "?"), d, d - c, d + c);
            }
            if (gv->n > 40) printf("             ... (%lu more; --json has them all)\n", (unsigned long)gv->n - 40);
        }
    }
    if (nmzp_get_str(rp.v, "output_model")) printf("           trained model: %s\n", nmzp_get_str(rp.v, "output_model"));
    if (nmzp_get_str(rp.v, "from_model")) /* train --as NAME: a copy of this one */
        printf("           copied from: %s\n", nmzp_get_str(rp.v, "from_model"));
    {
        int gone = 0;
        if (nmzp_get_bool(rp.v, "model_gone", &gone) && gone) /* status MODEL no longer lists it */
            printf("           model %s: deleted (or replaced) since; not the model of that name now\n",
                   str_or(rp.v, "model", "?"));
    }
    if (nmzp_get_str(nmzp_get(rp.v, "checkpoint"), "model")) /* the checkpoint's name and epoch */
        printf("           checkpoint: %s (epoch %lld)\n", nmzp_get_str(nmzp_get(rp.v, "checkpoint"), "model"),
               int_or(nmzp_get(rp.v, "checkpoint"), "epoch", 0));
    plan_lines(rp.v, "           ");
    {
        const nmzp_val *t = nmzp_get(nmzp_get(rp.v, "sample"), "texts");
        size_t k;
        for (k = 0; t && t->type == NMZP_ARRAY && k < t->n; k++) /* every sample it kept, the newest last */
            printf("           sample after epoch %lld: %s%s\n", int_or(nmzp_at(t, k), "epoch", 0),
                   str_or(nmzp_get(rp.v, "sample"), "prime", ""), str_or(nmzp_at(t, k), "text", ""));
    }
    printf("           attempt %lld, project %s, owner %s\n", int_or(rp.v, "attempt", 1), str_or(rp.v, "project", "?"),
           str_or(rp.v, "owner", "?"));
    reply_free(&rp);
    return 0;
}

#define JOBS_USAGE                                                                                                     \
    "usage: jobs list [--state S] [--queue-batch B] [--tag T] [--all-projects] [--limit N] | jobs show ID [--follow] | "  \
    "jobs wait ID|MODEL... | jobs cancel|retry|delete ID... | jobs prune [--older-than AGE] [--model M] [--tag T] [--state S] "  \
    "[--dry-run] | jobs output ID [--out FILE] | jobs queue | jobs pause|resume ID | "                                   \
    "jobs move ID --first|--before ID2"

/* the server can do it, or a clear error (an older server) */
static int has_cap(cli_state *st, const char *cap, const char *what) {
    nmzp_client *c = remote_client(st);
    nmzp_error e;
    if (c && !c->connected && nmzp_client_connect(c, &e) != 0)
        return fprintf(stderr, "error: %s: %s\n", cli_remote_where(st), e.message), 0;
    if (c && !nmzp_client_has(c, cap)) {
        char lacks[600];
        cli_server_lacks(st, lacks, sizeof lacks);
        fprintf(stderr, "error: %s cannot do %s (no capability %s: it runs %s)\nhint: update the server%s%s\n",
                cli_remote_where(st), what, cap, cli_server_build(st), cli_verbose() ? "; it lacks: " : "",
                cli_verbose() ? lacks : "");
        return 0;
    }
    return 1;
}

/* job id's state on the server ("queued", "cancelling", ...) into buf; 0, or 1 (nothing said) when it cannot be read */
static int job_state(cli_state *st, const char *id, char *buf, size_t n) {
    req r;
    reply rp;
    int rc = 1;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    if (!remote_call(st, &r, &rp) && nmzp_get_str(rp.v, "state")) {
        snprintf(buf, n, "%s", nmzp_get_str(rp.v, "state"));
        rc = 0;
    }
    reply_free(&rp);
    return rc;
}

/* ids (n of them), each by one(st, id) in turn and reported (one the server refuses, with its reason), each in its
 * own --json block; "K of N WHAT VERB" ("job(s)", "batch(es)") when there are several, and --json's VERB: K and
 * TOTAL: N; the number done */
static int each_id(cli_state *st, int n, char **ids, int (*one)(cli_state *, const char *), const char *what,
                   const char *total, const char *verb) {
    int k, ok = 0;
    for (k = 0; k < n; k++) {
        cli_json_begin_obj(ids[k]);
        ok += !one(st, ids[k]);
        cli_json_end_obj();
    }
    if (n > 1) printf("%d of %d %s %s\n", ok, n, what, verb);
    cli_json_int(verb, ok);
    cli_json_int(total, n);
    return ok;
}

/* jobs cancel: a job the server will not cancel because it has ended is reported with its state (cancelled already,
 * by an earlier job's cancel on its model, counts as cancelled) */
static int cancel_one(cli_state *st, const char *id) {
    req r;
    reply rp;
    char state[24];
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", id);
    if (!remote_call(st, &r, &rp)) {
        printf("Cancelling job %s:\n", id);
        job_line(rp.v);
        remote_json_val("job", rp.v);
        reply_free(&rp);
        return 0;
    }
    if (rp.status == 1 && rp.e.code == NMZP_E_CONFLICT && !job_state(st, id, state, sizeof state)) {
        printf("Job %s has already %s\n", id, !strcmp(state, "interrupted") ? "been interrupted" : state);
        cli_json_str("state", state);
        reply_free(&rp);
        return strcmp(state, "cancelled") != 0;
    }
    return fail_reply(st, &rp);
}

/* jobs cancel ID...: each job cancelled and reported in turn; 0 when afterwards none of them is still queued or
 * running (being stopped is "cancelling") and each was found */
static int cancel_jobs(cli_state *st, int n, char **ids) {
    int k, left = 0;
    each_id(st, n, ids, cancel_one, "job(s)", "jobs", "cancelled");
    for (k = 0; k < n; k++) {
        char state[24];
        if (job_state(st, ids[k], state, sizeof state)) left++;
        else if (strcmp(state, "cancelled") && strcmp(state, "cancelling") && strcmp(state, "succeeded") &&
                 strcmp(state, "failed") && strcmp(state, "interrupted")) {
            fprintf(stderr, "error: job %s is still %s\n", ids[k], state);
            left++;
        }
    }
    return left ? 1 : 0;
}

static int retry_one(cli_state *st, const char *id) { return job_op(st, "jobs.retry", id, "Queued again: job"); }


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

/* jobs prune: the finished jobs (succeeded, failed, cancelled) now, those the filters let through, and the
 * batches they leave empty; --dry-run lists them only */
static int prune_jobs(cli_state *st, const char *older, const char *model, const char *tag, const char *state, int all,
                      int dry) {
    req r;
    reply rp;
    const nmzp_val *d, *b;
    long long age = older ? cli_parse_duration(older) : 0, followed = 0;
    size_t k;
    if (age < 0) return cli_fail("--older-than takes an age: 90m, 72h, 3d (got '%s')", older);
    if (!has_cap(st, "jobs-prune", "jobs prune")) return 1;
    begin(&r, "jobs.prune");
    if (age > 0) nmzp_mw_kint(&r.w, "older_than", age);
    if (model) nmzp_mw_kstr(&r.w, "model", model);
    if (tag) nmzp_mw_kstr(&r.w, "tag", tag);
    if (state) nmzp_mw_kstr(&r.w, "state", state);
    if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    d = nmzp_get(rp.v, "deleted");
    b = nmzp_get(rp.v, "batches");
    nmzp_get_int(rp.v, "followed", &followed);
    printf("%s %lu finished job%s", dry ? "Would delete" : "Deleted", (unsigned long)(d ? d->n : 0),
           CLI_S(d ? d->n : 0));
    if (b && b->n) printf(" and %lu empty batch%s", (unsigned long)b->n, b->n == 1 ? "" : "es");
    printf(" on %s%s\n", cli_remote_where(st), d && d->n ? ":" : ".");
    for (k = 0; d && k < d->n; k++) printf("%s%s", k % 12 ? " " : "  ", nmzp_str(d->items[k]) ? nmzp_str(d->items[k]) : "?");
    if (d && d->n) printf("\n");
    for (k = 0; b && k < b->n; k++) printf("%s%s", k ? " " : "  batches: ", nmzp_str(b->items[k]) ? nmzp_str(b->items[k]) : "?");
    if (b && b->n) printf("\n");
    if (followed > 0) printf("  kept %lld being followed right now\n", followed);
    remote_json_val("pruned", rp.v);
    reply_free(&rp);
    return 0;
}

/* the waiting jobs in the order they start (jobs.list queued + held, by "order") */
typedef struct {
    const nmzp_val *j;
    double order;
} qitem;

static int cmp_qitem(const void *a, const void *b) {
    double x = ((const qitem *)a)->order, y = ((const qitem *)b)->order;
    return x < y ? -1 : x > y;
}

static int jobs_queue(cli_state *st, const char *tag, int all) {
    static const char *const states[2] = {"queued", "held"};
    reply rp[2];
    qitem *q = NULL;
    size_t n = 0, cap = 0, i;
    int s, rc = 0;
    if (!has_cap(st, "job-queue", "jobs queue")) return 1;
    memset(rp, 0, sizeof rp);
    for (s = 0; s < 2; s++) {
        req r;
        const nmzp_val *it;
        begin(&r, "jobs.list");
        nmzp_mw_kstr(&r.w, "state", states[s]);
        if (tag) nmzp_mw_kstr(&r.w, "tag", tag);
        if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (remote_call(st, &r, &rp[s])) {
            rc = fail_reply(st, &rp[s]);
            if (s) reply_free(&rp[0]);
            free(q);
            return rc;
        }
        it = nmzp_get(rp[s].v, "items");
        for (i = 0; it && i < it->n; i++) {
            if (n == cap) {
                qitem *g = realloc(q, (cap = cap ? 2 * cap : 64) * sizeof *q);
                if (!g) {
                    free(q);
                    reply_free(&rp[0]);
                    reply_free(&rp[1]);
                    return cli_fail("out of memory%s", NULL);
                }
                q = g;
            }
            q[n].j = it->items[i];
            if (!nmzp_get_num(it->items[i], "order", &q[n].order)) q[n].order = 0;
            n++;
        }
    }
    qsort(q, n, sizeof *q, cmp_qitem);
    printf("Queue on %s: %zu waiting job%s, in the order they start%s\n", cli_remote_where(st), n, n == 1 ? "" : "s",
           n ? " (each when its model's earlier jobs are done and the limits allow)" : "");
    if (n) {
        printf("  %-3s", "#");
        printf(JOB_HEAD);
    }
    cli_json_begin_arr("queue");
    for (i = 0; i < n; i++) {
        printf("  %-3zu", i + 1);
        job_line(q[i].j);
        remote_json_val(NULL, q[i].j);
    }
    cli_json_end_arr();
    free(q);
    reply_free(&rp[0]);
    reply_free(&rp[1]);
    return 0;
}

/* jobs move ID --first | --before ID2 */
static int jobs_move(cli_state *st, const char *id, const char *before, int first) {
    req r;
    reply rp;
    if (!before == !first) return cli_fail("usage: jobs move ID --first | jobs move ID --before ID2%s", NULL);
    if (!has_cap(st, "job-queue", "jobs move")) return 1;
    begin(&r, "jobs.move");
    nmzp_mw_kstr(&r.w, "id", id);
    if (before) nmzp_mw_kstr(&r.w, "before", before);
    else nmzp_mw_kbool(&r.w, "first", 1);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("Moved job %s %s%s; `jobs queue` shows the order\n", id, before ? "before job " : "first in the queue",
           before ? before : "");
    remote_json_val("job", rp.v);
    reply_free(&rp);
    return 0;
}

static int c_jobs(cli_state *st, int argc, char **argv) {
    const char *state = take(&argc, argv, "--state", 1), *batch = take(&argc, argv, "--queue-batch", 1);
    const char *lim = take(&argc, argv, "--limit", 1), *out = take(&argc, argv, "--out", 1), *tag = take(&argc, argv, "--tag", 1);
    int all = take(&argc, argv, "--all-projects", 0) != NULL, follow = take(&argc, argv, "--follow", 0) != NULL;
    const char *before = take(&argc, argv, "--before", 1);
    int first = take(&argc, argv, "--first", 0) != NULL, dry = take(&argc, argv, "--dry-run", 0) != NULL;
    const char *older = take(&argc, argv, "--older-than", 1), *model = take(&argc, argv, "--model", 1);
    const char *sub = argc > 1 ? argv[1] : "list";
    long limit = lim ? atol(lim) : 50;
    if (!batch) batch = take(&argc, argv, "--batch", 1); /* the older spelling: a queue's batch here, never a mini-batch */
    if (limit < 1) limit = 1;
    if (!strcmp(sub, "list")) return list_jobs(st, state, batch, tag, all, limit, "Jobs");
    if (!strcmp(sub, "queue")) return jobs_queue(st, tag, all);
    if (!strcmp(sub, "prune")) {
        if (argc > 2) return cli_fail("jobs prune takes options only, got '%s'", argv[2]);
        return prune_jobs(st, older, model, tag, state, all, dry);
    }
    if (argc < 3) return cli_fail(JOBS_USAGE "%s", "");
    if (!strcmp(sub, "show") && follow) return remote_jobs_follow(st, argv[2]); /* the progress, live, to the end */
    if (!strcmp(sub, "show")) return job_op(st, "jobs.status", argv[2], "Job");
    if (!strcmp(sub, "cancel")) return cancel_jobs(st, argc - 2, argv + 2);
    if (!strcmp(sub, "retry")) return each_id(st, argc - 2, argv + 2, retry_one, "job(s)", "jobs", "retried") == argc - 2 ? 0 : 1;
    if (!strcmp(sub, "pause") || !strcmp(sub, "resume")) {
        if (!has_cap(st, "job-queue", !strcmp(sub, "pause") ? "jobs pause" : "jobs resume")) return 1;
        return job_op(st, !strcmp(sub, "pause") ? "jobs.pause" : "jobs.resume", argv[2],
                      !strcmp(sub, "pause") ? "Paused job" : "Resumed job");
    }
    if (!strcmp(sub, "move")) return jobs_move(st, argv[2], before, first);
    if (!strcmp(sub, "wait")) return remote_jobs_wait(st, argc - 2, argv + 2);
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 0);
    if (!strcmp(sub, "output")) return remote_jobs_output(st, argv[2], out ? out : argc > 3 ? argv[3] : "-");
    return cli_fail(JOBS_USAGE " (got '%s')", sub);
}

/* ", N held for room in the queue" when a batch has jobs past the queue's limits */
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

/* batch show|cancel B: the batch, then its jobs */
static int batch_show_one(cli_state *st, const char *id) {
    req r;
    reply rp;
    begin(&r, "batches.status");
    nmzp_mw_kstr(&r.w, "id", id);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("Batch %s on %s:\n", id, cli_remote_where(st));
    batch_line(rp.v);
    reply_free(&rp);
    return list_jobs(st, NULL, id, NULL, 0, 1000, "Its jobs");
}

static int batch_cancel_one(cli_state *st, const char *id) {
    req r;
    reply rp;
    begin(&r, "batches.cancel");
    nmzp_mw_kstr(&r.w, "id", id);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    printf("Cancelled the queued and running jobs of batch %s on %s:\n", id, cli_remote_where(st));
    batch_line(rp.v);
    reply_free(&rp);
    return list_jobs(st, NULL, id, NULL, 0, 1000, "Its jobs");
}

#define BATCH_USAGE "usage: batch create [LABEL] | batch list [--limit N] | batch show|cancel|delete B..."

/* batch: a queue's batch of jobs (never the mini-batch size, --batch) */
static int c_batch(cli_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list", *lim = take(&argc, argv, "--limit", 1);
    const char *njobs = take(&argc, argv, "--jobs", 1); /* the jobs it will have; refused whole when they do not fit */
    req r;
    reply rp;
    if (!has_cap(st, "batches", "batch")) return 1;
    if (!strcmp(sub, "create")) {
        long nj = 0;
        if (njobs) {
            char *end;
            nj = strtol(njobs, &end, 10);
            if (*end || nj < 1 || nj > 100000) return cli_fail("--jobs N: the number of jobs the batch will have, 1..100000, not '%s'", njobs);
            if (!has_cap(st, "hold-limits", "batch create --jobs")) return 1;
        }
        begin(&r, "batches.create");
        if (argc > 2) nmzp_mw_kstr(&r.w, "label", argv[2]);
        if (nj) nmzp_mw_kint(&r.w, "jobs", nj);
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
        remote_json_val("batches", it);
        if (nmzp_get_str(rp.v, "next")) printf("  ... more: --limit N shows more\n");
        reply_free(&rp);
        return 0;
    }
    if (argc < 3) return cli_fail(BATCH_USAGE "%s", "");
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 1);
    if (!strcmp(sub, "show"))
        return each_id(st, argc - 2, argv + 2, batch_show_one, "batch(es)", "batches", "shown") == argc - 2 ? 0 : 1;
    if (!strcmp(sub, "cancel"))
        return each_id(st, argc - 2, argv + 2, batch_cancel_one, "batch(es)", "batches", "cancelled") == argc - 2 ? 0 : 1;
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
    remote_json_val("batches", it);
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
    return list_jobs(st, NULL, NULL, NULL, 0, limit > 0 ? limit : 20, "Jobs");
}

/* ---------------------------------------------- datasets, models, server */

static int c_store(cli_state *st, int argc, char **argv, int models) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "list";
    if (!strcmp(sub, "list")) {
        char cursor[80] = "";
        int first = 1;
        cli_json_begin_arr(models ? "models" : "datasets");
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
                remote_json_val(NULL, x);
                fmt_bytes(int_or(x, "size", 0), size, sizeof size);
                fmt_time(int_or(x, models ? "updated" : "created", 0), when, sizeof when);
                if (int_or(x, "expires", 0)) {
                    char t[32];
                    fmt_time(int_or(x, "expires", 0), t, sizeof t);
                    snprintf(exp, sizeof exp, "  expires %s", t);
                }
                if (models) { /* the job that made the current version, when one did */
                    char by[40] = "";
                    if (nmzp_get_str(x, "job")) snprintf(by, sizeof by, "  made by %.24s", nmzp_get_str(x, "job"));
                    printf("  %-28s %-7s v%-4lld %-10s %-14s %s%s%s\n", str_or(x, "name", "?"), str_or(x, "storage", "?"),
                           int_or(x, "version", 0), size, str_or(x, "owner", "?"), when, exp, by);
                }
                else
                    printf("  %-28s %-10s %-10s %-14s %s%s\n", str_or(x, "name", "?"), str_or(x, "format", "?"), size,
                           str_or(x, "owner", "?"), when, exp);
            }
            snprintf(cursor, sizeof cursor, "%s", str_or(rp.v, "next", ""));
            reply_free(&rp);
        } while (cursor[0]);
        cli_json_end_arr();
        return 0;
    }
    if (models && !strcmp(sub, "copy")) { /* a model or a saved version as a new, writable model */
        int over = take(&argc, argv, "--overwrite", 0) != NULL;
        if (argc != 4) return cli_fail("usage: models copy SRC DST [--overwrite] (SRC may be a version, NAME@LABEL)%s", "");
        if (!has_cap(st, "model-copy", "models copy")) return 1;
        begin(&r, "models.copy");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "new_name", argv[3]);
        if (over) nmzp_mw_kbool(&r.w, "overwrite", 1);
        nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        printf("Copied %s to the new model %s on %s\n", argv[2], argv[3], cli_remote_where(st));
        cli_json_str("model", argv[3]);
        cli_json_str("copied_from", argv[2]);
        reply_free(&rp);
        return 0;
    }
    if (models && !strcmp(sub, "grow")) { /* Transformer blocks added, the outputs unchanged: a new version, or --as NEW */
        const char *name, *as;
        long add;
        if (grow_args(&argc, argv, st->remote.model, &name, &add, &as)) return 1;
        if (!has_cap(st, "model-grow", "models grow")) return 1;
        begin(&r, "models.grow");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kint(&r.w, "add", add);
        if (as) {
            nmzp_mw_kstr(&r.w, "new_name", as);
            nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        }
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        if (as) printf("Model %s: %s with %ld block%s added, on %s\n", as, name, add, add == 1 ? "" : "s", cli_remote_where(st));
        else printf("Model %s: %ld block%s added, version %lld on %s\n", name, add, add == 1 ? "" : "s",
                    int_or(nmzp_get(rp.v, "model"), "version", 0), cli_remote_where(st));
        remote_print_summary(rp.v);
        if (!as && !strcmp(st->remote.model, name)) st->remote.fetched = 0; /* the session's model is the new version */
        cli_json_str("model", as ? as : name);
        reply_free(&rp);
        return 0;
    }
    if (models && !strcmp(sub, "rename")) { /* a model with its saved versions; a client model becomes the server's */
        const nmzp_val *rn;
        size_t k, nv = 0, len = strlen(argv[argc > 2 ? 2 : 0]);
        if (argc != 4) return cli_fail("usage: models rename OLD NEW%s", "");
        if (!has_cap(st, "model-rename", "models rename")) return 1;
        begin(&r, "models.rename");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "new_name", argv[3]);
        nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        rn = nmzp_get(rp.v, "renamed");
        for (k = 0; rn && k < rn->n; k++) nv += strchr(str_or(rn->items[k], "to", ""), '@') != NULL;
        printf("Renamed model %s to %s on %s", argv[2], argv[3], cli_remote_where(st));
        if (nv) {
            size_t shown = 0;
            printf(", with its %zu saved version%s (", nv, nv == 1 ? "" : "s");
            for (k = 0; rn && k < rn->n; k++)
                if (strchr(str_or(rn->items[k], "to", ""), '@')) printf("%s%s", shown++ ? ", " : "", str_or(rn->items[k], "to", "?"));
            printf(")");
        }
        printf("; stored on the server\n");
        /* the session's model goes with it: OLD as NEW, OLD@LABEL as NEW@LABEL */
        if (!strncmp(st->remote.model, argv[2], len) && (!st->remote.model[len] || st->remote.model[len] == '@')) {
            char now[sizeof st->remote.model];
            snprintf(now, sizeof now, "%s%s", argv[3], st->remote.model + len);
            snprintf(st->remote.model, sizeof st->remote.model, "%s", now);
            st->remote.fetched = 0;
        }
        cli_json_str("model", argv[3]);
        remote_json_val("renamed", rn);
        reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete") && argc > 2) {
        /* NAME deletes the model and its saved versions, NAME@LABEL one version, --latest only the current
         * model, which continues from its newest version */
        int i, rc = 0, latest = models && take(&argc, argv, "--latest", 0) != NULL;
        char restored[8][2][80];
        int nrestored = 0;
        if (argc < 3) return cli_fail("usage: models delete [--latest] NAME...%s", "");
        if (latest && !has_cap(st, "model-delete", "models delete --latest")) return 1;
        cli_json_begin_arr("deleted");
        for (i = 2; i < argc; i++) {
            const nmzp_val *d;
            const char *from;
            begin(&r, models ? "models.delete" : "datasets.delete");
            nmzp_mw_kstr(&r.w, "name", argv[i]);
            if (latest) nmzp_mw_kbool(&r.w, "latest", 1);
            if (remote_call(st, &r, &rp)) {
                rc = fail_reply(st, &rp);
                continue;
            }
            d = models ? nmzp_get(rp.v, "deleted") : NULL;
            from = models ? nmzp_get_str(rp.v, "restored_from") : NULL;
            if (from) {
                printf("Model %s now continues from %s (the version stays).\n", argv[i], from);
                if (nrestored < 8) {
                    snprintf(restored[nrestored][0], 80, "%s", argv[i]);
                    snprintf(restored[nrestored][1], 80, "%s", from);
                    nrestored++;
                }
            } else if (d && d->n > 1) {
                size_t k;
                printf("Deleted model %s and its %u saved version%s in %s.\n", argv[i], (unsigned)(d->n - 1),
                       d->n == 2 ? "" : "s", remote_project(st));
                for (k = 0; k < d->n && cli_verbose(); k++)
                    if (nmzp_str(d->items[k]) && strcmp(nmzp_str(d->items[k]), argv[i]))
                        printf("  %s\n", nmzp_str(d->items[k]));
            } else {
                printf("Deleted %s %s in %s.\n", models ? "model" : "dataset", argv[i], remote_project(st));
            }
            if (d) {
                size_t k;
                for (k = 0; k < d->n; k++)
                    if (nmzp_str(d->items[k])) cli_json_str(NULL, nmzp_str(d->items[k]));
            } else if (!from) {
                cli_json_str(NULL, argv[i]);
            }
            if (models && !from && !strcmp(argv[i], st->remote.model)) st->remote.model[0] = '\0';
            reply_free(&rp);
        }
        cli_json_end_arr();
        if (nrestored) {
            int k;
            cli_json_begin_arr("restored");
            for (k = 0; k < nrestored; k++) {
                cli_json_begin_obj(NULL);
                cli_json_str("model", restored[k][0]);
                cli_json_str("from", restored[k][1]);
                cli_json_end_obj();
            }
            cli_json_end_arr();
        }
        return rc;
    }
    if (!models && !strcmp(sub, "derive")) { /* a new dataset from an old one and a column file */
        const char *from = take(&argc, argv, "--from", 1), *file = take(&argc, argv, "--columns-file", 1);
        const char *tfile = take(&argc, argv, "--targets-file", 1); /* the same, by the name of what it usually holds */
        char *data;
        size_t n = 0;
        if (!file) file = tfile;
        if (argc != 3 || !from || !file)
            return cli_fail("usage: datasets derive NEW --from OLD --columns-file FILE.csv (--targets-file is the same)%s", "");
        if (!has_cap(st, "datasets-derive", "datasets derive")) return 1;
        if (!(data = cli_read_file(file, &n))) return cli_fail("cannot read %s", file);
        begin(&r, "datasets.derive");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "from", from);
        if (upload(st, &r, data, n, &rp)) {
            free(data);
            return fail_reply(st, &rp);
        }
        free(data);
        {
            const nmzp_val *ad = nmzp_get(rp.v, "added"), *rr = nmzp_get(rp.v, "replaced");
            size_t k;
            printf("Dataset %s: %s with %lld row(s);", argv[2], from, int_or(rp.v, "rows", 0));
            if (rr && rr->n) {
                printf(" replaced");
                for (k = 0; k < rr->n; k++) printf("%s %s", k ? "," : "", nmzp_str(rr->items[k]) ? nmzp_str(rr->items[k]) : "?");
                printf(ad && ad->n ? ";" : "");
            }
            if (ad && ad->n) {
                printf(" added");
                for (k = 0; k < ad->n; k++) printf("%s %s", k ? "," : "", nmzp_str(ad->items[k]) ? nmzp_str(ad->items[k]) : "?");
            }
            printf(" (%s is unchanged)\n", from);
            cli_json_str("dataset", argv[2]);
            cli_json_str("from", from);
            cli_json_int("rows", int_or(rp.v, "rows", 0));
            remote_json_val("added", ad);
            remote_json_val("replaced", rr);
        }
        reply_free(&rp);
        return 0;
    }
    if (!models && !strcmp(sub, "upload")) { /* data on the server without a job */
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
            /* the file's object first: the upload writes its figures (upload_bytes, upload_wire_bytes) in it,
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
    return cli_fail(models ? "usage: models list | models copy SRC DST | models rename OLD NEW | models delete [--latest] NAME...%s"
                           : "usage: datasets list | datasets upload FILE... | datasets derive NEW --from OLD --columns-file FILE | "
                             "datasets delete NAME...%s", "");
}

/* an uptime for people: 45 s, 12 min, 3 h 5 min, 2 d 4 h */
/* the limits that bound what this user does: those in force for them, when set */
static int user_limit(const char *k) {
    static const char *const keys[] = {"quota_mb", "max_concurrent_jobs", "max_queued_jobs", "max_epochs",
                                       "gpu_minutes_per_day", "max_keep_alive_minutes", NULL};
    int i;
    for (i = 0; keys[i]; i++)
        if (!strcmp(k, keys[i])) return 1;
    return 0;
}

/* show server for a user: version, status, their role and storage, the limits that bind them; --full, or an
 * admin: everything (show_server_full) */
static int show_server_full(cli_state *st);
static int show_server(cli_state *st) {
    req r;
    reply rp;
    const nmzp_val *u, *set;
    char up[48], used[32];
    int admin = 0;
    size_t i;
    long long usage = -1;
    if (cli_full()) return show_server_full(st);
    begin(&r, "server.info");
    if (st->remote.project[0]) nmzp_mw_kstr(&r.w, "project", st->remote.project);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    u = nmzp_get(rp.v, "user");
    nmzp_get_bool(u, "admin", &admin);
    if (admin) {
        reply_free(&rp);
        return show_server_full(st);
    }
    printf("%s %s, up %s\n", str_or(rp.v, "name", "?"), str_or(rp.v, "version", "?"),
           cli_fmt_duration((double)int_or(rp.v, "uptime_s", 0), up, sizeof up));
    printf("You: %s", str_or(u, "name", "?"));
    if (nmzp_get_str(u, "role")) printf(", %s in project %s", str_or(u, "role", "?"), str_or(u, "role_project", "?"));
    if (nmzp_get(u, "usage")) {
        usage = int_or(u, "usage", 0);
        fmt_bytes(usage, used, sizeof used);
        printf(", %s stored", used);
    }
    printf("\n");
    cli_json_str("server", str_or(rp.v, "name", "?"));
    cli_json_str("version", str_or(rp.v, "version", "?"));
    cli_json_int("uptime_s", int_or(rp.v, "uptime_s", 0));
    cli_json_str("user", str_or(u, "name", "?"));
    if (nmzp_get_str(u, "role")) cli_json_str("role", nmzp_get_str(u, "role"));
    if (usage >= 0) cli_json_int("usage_bytes", usage);
    reply_free(&rp);
    begin(&r, "server.capabilities");
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    set = nmzp_get(nmzp_get(rp.v, "settings"), "values");
    {
        int shown = 0;
        cli_json_begin_obj("limits");
        for (i = 0; set && i < set->n; i++) {
            const char *k = set->items[i]->key;
            long long v;
            if (!user_limit(k) || !nmzp_int(nmzp_get(set->items[i], "value"), &v) || v <= 0) continue; /* 0: none */
            printf("%s %s %lld", shown++ ? "," : "Limits:", k, v);
            cli_json_int(k, v);
        }
        cli_json_end_obj();
        if (shown) printf("\n");
    }
    reply_free(&rp);
    return 0;
}

static int show_server_full(cli_state *st) {
    req r;
    reply rp;
    const nmzp_val *lim, *au, *caps, *set;
    size_t i;
    begin(&r, "server.info");
    if (st->remote.project[0]) nmzp_mw_kstr(&r.w, "project", st->remote.project);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    { /* the builds: an older server names none */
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
        printf("You: %s (%s%s%s), default project %s%s%s%s%s\n", str_or(u, "name", "?"), str_or(u, "auth", "?"),
               nmzp_get_str(u, "token") ? ", token " : "", str_or(u, "token", ""), str_or(u, "project", "?"),
               nmzp_get_str(u, "role") ? "; " : "", str_or(u, "role", ""), nmzp_get_str(u, "role") ? " in " : "",
               str_or(u, "role_project", ""));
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
    { /* the datasets its jobs and requests hold, and the memory available for more */
        const nmzp_val *dm = nmzp_get(rp.v, "datasets");
        if (dm && dm->type == NMZP_MAP) {
            double mb = 0, peak = 0, avail = 0;
            long long held = int_or(dm, "held", 0);
            nmzp_get_num(dm, "mb", &mb);
            nmzp_get_num(dm, "peak_mb", &peak);
            nmzp_get_num(dm, "available_mb", &avail);
            printf("Datasets in memory: %.1f MiB in %lld job%s or request%s now (at most %.1f MiB so far); %.1f MiB "
                   "available for more (a model or a dataset is measured against it before it is made)\n",
                   mb, held, CLI_S(held), CLI_S(held), peak, avail);
            cli_json_num("datasets_mb", mb);
        }
    }
    { /* the models it keeps loaded for inference (its model cache) */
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

/* status [MODEL]: the model's jobs on the server, oldest first: each stage's dataset, its state, its progress
 * and, for the one running, the time left at the pace so far */
static int c_status(cli_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *model = argc > 1 ? argv[1] : st->remote.model;
    const nmzp_val *it;
    const nmzp_val *mine[256];
    int n = 0, i, stage = 0;
    if (!model || !model[0]) return cli_fail("usage: status [MODEL] (the current model by default)%s", NULL);
    begin(&r, "jobs.list");
    nmzp_mw_kint(&r.w, "limit", 1000);
    if (remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    it = nmzp_get(rp.v, "items");
    for (i = 0; it && i < (int)it->n && n < 256; i++) { /* newest first: kept, then printed oldest first */
        int gone = 0; /* a job of a model of that name deleted (or replaced) since: not this model's */
        nmzp_get_bool(it->items[i], "model_gone", &gone);
        if (!gone && !strcmp(str_or(it->items[i], "model", ""), model)) mine[n++] = it->items[i];
    }
    printf("Model %s on %s: %d job%s\n", model, cli_remote_where(st), n, n == 1 ? "" : "s");
    if (n) printf("  %-7s %-7s %-10s %-10s %-24s %-11s %s\n", "stage", "job", "type", "version", "dataset", "state", "progress");
    cli_json_str("model", model);
    cli_json_begin_arr("stages");
    for (i = n - 1; i >= 0; i--) {
        const nmzp_val *j = mine[i], *sg = nmzp_get(j, "stage");
        const char *state = str_or(j, "state", "?"), *type = str_or(j, "type", "train");
        const char *saved = nmzp_get_str(j, "version_saved"), *at = saved ? strchr(saved, '@') : NULL;
        long long done = int_or(j, "done", 0), total = int_or(j, "total", 0);
        double el = 0;
        char prog[64], num[24] = "-";
        if (!strcmp(type, "train")) ++stage;
        if (nmzp_get(sg, "k")) snprintf(num, sizeof num, "%lld/%lld", int_or(sg, "k", 0), int_or(sg, "n", 0)); /* of its plan */
        else if (!strcmp(type, "train")) snprintf(num, sizeof num, "%d", stage);
        nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &el);
        printf("  %-7s %-7s %-10s %-10s %-24.24s %-11s %s\n", num, str_or(j, "id", "?"), type, at ? at : "-",
               str_or(j, "dataset", "?"), state, job_progress(j, prog, sizeof prog));
        if (!cli_json_enabled()) {
            const nmzp_val *rs = nmzp_get(j, "resumed");
            if (nmzp_get(rs, "epoch")) printf("         resumed at epoch %lld\n", int_or(rs, "epoch", 0));
            sample_line(j, "         ", 100);
        }
        cli_json_begin_obj(NULL);
        if (nmzp_get_str(j, "version_saved")) cli_json_str("version_saved", nmzp_get_str(j, "version_saved"));
        cli_json_str("job", str_or(j, "id", "?"));
        cli_json_str("type", type);
        cli_json_str("dataset", str_or(j, "dataset", "?"));
        cli_json_str("state", state);
        cli_json_int("done", done);
        cli_json_int("total", total);
        cli_json_num("elapsed_s", el);
        cli_json_end_obj();
    }
    cli_json_end_arr();
    reply_free(&rp);
    return 0;
}

static int is_server_word(int argc, char **argv) {
    static const char *const words[] = {"user", "grant", "revoke", "project", "quota", "retention", "settings",
                                        "token", "jobs", "batch", "datasets", "models", "status", "release", NULL};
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
    if (!strcmp(c, "user") || !strcmp(c, "users")) return c_user(st, argc, argv);
    if (!strcmp(c, "grant")) return c_grant(st, argc, argv, 0);
    if (!strcmp(c, "revoke")) return c_grant(st, argc, argv, 1);
    if (!strcmp(c, "project")) return c_project(st, argc, argv);
    if (!strcmp(c, "quota") || !strcmp(c, "retention") || !strcmp(c, "settings")) return c_settings(st, argc, argv, c);
    if (!strcmp(c, "token")) return c_token(st, argc, argv);
    if (!strcmp(c, "jobs")) return c_jobs(st, argc, argv);
    if (!strcmp(c, "batch")) return c_batch(st, argc, argv);
    if (!strcmp(c, "status")) return c_status(st, argc, argv);
    if (!strcmp(c, "datasets")) return c_store(st, argc, argv, 0);
    return c_store(st, argc, argv, 1);
}

/* models copy SRC DST, locally: a model file as a new one (its optimizer state too), checked as it is read */
static int local_models_copy(int argc, char **argv) {
    int over = take(&argc, argv, "--overwrite", 0) != NULL;
    long long size, mtime;
    if (argc != 4) return cli_fail("usage: models copy SRC.nmz DST.nmz [--overwrite]%s", "");
    if (!over && !cli_file_stamp(argv[3], &size, &mtime))
        return cli_fail("%s exists (--overwrite replaces it)", argv[3]);
    if (nmz_file_copy(argv[2], argv[3], 0) != NMZ_OK) return cli_lib_fail("models copy");
    printf("Copied %s to the new model %s\n", argv[2], argv[3]);
    cli_json_file(argv[3]);
    return 0;
}

/* models grow [FILE] --add N [--as NEW], locally: the file grown in place, or written as NEW (FILE as it was); the
 * session's model, when it is FILE, is the grown one after */
static int local_models_grow(cli_state *st, int argc, char **argv) {
    const char *src, *as;
    long add;
    long long size, mtime;
    int session;
    nmz_net *net = NULL;
    if (grow_args(&argc, argv, st->path, &src, &add, &as)) return 1;
    if (as && !cli_file_stamp(as, &size, &mtime)) return cli_fail("%s exists", as);
    session = st->net && st->path && !strcmp(src, st->path);
    if (session && st->dirty) return cli_fail("the model has changes not saved: `save` first%s", "");
    if (nmz_net_load(&net, src) != NMZ_OK) return cli_lib_fail(src);
    if (nmz_net_grow(net, (int)add) != NMZ_OK || nmz_net_save(net, as ? as : src) != NMZ_OK) {
        nmz_net_free(net);
        return cli_lib_fail("models grow");
    }
    if (as) printf("Model %s: %s with %ld block%s added\n", as, src, add, add == 1 ? "" : "s");
    else printf("Model %s: %ld block%s added\n", src, add, add == 1 ? "" : "s");
    cli_print_net_summary(net);
    cli_json_file(as ? as : src);
    if (session && !as) cli_replace_net(st, net, src);
    else nmz_net_free(net);
    return 0;
}

int cmd_server_local(cli_state *st, int argc, char **argv, int *handled) {
    *handled = is_server_word(argc, argv);
    if (!*handled) return 0;
    if (argc > 1 && !strcmp(argv[0], "models") && !strcmp(argv[1], "copy")) return local_models_copy(argc, argv);
    if (argc > 1 && !strcmp(argv[0], "models") && !strcmp(argv[1], "grow")) return local_models_grow(st, argc, argv);
    fprintf(stderr,
            "error: `%s%s%s` is a neuromz-server's command; this is local mode\nhint: --profile NAME (a profile with a "
            "host), or --host HOST with --token or --user\n",
            argv[0], argc > 1 ? " " : "", argc > 1 ? argv[1] : "");
    return 1;
}
