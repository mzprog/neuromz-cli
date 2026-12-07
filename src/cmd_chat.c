/* cmd_chat.c — `chat`: a conversation with a text model (characters or byte-level BPE tokens), in local mode.
 *
 * The turn format is data stored with the model: a user prefix and an agent prefix (`new ... --chat-user TEXT
 * --chat-agent TEXT`, or `set chat-user TEXT`, `set chat-agent TEXT`). Every turn the program writes the history,
 *
 *     USER first line \n AGENT first answer \n
 *     USER this line \n AGENT
 *
 * and the model continues with its length and temperature. Its answer ends at the model's end text, at the next
 * user prefix (cut there), or after the length. An answer is followed by a newline in the history unless it ends
 * with one or the user prefix starts with one. The history keeps the newest turns that fit the context window
 * with room for the answer; older turns are dropped (and said so). */
#include "cli.h"

#include <stdlib.h>
#include <string.h>

typedef struct turn {
    char *user, *agent;
} turn;

typedef struct format {
    const char *user, *agent; /* the model's prefixes */
} format;

static void turns_free(turn *t, int n) {
    int i;
    for (i = 0; i < n; i++) {
        free(t[i].user);
        free(t[i].agent);
    }
}

/* the newline after an answer, unless the answer or the next user prefix brings one */
static const char *after_answer(const format *f, const char *answer) {
    size_t n = strlen(answer);
    return (n && answer[n - 1] == '\n') || f->user[0] == '\n' ? "" : "\n";
}

/* the prompt for turns[from..n) and the new line */
static char *build_prompt(const format *f, const turn *t, int from, int n, const char *line) {
    size_t len = strlen(f->user) + strlen(line) + strlen(f->agent) + 4, at = 0;
    int i;
    char *p;
    for (i = from; i < n; i++) len += strlen(f->user) + strlen(t[i].user) + strlen(f->agent) + strlen(t[i].agent) + 4;
    if (!(p = malloc(len))) return NULL;
    for (i = from; i < n; i++)
        at += (size_t)snprintf(p + at, len - at, "%s%s\n%s%s%s", f->user, t[i].user, f->agent, t[i].agent,
                               after_answer(f, t[i].agent));
    snprintf(p + at, len - at, "%s%s\n%s", f->user, line, f->agent);
    return p;
}

/* the prompt's length in the model's units: BPE tokens, or characters */
static size_t count_units(const nmz_bpe *b, const char *s) {
    int *ids = NULL;
    size_t n = 0;
    if (!b) {
        for (; *s; s++) n += ((unsigned char)*s & 0xC0) != 0x80; /* UTF-8 characters */
        return n;
    }
    if (nmz_bpe_encode(b, s, strlen(s), 1, &ids, &n) != NMZ_OK) return (size_t)-1;
    free(ids);
    return n;
}

/* the answer without the spaces and newlines around it */
static char *trim_answer(char *s) {
    size_t n;
    char *a = s;
    while (*a == ' ' || *a == '\n') a++;
    if (a != s) memmove(s, a, strlen(a) + 1);
    n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == ' ' || s[n - 1] == '\r')) s[--n] = '\0';
    return s;
}

int cmd_chat(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const char *stops[1];
    const nmz_bpe *b;
    format f;
    turn *t = NULL;
    int n = 0, cap = 0, i, n_say = 0, rc = 0, ctx, turned = 0;
    const char **say = NULL;
    uint64_t seed = 1;
    long v;
    double d;
    if (!cli_need_net(st)) return 1;
    b = nmz_net_tokenizer(st->net);
    if ((!b && !nmz_net_vocab(st->net)) || !nmz_net_is_sequence(st->net))
        return cli_fail("chat needs a text model (new text ..., or an imported model)%s", NULL);
    f.user = nmz_net_chat_user(st->net);
    f.agent = nmz_net_chat_agent(st->net);
    if (!f.user || !f.agent)
        return cli_fail("this model has no chat format: chat writes each turn as a user prefix, your line and an agent "
                        "prefix, in the format the model was trained on. Set both, e.g.\n"
                        "       set chat-user \"User said:\\n\" chat-agent \"Agent said:\\n\"\n"
                        "       (then save; new text ... --chat-user TEXT --chat-agent TEXT sets them at creation)%s",
                        "");
    g = nmz_net_gen_opts(st->net); /* the model's length, temperature (0.7) and end, as generate's */
    g.top_k = 40;
    stops[0] = f.user; /* the next user prefix ends a turn too (cut there) */
    g.stops = stops;
    g.n_stops = 1;
    g.stop_at_end = 1;
    say = calloc((size_t)argc + 1, sizeof *say);
    if (!say) return cli_fail("out of memory%s", NULL);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (strcmp(a, "--say") && strcmp(a, "--length") && strcmp(a, "--temperature") && strcmp(a, "--top-k") &&
            strcmp(a, "--seed")) { /* every option of chat takes a value: name an unknown one as such */
            free(say);
            return cli_fail("unknown option '%s' for chat (see `help chat`)", a);
        }
        if (!(val = cli_opt_value(argc, argv, &i))) {
            free(say);
            return 1;
        }
        if (!strcmp(a, "--say")) say[n_say++] = val; /* a scripted turn (repeatable): no reading from stdin */
        else if (!strcmp(a, "--length")) {
            if (!cli_parse_int(val, 1, 100000, &v)) rc = cli_fail("--length needs a positive integer, got '%s'", val);
            else g.length = (int)v;
        } else if (!strcmp(a, "--temperature")) {
            if (!cli_parse_double(val, &d) || d <= 0) rc = cli_fail("--temperature must be > 0, got '%s'", val);
            else g.temperature = (float)d;
        } else if (!strcmp(a, "--top-k")) {
            if (!cli_parse_int(val, 0, 1000000, &v)) rc = cli_fail("--top-k needs an integer >= 0, got '%s'", val);
            else g.top_k = (int)v;
        } else if (!cli_parse_u64(val, &seed)) { /* --seed */
            rc = cli_fail("--seed needs a non-negative integer, got '%s'", val);
        }
        if (rc) {
            free(say);
            return rc;
        }
    }
    if (g.length <= 0) {
        free(say);
        return cli_fail("no output length: set length N, or chat ... --length N%s", "");
    }
    ctx = nmz_net_context_length(st->net); /* 0: no window (a recurrent model) */
    if (st->interactive && !n_say) {
        printf("Chat with the model (");
        if (ctx > 0) printf("context %d %s, ", ctx, b ? "tokens" : "characters");
        printf("temperature %g, top-k %d). /reset starts over, /quit or Ctrl-D ends.\n", (double)g.temperature, g.top_k);
    }
    for (i = 0;; i++) {
        char *line = NULL, *prompt = NULL, *answer = NULL;
        int from = 0;
        if (n_say) {
            if (i >= n_say) break;
            line = cli_strdup(say[i]);
            printf("%s%s\n", f.user, line ? line : ""); /* the turn as the model reads it */
        } else {
            if (st->interactive) {
                fputs(f.user, stdout);
                fflush(stdout);
            }
            if (!(line = cli_read_line(stdin))) break;
            if (!st->interactive) printf("%s%s\n", f.user, line);
        }
        fflush(stdout); /* the line before any message about it */
        if (!line) {
            rc = cli_fail("out of memory%s", NULL);
            break;
        }
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) {
            free(line);
            break;
        }
        if (!strcmp(line, "/reset")) {
            turns_free(t, n);
            n = 0;
            printf("(a new conversation)\n");
            free(line);
            continue;
        }
        /* the newest turns that leave room for the answer in the context window
         * (a third of the window at most: answers longer than that slide the window) */
        for (;;) {
            size_t nu, room = (size_t)(g.length < ctx / 3 ? g.length : ctx / 3);
            free(prompt);
            if (!(prompt = build_prompt(&f, t, from, n, line))) break;
            nu = count_units(b, prompt);
            if (ctx <= 0 || nu == (size_t)-1 || nu + room <= (size_t)ctx || from >= n) break;
            from++;
        }
        if (!prompt) {
            free(line);
            rc = cli_fail("out of memory%s", NULL);
            break;
        }
        if (from > 0) printf("(the %d oldest turn%s no longer fit the context window: dropped)\n", from, from > 1 ? "s" : "");
        if (ctx > 0 && count_units(b, prompt) >= (size_t)ctx) {
            fprintf(stderr, "error: this line alone does not fit the context window (%d %s)\n", ctx,
                    b ? "tokens" : "characters");
            free(prompt);
            free(line);
            rc = 1;
            continue;
        }
        g.prime = prompt;
        g.seed = seed + (uint64_t)i;
        if (ctx > 0) g.context = ctx;
        if (nmz_net_generate(st->net, &g, &answer, NULL) != NMZ_OK) { /* a character the model does not know, say */
            cli_lib_fail("chat");
            free(prompt);
            free(line);
            rc = 1;
            if (n_say || !st->interactive) break;
            continue;
        }
        trim_answer(answer);
        printf("%s%s\n", f.agent, answer);
        fflush(stdout);
        if (!turned) cli_json_begin_arr("turns"); /* --json: {user, agent} per turn */
        cli_json_begin_obj(NULL);
        cli_json_str("user", line);
        cli_json_str("agent", answer);
        cli_json_end_obj();
        turned = 1;
        if (from > 0) { /* forget what no longer fits */
            turns_free(t, from);
            memmove(t, t + from, (size_t)(n - from) * sizeof *t);
            n -= from;
        }
        if (n == cap) {
            int c2 = cap ? cap * 2 : 8;
            turn *p = realloc(t, (size_t)c2 * sizeof *t);
            if (!p) {
                free(prompt);
                free(line);
                free(answer);
                rc = cli_fail("out of memory%s", NULL);
                break;
            }
            t = p;
            cap = c2;
        }
        t[n].user = line;
        t[n].agent = answer;
        n++;
        free(prompt);
    }
    if (turned) cli_json_end_arr();
    turns_free(t, n);
    free(t);
    free(say);
    return rc;
}
