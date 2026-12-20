/* cmd_chat.c — `chat`: a conversation with a text model (characters or byte-level BPE tokens), on this computer
 * or on a server (the same conversation, the same output).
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
 * with room for the answer; older turns are dropped (and said so).
 *
 * The answer is printed as it is generated. A generation session keeps the model's attention cache between
 * turns (here, or on the server: chat.open, chat.turn, chat.close), so a turn encodes only the text that is new
 * since the last one. */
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

static int append(char **p, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap : 64;
        char *q;
        while (c < *len + n + 1) c *= 2;
        if (!(q = realloc(*p, c))) return 1;
        *p = q;
        *cap = c;
    }
    memcpy(*p + *len, s, n);
    *len += n;
    (*p)[*len] = '\0';
    return 0;
}

int cli_chat_piece(void *user, const char *p, size_t n) {
    cli_answer *a = (cli_answer *)user;
    size_t i;
    for (i = 0; i < n && !a->oom; i++) {
        char c = p[i];
        int space = c == ' ' || c == '\n' || c == '\r';
        if (!a->started && (c == ' ' || c == '\n')) continue;
        a->started = 1;
        if (space) {
            a->oom = append(&a->held, &a->n_held, &a->cap_held, &c, 1);
            continue;
        }
        if (a->n_held) {
            fwrite(a->held, 1, a->n_held, stdout);
            a->oom = append(&a->text, &a->len, &a->cap, a->held, a->n_held);
            a->n_held = 0;
        }
        putchar(c);
        a->oom |= append(&a->text, &a->len, &a->cap, &c, 1);
    }
    fflush(stdout);
    return a->oom; /* out of memory: the generation stops */
}

int cmd_chat(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const char *stops[1];
    const nmz_bpe *b;
    format f;
    turn *t = NULL;
    int n = 0, cap = 0, i, n_say = 0, rc = 0, ctx, turned = 0, remote = st->remote.active;
    const char **say = NULL;
    uint64_t seed = 1;
    long v;
    double d;
    char sid[40] = ""; /* a server's chat session */
    if (!cli_need_net(st)) return 1; /* on a server: the model's structure, fetched (its format, tokenizer) */
    b = nmz_net_tokenizer(st->net);
    if ((!b && !nmz_net_vocab(st->net)) || !nmz_net_is_sequence(st->net))
        return cli_fail("chat needs a text model (new text ..., or an imported model)%s", NULL);
    if (nmz_net_generate_check(st->net) != NMZ_OK) return cli_fail("%s", nmz_last_error());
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
    if (remote ? cli_remote_chat_open(st, sid, sizeof sid) != 0
               : !st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
        if (!remote) cli_lib_fail("chat");
        free(say);
        return 1;
    }
    if (st->interactive && !n_say) {
        printf("Chat with the model (");
        if (ctx > 0) printf("context %d %s, ", ctx, b ? "tokens" : "characters");
        printf("temperature %g, top-k %d). /reset starts over, /quit or Ctrl-D ends.\n", (double)g.temperature, g.top_k);
    }
    for (i = 0;; i++) {
        char *line = NULL, *prompt = NULL;
        int from = 0, reused = 0, failed;
        cli_answer a;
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
            n = 0; /* the next prompt shares nothing with the cache: it is encoded anew */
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
        memset(&a, 0, sizeof a);
        fputs(f.agent, stdout); /* the answer follows as it is generated */
        fflush(stdout);
        if (remote) {
            failed = cli_remote_chat_turn(st, sid, &g, &a, &reused);
        } else {
            char *out = NULL;
            g.on_text = cli_chat_piece;
            g.user = &a;
            failed = nmz_gen_session_generate(st->gen, &g, &out, NULL) != NMZ_OK;
            free(out);
            reused = nmz_gen_session_reused(st->gen);
            if (failed) { /* a character the model does not know, say */
                printf("\n");
                fflush(stdout); /* the answer's line ends before the message */
                cli_lib_fail("chat");
            }
        }
        free(a.held);
        if (failed || a.oom) {
            if (!failed) cli_fail("out of memory%s", NULL);
            free(a.text);
            free(prompt);
            free(line);
            rc = 1;
            if (n_say || !st->interactive) break;
            continue;
        }
        printf("\n");
        fflush(stdout);
        if (!a.text) a.text = cli_strdup("");
        cli_timing("chat: %d positions of the prompt from the session's cache", reused);
        if (!turned) cli_json_begin_arr("turns"); /* --json: {user, agent, cached} per turn */
        cli_json_begin_obj(NULL);
        cli_json_str("user", line);
        cli_json_str("agent", a.text ? a.text : "");
        cli_json_int("cached", reused);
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
                free(a.text);
                rc = cli_fail("out of memory%s", NULL);
                break;
            }
            t = p;
            cap = c2;
        }
        t[n].user = line;
        t[n].agent = a.text;
        n++;
        free(prompt);
    }
    if (turned) cli_json_end_arr();
    if (remote) cli_remote_chat_close(st, sid);
    turns_free(t, n);
    free(t);
    free(say);
    return rc;
}
