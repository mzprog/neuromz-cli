/* cmd_chat.c — `chat`: a conversation with a text model that has a byte-level
 * BPE tokenizer, in local mode.
 *
 * The dialogue format is the one the fine-tuning data is written in:
 *
 *     <|endoftext|>User: first question
 *     Assistant: first answer
 *     User: second question
 *     Assistant: second answer<|endoftext|>
 *
 * Every turn the program writes the history in that format and ends it with
 * "User: <your line>\nAssistant:", the model continues, and its answer ends
 * at the end of its turn: when it starts the next "\nUser:" (cut there), when
 * it writes <|endoftext|>, or after --length tokens. The history keeps the
 * newest turns that fit the model's context window together with room for
 * the answer; older turns are dropped (and said so). */
#include "cli.h"

#include <stdlib.h>
#include <string.h>

typedef struct turn {
    char *user, *assistant;
} turn;

static void turns_free(turn *t, int n) {
    int i;
    for (i = 0; i < n; i++) {
        free(t[i].user);
        free(t[i].assistant);
    }
}

/* the prompt for turns[from..n) and the new question */
static char *build_prompt(const turn *t, int from, int n, const char *question) {
    size_t len = 32 + strlen(question), at = 0;
    int i;
    char *p;
    for (i = from; i < n; i++) len += strlen(t[i].user) + strlen(t[i].assistant) + 32;
    if (!(p = malloc(len))) return NULL;
    at += (size_t)snprintf(p + at, len - at, "<|endoftext|>");
    for (i = from; i < n; i++) at += (size_t)snprintf(p + at, len - at, "User: %s\nAssistant: %s\n", t[i].user, t[i].assistant);
    snprintf(p + at, len - at, "User: %s\nAssistant:", question);
    return p;
}

static size_t count_tokens(const nmz_bpe *b, const char *s) {
    int *ids = NULL;
    size_t n = 0;
    if (nmz_bpe_encode(b, s, strlen(s), 1, &ids, &n) != NMZ_OK) return (size_t)-1;
    free(ids);
    return n;
}

static char *trim_reply(char *s) {
    size_t n;
    char *a = s;
    while (*a == ' ') a++;
    if (a != s) memmove(s, a, strlen(a) + 1);
    n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == ' ' || s[n - 1] == '\r')) s[--n] = '\0';
    return s;
}

int cmd_chat(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const char *stops[2];
    const nmz_bpe *b;
    turn *t = NULL;
    int n = 0, cap = 0, i, n_say = 0, rc = 0, ctx, turned = 0;
    const char **say = NULL;
    uint64_t seed = 1;
    long v;
    double d;
    if (!cli_need_net(st)) return 1;
    b = nmz_net_tokenizer(st->net);
    if (!b || !nmz_net_is_sequence(st->net))
        return cli_fail("chat needs a text model with a BPE tokenizer (new text ... --bpe N, or an imported model)%s", NULL);
    g = nmz_net_gen_opts(st->net); /* the model's length, temperature (0.7) and end, as generate's */
    g.top_k = 40;
    stops[0] = g.stop; /* the model's end text, if any, ends a turn too */
    g.stop = "\nUser:";
    g.stops = stops;
    g.n_stops = stops[0] ? 1 : 0;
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
        } else if (!strcmp(a, "--seed")) {
            if (!cli_parse_u64(val, &seed)) rc = cli_fail("--seed needs a non-negative integer, got '%s'", val);
        } else {
            rc = cli_fail("unknown option '%s' for chat (see `help chat`)", a);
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
    ctx = nmz_net_context_length(st->net);
    if (st->interactive && !n_say)
        printf("Chat with the model (context %d tokens, temperature %g, top-k %d). /reset starts over, /quit or Ctrl-D "
               "ends.\n",
               ctx, (double)g.temperature, g.top_k);
    for (i = 0;; i++) {
        char *line = NULL, *prompt = NULL, *reply = NULL;
        int from = 0;
        if (n_say) {
            if (i >= n_say) break;
            line = cli_strdup(say[i]);
            printf("User: %s\n", line);
        } else {
            if (st->interactive) {
                printf("User: ");
                fflush(stdout);
            }
            if (!(line = cli_read_line(stdin))) break;
            if (!st->interactive) printf("User: %s\n", line);
        }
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
            size_t nt, room = (size_t)(g.length < ctx / 3 ? g.length : ctx / 3);
            free(prompt);
            if (!(prompt = build_prompt(t, from, n, line))) break;
            nt = count_tokens(b, prompt);
            if (ctx <= 0 || nt == (size_t)-1 || nt + room <= (size_t)ctx || from >= n) break;
            from++;
        }
        if (!prompt) {
            free(line);
            rc = cli_fail("out of memory%s", NULL);
            break;
        }
        if (from > 0) printf("(the %d oldest turn%s no longer fit the context window: dropped)\n", from, from > 1 ? "s" : "");
        if (count_tokens(b, prompt) >= (size_t)ctx && ctx > 0) {
            fprintf(stderr, "error: this question alone does not fit the context window (%d tokens)\n", ctx);
            free(prompt);
            free(line);
            rc = 1;
            continue;
        }
        g.prime = prompt;
        g.seed = seed + (uint64_t)i;
        if (ctx > 0) g.context = ctx;
        if (nmz_net_generate(st->net, &g, &reply, NULL) != NMZ_OK) {
            free(prompt);
            free(line);
            rc = cli_lib_fail("chat");
            break;
        }
        trim_reply(reply);
        printf("Assistant: %s\n", reply);
        fflush(stdout);
        if (!turned) cli_json_begin_arr("turns"); /* --json: {user, assistant} per turn */
        cli_json_begin_obj(NULL);
        cli_json_str("user", line);
        cli_json_str("assistant", reply);
        cli_json_end_obj();
        turned = 1;
        if (from > 0) { /* forget what no longer fits */
            int k;
            for (k = 0; k < from; k++) {
                free(t[k].user);
                free(t[k].assistant);
            }
            memmove(t, t + from, (size_t)(n - from) * sizeof *t);
            n -= from;
        }
        if (n == cap) {
            int c2 = cap ? cap * 2 : 8;
            turn *p = realloc(t, (size_t)c2 * sizeof *t);
            if (!p) {
                free(prompt);
                free(line);
                free(reply);
                rc = cli_fail("out of memory%s", NULL);
                break;
            }
            t = p;
            cap = c2;
        }
        t[n].user = line;
        t[n].assistant = reply;
        n++;
        free(prompt);
    }
    if (turned) cli_json_end_arr();
    turns_free(t, n);
    free(t);
    free(say);
    return rc;
}
