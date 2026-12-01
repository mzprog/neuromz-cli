/* cmd_generate.c — `generate`, and the generation session kept between
 * calls (C37). */
#include "cli.h"
#include "remote.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

/* -------------------------------------------------------------- generate */

/* does `item` occur as a whole line of the file? (small files only) */
static int line_in_file(const char *path, const char *item) {
    FILE *f = cli_fopen(path, "rb");
    char *line;
    int found = 0;
    if (!f) return 0;
    while (!found && (line = cli_read_line(f)) != NULL) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == ' ' || line[n - 1] == '\t')) line[--n] = '\0';
        found = !strcmp(line, item) || (!strncmp(line, "\xef\xbb\xbf", 3) && !strcmp(line + 3, item));
        free(line);
    }
    fclose(f);
    return found;
}

/* one training item as the model sees it: trailing blanks and a UTF-8 BOM
 * removed, the model's text normalisation applied (malloc'd, or NULL) */
static char *item_key(const char *line, unsigned normalize, int first) {
    size_t n = strlen(line), m = 0, i;
    uint32_t *cps = NULL;
    char *out;
    if (first && !strncmp(line, "\xef\xbb\xbf", 3)) line += 3, n -= 3;
    while (n && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r')) n--;
    if (!normalize) {
        if (!(out = malloc(n + 1))) return NULL;
        memcpy(out, line, n);
        out[n] = '\0';
        return out;
    }
    if (nmz_utf8_decode(line, n, &cps, &m, NULL) != NMZ_OK) return NULL;
    m = nmz_text_normalize(cps, m, normalize);
    if ((out = malloc(4 * m + 1)) != NULL) {
        size_t k = 0;
        for (i = 0; i < m; i++) {
            char b[5];
            int len = nmz_utf8_encode(cps[i], b);
            memcpy(out + k, b, (size_t)len);
            k += (size_t)len;
        }
        out[k] = '\0';
    }
    free(cps);
    return out;
}

/* After training on a text file, the model remembers where it came from and,
 * for line-per-item data, which items it saw (decision 111), so `generate
 * --new-only` and `show gates` work without --data. */
void remember_data_source(cli_state *st, const char *spec) {
    const nmz_vocab *v = nmz_net_vocab(st->net);
    char *path, **items = NULL, *line;
    int n = 0, cap = 0, ok = 1;
    FILE *f;
    if (!v || !nmz_net_is_sequence(st->net) || !cli_file_exists(spec)) return;
    path = cli_abspath(spec);
    if (v->items && (f = cli_fopen(spec, "rb")) != NULL) {
        while (ok && (line = cli_read_line(f)) != NULL) {
            char *key = item_key(line, v->normalize, n == 0 && cap == 0);
            free(line);
            if (!key) {
                ok = 0;
            } else if (!*key) {
                free(key);
            } else {
                if (n == cap) {
                    char **g = realloc(items, (size_t)(cap = cap ? 2 * cap : 256) * sizeof *g);
                    if (!g) {
                        free(key);
                        ok = 0;
                        break;
                    }
                    items = g;
                }
                items[n++] = key;
            }
        }
        fclose(f);
    }
    if (!ok || nmz_net_set_data_source(st->net, path, (const char *const *)items, ok ? n : 0) != NMZ_OK)
        printf("  (note: could not record the training data in the model)\n");
    while (n > 0) free(items[--n]);
    free(items);
    free(path);
}

/* is prime + out one of the training items? */
static int item_known(const nmz_net *net, const char *data, const char *prime, const char *out) {
    size_t a = prime ? strlen(prime) : 0, b = strlen(out);
    char *full = malloc(a + b + 1);
    int known;
    if (!full) return 0;
    memcpy(full, prime ? prime : "", a);
    memcpy(full + a, out, b + 1);
    known = data ? line_in_file(data, full) : nmz_net_knows_item(net, full) > 0;
    free(full);
    return known;
}

/* --stop TEXT with the escape \n (a newline) */
static char *stop_text(const char *val) {
    size_t k = 0, j, n = strlen(val);
    char *stop = malloc(n + 1);
    if (!stop) return NULL;
    for (j = 0; val[j]; j++) {
        if (val[j] == '\\' && val[j + 1] == 'n') {
            stop[k++] = '\n';
            j++;
        } else {
            stop[k++] = val[j];
        }
    }
    stop[k] = '\0';
    return stop;
}

/* streaming (C37): each piece of the text as it becomes final */
static int print_piece(void *user, const char *p, size_t n) {
    (void)user;
    fwrite(p, 1, n, stdout);
    fflush(stdout);
    return 0;
}

void cli_gen_session_drop(cli_state *st) {
    nmz_gen_session_free(st->gen);
    st->gen = NULL;
}

int cmd_generate(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g = nmz_gen_defaults();
    const nmz_vocab *v;
    const nmz_bpe *tk;
    const char *data = NULL;
    long count = 0, n;
    int i, length_set = 0, new_only = 0, made = 0, attempts = 0, continuation = 0, rc = 0;
    double d;
    uint64_t seed = 1;
    char **seen = NULL, *stops[NMZ_GEN_MAX_STOPS], *prime_buf = NULL;
    int n_stops = 0;
    if (!need_net(st)) return 1;
    v = nmz_net_vocab(st->net);
    tk = nmz_net_tokenizer(st->net);
    if ((!v && !tk) || !nmz_net_is_sequence(st->net))
        return fail("generate needs a text model (see `new --preset names`)%s", NULL);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (!strcmp(a, "--end")) { /* BPE models: stop at <|endoftext|> */
            g.stop_at_end = 1;
            continue;
        }
        if (!strcmp(a, "--new-only")) {
            new_only = 1;
            continue;
        }
        if (!strcmp(a, "--no-cache")) {
            g.no_cache = 1;
            continue;
        }
        if (!strcmp(a, "--continuation")) { /* the generated text only, not the prime (C37) */
            continuation = 1;
            continue;
        }
        if (!(val = cli_opt_value(argc, argv, &i))) {
            rc = 1;
            goto out;
        }
        if (!strcmp(a, "--prime")) g.prime = val;
        else if (!strcmp(a, "--prime-file")) { /* a prime with newlines, from a file (C37) */
            size_t len = 0;
            free(prime_buf);
            if (!(prime_buf = cli_read_file(val, &len))) {
                rc = fail("--prime-file: cannot read '%s'", val);
                goto out;
            }
            g.prime = prime_buf;
        } else if (!strcmp(a, "--top-p")) {
            if (!cli_parse_double(val, &d) || d < 0 || d > 1) {
                rc = fail("--top-p must be in 0..1 (0 or 1: off), got '%s'", val);
                goto out;
            }
            g.top_p = (float)d;
        } else if (!strcmp(a, "--repetition-penalty")) {
            if (!cli_parse_double(val, &d) || d < 1 || d > 100) {
                rc = fail("--repetition-penalty must be in 1..100 (1: off), got '%s'", val);
                goto out;
            }
            g.repetition_penalty = (float)d;
        }
        else if (!strcmp(a, "--length")) {
            if (!cli_parse_int(val, 1, 1000000, &n)) {
                rc = fail("--length needs a positive integer, got '%s'", val);
                goto out;
            }
            g.length = (int)n;
            length_set = 1;
        } else if (!strcmp(a, "--temperature")) {
            if (!cli_parse_double(val, &d) || d <= 0) {
                rc = fail("--temperature must be > 0, got '%s'", val);
                goto out;
            }
            g.temperature = (float)d;
        } else if (!strcmp(a, "--top-k")) {
            if (!cli_parse_int(val, 0, 1000000, &n)) {
                rc = fail("--top-k needs an integer >= 0, got '%s'", val);
                goto out;
            }
            g.top_k = (int)n;
        } else if (!strcmp(a, "--seed")) {
            if (!cli_parse_u64(val, &seed)) {
                rc = fail("--seed needs a non-negative integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--count")) {
            if (!cli_parse_int(val, 1, 10000, &count)) {
                rc = fail("--count needs a positive integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--data")) {
            data = val;
        } else if (!strcmp(a, "--stop")) { /* repeatable (C37): the output ends before the first of them (\\n escapes) */
            if (n_stops == NMZ_GEN_MAX_STOPS) {
                rc = fail("at most 16 --stop texts (NMZ_GEN_MAX_STOPS)%s", "");
                goto out;
            }
            if (!(stops[n_stops] = stop_text(val))) {
                rc = fail("out of memory%s", "");
                goto out;
            }
            n_stops++;
        } else if (!strcmp(a, "--context")) {
            if (!cli_parse_int(val, 1, 100000, &n)) {
                rc = fail("--context needs a positive integer, got '%s'", val);
                goto out;
            }
            g.context = (int)n;
        } else {
            rc = fail("unknown option '%s' for generate (see `help generate`)", a);
            goto out;
        }
    }
    g.stops = (const char *const *)stops;
    g.n_stops = n_stops;
    /* which items count as "known": --data FILE, else the items stored with
     * the model, else the file it was trained on (decision 111) */
    if (!data && nmz_net_knows_item(st->net, "") < 0 && nmz_net_data_path(st->net) &&
        cli_file_exists(nmz_net_data_path(st->net)))
        data = nmz_net_data_path(st->net);
    if (new_only && tk) {
        rc = fail("--new-only is for character models that list items (names)%s", NULL);
        goto out;
    }
    if (new_only && !data && nmz_net_knows_item(st->net, "") < 0) {
        rc = fail("--new-only: this model does not record its training items (written by an older NeuroMZ, or "
                  "not trained on a file); give --data FILE%s", NULL);
        goto out;
    }
    if ((!v || !v->items) && count <= 1) { /* one running text: streamed as it comes, the model's cache kept (C37) */
        char *out = NULL;
        nmz_status s;
        if (!length_set) g.length = 300;
        g.seed = seed;
        if (!cli_json_enabled()) {
            g.on_text = print_piece;
            if (!continuation && g.prime) fputs(g.prime, stdout);
            fflush(stdout);
        }
        if (!st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
            rc = lib_fail("generate");
            goto out;
        }
        s = nmz_gen_session_generate(st->gen, &g, &out, NULL);
        if (s != NMZ_OK) {
            if (!cli_json_enabled()) printf("\n");
            rc = lib_fail("generate");
            goto out;
        }
        if (cli_json_enabled()) printf("%s%s\n", continuation || !g.prime ? "" : g.prime, out);
        else printf("\n");
        cli_json_int("cached_tokens", nmz_gen_session_reused(st->gen));
        cli_timing("generate: %d positions of the prime from the session's cache", nmz_gen_session_reused(st->gen));
        free(out);
        goto out;
    }
    if (!v || !v->items) { /* running texts: one passage per seed, all generated at once */
        char **outs;
        if (!length_set) g.length = 300;
        g.seed = seed;
        outs = calloc((size_t)count, sizeof *outs);
        if (!outs) {
            rc = fail("out of memory%s", NULL);
            goto out;
        }
        if (nmz_net_generate_batch(st->net, &g, (int)count, outs, NULL) != NMZ_OK) {
            free(outs);
            rc = lib_fail("generate");
            goto out;
        }
        for (i = 0; i < count; i++) {
            printf("--- seed %llu\n", (unsigned long long)(seed + (uint64_t)i));
            printf("%s%s\n", continuation || !g.prime ? "" : g.prime, outs[i]);
            free(outs[i]);
        }
        free(outs);
        goto out;
    }
    /* items (names): stop at the end-of-item token, keep distinct ones. Rows
     * are generated in batches (one forward pass per step for the batch) and
     * judged in seed order, so the result is the same as one item at a time
     * with seeds seed, seed+1, ... */
    if (!count) count = 10;
    if (!length_set) g.length = 64;
    g.stop_at_end = 1;
    seen = calloc((size_t)count, sizeof *seen);
    if (!seen) {
        rc = fail("out of memory%s", NULL);
        goto out;
    }
    while (made < count && attempts < count * 50) {
        int need = (int)count - made, rows = need, k, r; /* repeated rounds replace duplicates */
        char **outs;
        if (rows > 1024) rows = 1024;
        if (rows > count * 50 - attempts) rows = (int)count * 50 - attempts;
        outs = calloc((size_t)rows, sizeof *outs);
        g.seed = seed + (uint64_t)attempts;
        if (!outs || nmz_net_generate_batch(st->net, &g, rows, outs, NULL) != NMZ_OK) {
            for (k = 0; k < made; k++) free(seen[k]);
            free(seen);
            rc = outs ? lib_fail("generate") : fail("out of memory%s", NULL);
            free(outs);
            goto out;
        }
        for (r = 0; r < rows; r++) {
            char *out = outs[r];
            size_t len;
            int dup = 0, known;
            outs[r] = NULL;
            if (made >= count) { /* enough: the rest of the batch is not used */
                free(out);
                continue;
            }
            attempts++;
            len = strlen(out);
            if (len && out[len - 1] == '\n') out[--len] = '\0';
            for (k = 0; k < made && !dup; k++) dup = !strcmp(seen[k], out);
            known = !len ? 0 : item_known(st->net, data, g.prime, out);
            if (!len || dup || (new_only && known)) {
                free(out);
                continue;
            }
            seen[made++] = out;
            printf("  %2d. %s%s%s\n", made, g.prime ? g.prime : "", out, known ? "   (in the training data)" : "");
        }
        free(outs);
    }
    if (made < count) printf("(only %d distinct item(s) after %d attempts)\n", made, attempts);
    for (i = 0; i < made; i++) free(seen[i]);
    free(seen);
out:
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    return rc;
}
