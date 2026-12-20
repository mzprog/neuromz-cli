/* cmd_generate.c — `generate`, and the generation session kept between
 * calls. */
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
 * for line-per-item data, which items it saw (as hashes), so `generate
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

/* --stop TEXT (its escapes, \n and \\, are read with every text option's) */
static char *stop_text(const char *val) {
    size_t n = strlen(val);
    char *stop = malloc(n + 1);
    if (stop) memcpy(stop, val, n + 1);
    return stop;
}

/* streaming: each piece of the text as it becomes final; the prime before the first (so a prime the model
 * refuses is not printed before the error) */
static int print_piece(void *user, const char *p, size_t n) {
    const char **prime = (const char **)user;
    if (prime && *prime) {
        cli_put_text(*prime, strlen(*prime));
        *prime = NULL;
    }
    cli_put_text(p, n);
    fflush(stdout);
    return 0;
}

/* the generation stops at its next step after Ctrl-C (cli_catch_ctrl_c) */
static int gen_stop(void *user) {
    (void)user;
    return cli_ctrl_c != 0;
}

void cli_gen_window_note(int window) {
    cli_json_int("window", window);
    if (!cli_json_enabled())
        fprintf(stderr,
                "note: the text goes past the model's context window (%d positions): from there on the model sees only "
                "the newest %d, so it may lose the thread\n",
                window, window / 2 > 0 ? window / 2 : 1);
    fflush(stderr);
}

void cli_gen_stopped(void) {
    cli_json_bool("interrupted", 1);
    if (!cli_json_enabled()) printf("Stopped (Ctrl-C)\n");
}

/* ------------------------------------------------------------ --out, --run */

int cli_gen_dest_option(cli_gen_dest *d, const char *opt, const char *val) {
    if (!strcmp(opt, "--out")) d->out = val;
    else if (!strcmp(opt, "--run")) d->run = val;
    else return 0;
    return 1;
}

int cli_gen_dest_check(const cli_gen_dest *d, long count) {
    if (d->out && !*d->out) return cli_fail("--out needs a file name%s", "");
    if (d->run && !*d->run) return cli_fail("--run needs a command%s", "");
    if (d->out && count > 1 && !strstr(d->out, "{n}"))
        return cli_fail("--count above 1 writes a file per result: put {n} (the result's number, 1..N) in --out, "
                        "e.g. --out %s", "out-{n}.txt");
    if (d->run && strstr(d->run, "{out}") && !d->out)
        return cli_fail("{out} in --run is the file --out writes: give --out FILE%s", "");
    return 0;
}

/* pattern with {n} and {out} filled in (malloc'd; NULL without memory) */
static char *fill(const char *pattern, int n, const char *file) {
    char num[24];
    size_t cap = strlen(pattern) + 1, len = 0;
    const char *p;
    char *s;
    snprintf(num, sizeof num, "%d", n);
    for (p = pattern; (p = strchr(p, '{')) != NULL; p++) /* room for every replacement */
        cap += strlen(num) + (file ? strlen(file) : 0);
    if (!(s = malloc(cap))) return NULL;
    for (p = pattern; *p;) {
        const char *with = !strncmp(p, "{n}", 3) ? num : file && !strncmp(p, "{out}", 5) ? file : NULL;
        if (with) {
            size_t w = strlen(with);
            memcpy(s + len, with, w);
            len += w;
            p += with == num ? 3 : 5;
        } else {
            s[len++] = *p++;
        }
    }
    s[len] = '\0';
    return s;
}

int cli_gen_dest_put(cli_gen_dest *d, int n, const char *prime, const char *text) {
    char *file = NULL, **files;
    int *codes, rc = 0, code = -1;
    if (!d->out && !d->run) return 0;
    files = realloc(d->files, (size_t)(d->results + 1) * sizeof *files);
    if (files) d->files = files;
    codes = realloc(d->codes, (size_t)(d->results + 1) * sizeof *codes);
    if (codes) d->codes = codes;
    if (!files || !codes) return cli_fail("out of memory%s", "");
    if (d->out) { /* the text as generated: the prime and what follows (--continuation: what follows) */
        size_t a = prime ? strlen(prime) : 0, b = text ? strlen(text) : 0;
        FILE *f = NULL;
        if (!(file = fill(d->out, n, NULL))) return cli_fail("out of memory%s", "");
        if (cli_make_parents(file) || !(f = cli_fopen(file, "wb")) || fwrite(prime ? prime : "", 1, a, f) != a ||
            fwrite(text ? text : "", 1, b, f) != b) {
            if (f) fclose(f);
            rc = cli_fail("--out: cannot write %s", file);
        } else if (fclose(f)) {
            rc = cli_fail("--out: cannot write %s", file);
        } else {
            printf("Wrote %s (%zu bytes)\n", file, a + b);
        }
    }
    if (!rc && d->run) { /* here, through the system's shell, whatever --out said */
        char *cmd = fill(d->run, n, file);
        if (!cmd) {
            rc = cli_fail("out of memory%s", "");
        } else {
            if (cli_verbose()) printf("Running: %s\n", cmd);
            code = cli_shell_run(cmd, cli_json_enabled());
            if (code) {
                d->failed++;
                if (code < 0) fprintf(stderr, "error: --run for result %d: the system's shell could not run: %s\n", n, cmd);
                else fprintf(stderr, "error: --run for result %d exited with code %d: %s\n", n, code, cmd);
            }
            free(cmd);
        }
    }
    d->files[d->results] = file;
    d->codes[d->results++] = code;
    fflush(stdout);
    return rc;
}

int cli_gen_dest_end(cli_gen_dest *d) {
    int k, bad = d->failed;
    if (d->results) {
        cli_json_begin_arr("outputs");
        for (k = 0; k < d->results; k++) {
            cli_json_begin_obj(NULL);
            cli_json_int("n", k + 1);
            if (d->files[k]) cli_json_str("file", d->files[k]);
            if (d->run) cli_json_int("run_exit", d->codes[k]);
            cli_json_end_obj();
            free(d->files[k]);
        }
        cli_json_end_arr();
    }
    if (d->failed) fprintf(stderr, "error: --run failed for %d of %d result(s)\n", d->failed, d->results);
    free(d->files);
    free(d->codes);
    d->files = NULL;
    d->codes = NULL;
    return bad ? 1 : 0;
}

void cli_gen_session_drop(cli_state *st) {
    nmz_gen_session_free(st->gen);
    st->gen = NULL;
}

/* the text to continue: the first argument, or --file FILE; the escapes \n and \\ of the argument are read
 * as in every text option. Returns 0, or 1 with the error printed; *owned is the file's text (free it). */
int cli_generate_text(int argc, char **argv, const char **text, char **owned) {
    int i, files = 0;
    *text = NULL;
    *owned = NULL;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--file")) {
            size_t len = 0;
            if (i + 1 >= argc) return cli_fail("option --file needs a value%s", "");
            if (files++ || *text) return cli_fail("give the text once: generate \"TEXT\" or generate --file FILE%s", "");
            if (!(*owned = cli_read_file(argv[++i], &len))) return cli_fail_file("--file", argv[i]);
            *text = *owned;
            continue;
        }
        if (a[0] == '-' && a[1] == '-') { /* an option: its value is the next argument unless it is a flag */
            static const char *const flags[] = {"--new-only", "--no-cache", "--continuation", "--escape", "--resize", NULL};
            int k, flag = 0;
            for (k = 0; flags[k]; k++) flag |= !strcmp(a, flags[k]);
            if (!flag && !strchr(a, '=')) i++;
            continue;
        }
        if (*text) {
            free(*owned);
            *owned = NULL;
            return cli_fail("generate takes one text to continue (quote it: generate \"%s ...\")", *text);
        }
        cli_unescape(argv[i]);
        *text = argv[i];
    }
    return 0;
}

uint64_t cli_gen_seed(void) { return 1 + nmz_random_seed() % 999999999u; }

int cli_gen_image_args(int argc, char **argv, const char **in, const char **out, int *resize) {
    const char *val;
    uint64_t seed;
    int i;
    *in = *out = NULL;
    *resize = 0;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--resize")) {
            *resize = 1;
            continue;
        }
        if (strcmp(a, "--image") && strcmp(a, "--out") && strcmp(a, "--seed"))
            return fail("'%s': an image-output model's generate takes --image FILE --out FILE.png [--resize]", a);
        if (!(val = cli_opt_value(argc, argv, &i))) return 1;
        if (!strcmp(a, "--image")) *in = val;
        else if (!strcmp(a, "--out")) *out = val;
        else if (!cli_parse_u64(val, &seed)) return fail("--seed needs a non-negative integer, got '%s'", val);
    }
    if (!*in || !*out || !**out) return fail("an image-output model's generate needs --image FILE and --out FILE.png%s", "");
    return 0;
}

int cli_gen_diffuse_args(int argc, char **argv, const char **text, const char **out, nmz_diffuse_opts *o, long *count) {
    char *owned = NULL;
    const char *val;
    double g;
    long n;
    int i;
    *out = NULL;
    *count = 1;
    *o = nmz_diffuse_defaults();
    o->seed = cli_gen_seed();
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--file")) return cli_fail("a diffusion model's generate takes its text as \"TEXT\"%s", "");
    if (cli_generate_text(argc, argv, text, &owned)) return 1;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-' || a[1] != '-') continue; /* the text */
        if (strcmp(a, "--out") && strcmp(a, "--steps") && strcmp(a, "--guidance") && strcmp(a, "--seed") && strcmp(a, "--count"))
            return cli_fail("'%s': a diffusion model's generate takes \"TEXT\" --out FILE.png [--steps N] [--guidance G] "
                            "[--seed N] [--count N]", a);
        if (!(val = cli_opt_value(argc, argv, &i))) return 1;
        if (!strcmp(a, "--out")) *out = val;
        else if (!strcmp(a, "--steps") && !cli_parse_int(val, 1, 100000, &n)) return cli_fail("--steps needs a positive integer, got '%s'", val);
        else if (!strcmp(a, "--steps")) o->steps = (int)n;
        else if (!strcmp(a, "--guidance") && (!cli_parse_double(val, &g) || g < 0 || g > 100))
            return cli_fail("--guidance is 0 to 100 (1: none), got '%s'", val);
        else if (!strcmp(a, "--guidance")) o->guidance = g;
        else if (!strcmp(a, "--seed") && !cli_parse_u64(val, &o->seed)) return cli_fail("--seed needs a non-negative integer, got '%s'", val);
        else if (!strcmp(a, "--count") && !cli_parse_int(val, 1, 1024, count)) return cli_fail("--count needs 1 to 1024 images, got '%s'", val);
    }
    if (!*out || !**out) return cli_fail("a diffusion model's generate writes a PNG: generate \"TEXT\" --out FILE.png%s", "");
    if (*count > 1 && !strstr(*out, "{n}"))
        return cli_fail("--count above 1 writes a file per image: put {n} (the image's number, 1..N) in --out, e.g. --out %s",
                        "img-{n}.png");
    if (!*text) *text = "";
    return 0;
}

int cli_gen_write_images(const float *px, const unsigned char *const *png, const size_t *len, long count, int c, int h,
                         int w, const char *out, const nmz_diffuse_opts *o, const char *where) {
    long k;
    cli_json_int("seed", (long long)o->seed);
    cli_json_begin_arr("files");
    for (k = 0; k < count; k++) {
        char *file = fill(out, (int)k + 1, NULL);
        FILE *f = NULL;
        int bad;
        if (!file) return cli_fail("out of memory%s", "");
        if (px) bad = cli_make_parents(file) || nmz_image_save(file, px + (size_t)k * c * h * w, c, h, w) != NMZ_OK;
        else bad = cli_make_parents(file) || !(f = cli_fopen(file, "wb")) || fwrite(png[k], 1, len[k], f) != len[k];
        if (f && fclose(f)) bad = 1;
        if (bad) {
            cli_fail("--out: cannot write %s", file);
            free(file);
            return 1;
        }
        printf("Wrote %s (%dx%dx%d, seed %llu, %d steps, guidance %g)%s\n", file, c, h, w, (unsigned long long)o->seed,
               o->steps, o->guidance, where);
        cli_json_str(NULL, file);
        free(file);
    }
    cli_json_end_arr();
    return 0;
}

/* a diffusion model's generate: "TEXT" to --out FILE.png by DDIM (--steps, --guidance, --seed, --count) */
static int generate_diffusion(cli_state *st, int argc, char **argv) {
    nmz_diffuse_opts o;
    const char *text, *out;
    long count;
    int c, h, w, rc = 1;
    float *y = NULL;
    if (cli_gen_diffuse_args(argc, argv, &text, &out, &o, &count)) return 1;
    nmz_net_image_output(st->net, &c, &h, &w);
    if (!(y = malloc((size_t)count * c * h * w * sizeof *y))) return fail("out of memory%s", "");
    if (nmz_net_diffuse(st->net, text, (int)count, &o, y) != NMZ_OK) lib_fail("generate");
    else rc = cli_gen_write_images(y, NULL, NULL, count, c, h, w, out, &o, "");
    free(y);
    return rc;
}

/* an image-output model's generate: --image FILE in, --out FILE.png the image it gives (--seed: nothing to draw) */
static int generate_image(cli_state *st, int argc, char **argv) {
    const char *in, *out;
    int c, h, w, oc, oh, ow, resize, rc = 1;
    float *x = NULL, *y = NULL;
    if (cli_gen_image_args(argc, argv, &in, &out, &resize)) return 1;
    cli_image_output_input(st->net, &c, &h, &w);
    nmz_net_image_output(st->net, &oc, &oh, &ow);
    if (!(x = malloc((size_t)c * h * w * sizeof *x)) || !(y = malloc((size_t)oc * oh * ow * sizeof *y))) {
        fail("out of memory%s", "");
        goto out;
    }
    if (nmz_image_load(in, c, h, w, resize, x) != NMZ_OK) {
        lib_fail("--image");
        goto out;
    }
    if (nmz_net_predict(st->net, x, y) != NMZ_OK) {
        lib_fail("generate");
        goto out;
    }
    if (cli_make_parents(out) || nmz_image_save(out, y, oc, oh, ow) != NMZ_OK) {
        fail("--out: cannot write %s", out);
        goto out;
    }
    printf("Wrote %s (%dx%dx%d)\n", out, oc, oh, ow);
    cli_json_file(out);
    rc = 0;
out:
    free(x);
    free(y);
    return rc;
}

int cmd_generate(cli_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const nmz_vocab *v;
    const nmz_bpe *tk;
    const char *data = NULL;
    long count = 0, n;
    int i, new_only = 0, made = 0, attempts = 0, continuation = 0, rc = 0;
    double d;
    uint64_t seed = cli_gen_seed(); /* --seed N: the same text again */
    char **seen = NULL, *stops[NMZ_GEN_MAX_STOPS], *prime_buf = NULL;
    float *image = NULL; /* --image FILE: a join model's (--resize: of another size, fitted) */
    const char *image_file = NULL;
    int resize = 0;
    const char *prime_pending = NULL; /* printed with the first generated piece */
    int n_stops = 0;
    cli_gen_dest dest;
    memset(&dest, 0, sizeof dest);
    if (!need_net(st)) return 1;
    if (nmz_net_diffusion(st->net, NULL)) return generate_diffusion(st, argc, argv);
    if (nmz_net_image_output(st->net, NULL, NULL, NULL)) return generate_image(st, argc, argv);
    v = nmz_net_vocab(st->net);
    tk = nmz_net_tokenizer(st->net);
    if ((!v && !tk) || !nmz_net_is_sequence(st->net))
        return fail("generate needs a text model (see `new --preset names-lstm`)%s", NULL);
    if (nmz_net_generate_check(st->net) != NMZ_OK) return fail("%s", nmz_last_error());
    g = nmz_net_gen_opts(st->net); /* the model's length, temperature and end */
    if (cli_generate_text(argc, argv, &g.prime, &prime_buf)) return 1;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (a[0] != '-' || a[1] != '-') continue; /* the text (cli_generate_text) */
        if (!strcmp(a, "--file")) {
            i++;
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
        if (!strcmp(a, "--resize")) {
            resize = 1;
            continue;
        }
        if (!strcmp(a, "--continuation")) { /* the generated text only, not the prime */
            continuation = 1;
            continue;
        }
        if (!strcmp(a, "--escape")) { /* one line: newlines as \n */
            cli_text_escape(1);
            continue;
        }
        if (!(val = cli_opt_value(argc, argv, &i))) {
            rc = 1;
            goto out;
        }
        if (cli_gen_dest_option(&dest, a, val)) { /* --out FILE, --run CMD: each result's */
        } else if (!strcmp(a, "--end")) { /* this run's end text instead of the model's */
            g.stop = *val ? val : NULL;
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
        } else if (!strcmp(a, "--image")) { /* the text written about it */
            image_file = val;
        } else if (!strcmp(a, "--stop")) { /* repeatable: the output ends before the first of them (\\n escapes) */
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
    if (image_file || resize) {
        int c, h, w;
        if (!image_file) {
            rc = fail("--resize is for the image of --image FILE%s", "");
            goto out;
        }
        if (!nmz_net_image_input(st->net, &c, &h, &w, NULL)) {
            rc = fail("--image: this model reads no image (new join( image ... + text ... ) makes one)%s", "");
            goto out;
        }
        if (!(image = malloc((size_t)c * h * w * sizeof *image))) {
            rc = fail("out of memory%s", "");
            goto out;
        }
        if (nmz_image_load(image_file, c, h, w, resize, image) != NMZ_OK) {
            rc = lib_fail("--image");
            goto out;
        }
        g.image = image;
    }
    g.stops = (const char *const *)stops;
    g.n_stops = n_stops;
    if (cli_gen_dest_check(&dest, count)) {
        rc = 1;
        goto out;
    }
    if (g.length <= 0) { /* no default length */
        rc = fail("no output length: set length N, or generate ... --length N%s", "");
        goto out;
    }
    if (g.prime && !*g.prime) g.prime = NULL;
    /* which items count as "known": --data FILE, else the items stored with
     * the model, else the file it was trained on */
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
    if (nmz_gen_window(st->net, &g)) cli_gen_window_note(nmz_gen_window(st->net, &g)); /* said before the text */
    g.on_step = gen_stop;
    if (cli_verbose() && !cli_json_enabled()) printf("(seed %llu)\n", (unsigned long long)seed); /* --seed N repeats it */
    cli_json_int("seed", (long long)seed);
    cli_catch_ctrl_c(1); /* Ctrl-C stops the generation, not the program */
    if ((!v || !v->items) && count <= 1) { /* one running text: streamed as it comes, the model's cache kept */
        char *out = NULL;
        nmz_status s;
        g.seed = seed;
        if (!cli_json_enabled() && !dest.out) { /* streamed to the screen (--out: to the file, at the end) */
            g.on_text = print_piece;
            g.user = &prime_pending;
            prime_pending = continuation ? NULL : g.prime;
        }
        if (!st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
            rc = lib_fail("generate");
            goto out;
        }
        s = nmz_gen_session_generate(st->gen, &g, &out, NULL);
        if (s != NMZ_OK) {
            if (!cli_json_enabled() && !prime_pending) printf("\n"); /* after a text already printed */
            rc = lib_fail("generate");
            goto out;
        }
        if (cli_json_enabled()) {
            size_t pl = continuation || !g.prime ? 0 : strlen(g.prime), ol = strlen(out);
            char *text = malloc(pl + ol + 1);
            if (text) {
                memcpy(text, g.prime ? g.prime : "", pl);
                memcpy(text + pl, out, ol + 1);
            }
            cli_json_str("text", text ? text : out); /* the prime and what follows (--continuation: what follows) */
            free(text);
        } else if (!dest.out) {
            if (prime_pending) cli_put_text(prime_pending, strlen(prime_pending)); /* nothing was generated */
            printf("\n");
        }
        rc = cli_gen_dest_put(&dest, 1, continuation ? NULL : g.prime, out);
        cli_json_int("cached_tokens", nmz_gen_session_reused(st->gen));
        cli_timing("generate: %d positions of the prime from the session's cache", nmz_gen_session_reused(st->gen));
        free(out);
        goto out;
    }
    if (!v || !v->items) { /* running texts: one passage per seed, all generated at once */
        char **outs;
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
        cli_json_begin_arr("texts");
        for (i = 0; i < count; i++) {
            if (!dest.out) { /* on the screen (--out: in its files) */
                printf("--- seed %llu\n", (unsigned long long)(seed + (uint64_t)i));
                if (!continuation && g.prime) cli_put_text(g.prime, strlen(g.prime));
                cli_put_text(outs[i], strlen(outs[i]));
                printf("\n");
            }
            if (!rc) rc = cli_gen_dest_put(&dest, i + 1, continuation ? NULL : g.prime, outs[i]);
            cli_json_begin_obj(NULL);
            cli_json_int("seed", (long long)(seed + (uint64_t)i));
            cli_json_str("text", outs[i]);
            cli_json_end_obj();
            free(outs[i]);
        }
        cli_json_end_arr();
        free(outs);
        goto out;
    }
    /* items (names): stop at the end-of-item token, keep distinct ones. Rows
     * are generated in batches (one forward pass per step for the batch) and
     * judged in seed order, so the result is the same as one item at a time
     * with seeds seed, seed+1, ... */
    if (!count) count = 10;
    g.stop_at_end = 1;
    seen = calloc((size_t)count, sizeof *seen);
    if (!seen) {
        rc = fail("out of memory%s", NULL);
        goto out;
    }
    while (made < count && attempts < count * 50 && !cli_ctrl_c) {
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
        if (cli_ctrl_c) { /* stopped: this round's items are cut short */
            for (r = 0; r < rows; r++) free(outs[r]);
            free(outs);
            break;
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
            if (!dest.out) printf("  %2d. %s%s%s\n", made, g.prime ? g.prime : "", out, known ? "   (in the training data)" : "");
            if (cli_gen_dest_put(&dest, made, continuation ? NULL : g.prime, out)) {
                rc = 1;
                count = made; /* no more: the file could not be written */
            }
            if (made == 1) cli_json_begin_arr("items");
            cli_json_begin_obj(NULL);
            cli_json_str("text", out);
            cli_json_bool("known", known);
            cli_json_end_obj();
        }
        free(outs);
    }
    if (made > 0) cli_json_end_arr();
    if (made < count && !cli_ctrl_c) printf("(only %d distinct item(s) after %d attempts)\n", made, attempts);
    for (i = 0; i < made; i++) free(seen[i]);
    free(seen);
out:
    if (cli_ctrl_c) cli_gen_stopped();
    cli_catch_ctrl_c(0);
    if (cli_gen_dest_end(&dest)) rc = 1;
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(prime_buf);
    free(image);
    return rc;
}
