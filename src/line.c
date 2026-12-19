/* line.c — read arbitrarily long lines and split them into tokens.
 * (v1 used a fixed 32-byte token buffer and overflowed it.) */
#include "cli.h"

#include <stdlib.h>
#include <string.h>

char *cli_read_line(FILE *f) {
    size_t len = 0, cap = 128;
    char *buf = malloc(cap);
    int c;
    if (!buf) return NULL;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (len + 1 >= cap) {
            char *p = realloc(buf, cap *= 2);
            if (!p) {
                free(buf);
                return NULL;
            }
            buf = p;
        }
        buf[len++] = (char)c;
    }
    if (c == EOF && len == 0) {
        free(buf);
        return NULL;
    }
    if (len > 0 && buf[len - 1] == '\r') len--;
    buf[len] = '\0';
    return buf;
}

void cli_free_tokens(char **tok, int n) {
    int i;
    if (!tok) return;
    for (i = 0; i < n; i++) free(tok[i]);
    free(tok);
}

/* Whitespace-separated tokens (`help quoting`). "double quotes" group words; in them \" is a quote. 'single
 * quotes' group words as written. Outside quotes \" \' \# and a backslashed space or tab are that character.
 * Every other backslash stays, \\ as a pair: the commands' text escapes (\n, \\) read them. A '#' outside
 * quotes starts a comment. */
static int put(char **t, size_t *len, size_t *cap, char c) {
    if (*len + 1 >= *cap) {
        char *nt = realloc(*t, *cap *= 2);
        if (!nt) return -1;
        *t = nt;
    }
    (*t)[(*len)++] = c;
    return 0;
}

int cli_tokenize(const char *line, char ***out, const char **err) {
    char **tok = NULL;
    int n = 0, cap = 0;
    const char *p = line;
    *out = NULL;
    *err = NULL;
    for (;;) {
        size_t len = 0, tcap = 16;
        char *t, q = 0; /* q: the open quote */
        int bad = 0;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') break;
        if (!(t = malloc(tcap))) goto oom;
        while (*p && (q || (*p != ' ' && *p != '\t'))) {
            char c = *p++;
            if (q == '\'') { /* as written up to the next ' */
                if (c == q) q = 0;
                else bad |= put(&t, &len, &tcap, c);
            } else if (c == '\\' && *p == '\\') { /* the pair stays: the text's own escape */
                bad |= put(&t, &len, &tcap, c) | put(&t, &len, &tcap, *p++);
            } else if (c == '\\' && (*p == '"' || (!q && (*p == '\'' || *p == '#' || *p == ' ' || *p == '\t')))) {
                bad |= put(&t, &len, &tcap, *p++);
            } else if (c == '"' || (!q && c == '\'')) {
                q = q ? 0 : c;
            } else {
                bad |= put(&t, &len, &tcap, c);
            }
        }
        if (bad) {
            free(t);
            goto oom;
        }
        if (q) {
            free(t);
            cli_free_tokens(tok, n);
            *err = "unterminated quote";
            return -1;
        }
        t[len] = '\0';
        if (n == cap) {
            char **nt = realloc(tok, (size_t)(cap = cap ? cap * 2 : 8) * sizeof *nt);
            if (!nt) {
                free(t);
                goto oom;
            }
            tok = nt;
        }
        tok[n++] = t;
    }
    *out = tok;
    return n;
oom:
    cli_free_tokens(tok, n);
    *err = "out of memory";
    return -1;
}

/* `~/` at the start of a path: the home folder (HOME; on Windows USERPROFILE), as a shell does; also after the @
 * of a list (@~/x/list.txt), which a shell leaves alone. Only `~/` and `~\\`: `~` alone and `~user` stay as they
 * are. On Windows the path's separators become backslashes, so
 * `~/data/x.csv` shows as C:\Users\me\data\x.csv in messages, not half one way. A new string, or NULL: nothing
 * to expand (or no home folder known) */
char *cli_home_path(const char *t) {
    char home[1024], *x;
    size_t pre = t[0] == '@' ? 1 : 0, hl, tl;
    if (t[pre] != '~' || (t[pre + 1] != '/' && t[pre + 1] != '\\') || cli_home_dir(home, sizeof home)) return NULL;
    hl = strlen(home);
    while (hl > 1 && (home[hl - 1] == '/' || home[hl - 1] == '\\')) hl--; /* "C:\\Users\\me\\" */
    tl = strlen(t + pre + 1);
    if (!(x = malloc(pre + hl + tl + 1))) return NULL;
    memcpy(x, t, pre);
    memcpy(x + pre, home, hl);
    memcpy(x + pre + hl, t + pre + 1, tl + 1);
#if defined(_WIN32)
    {
        char *c;
        for (c = x + pre; *c; c++)
            if (*c == '/') *c = '\\';
    }
#endif
    return x;
}

void cli_expand_home(int n, char **tok) {
    int i;
    for (i = 1; i < n; i++) {
        char *x = cli_home_path(tok[i]);
        if (x) {
            free(tok[i]);
            tok[i] = x;
        }
    }
}
