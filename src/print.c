/* print.c — what the program prints itself around the library's views: the symbols (Unicode or, with
 * --ascii, ASCII), the rule between sections, and the views' lines to standard output. Every value of a pass
 * with its formula, a text model's gates and attention and a matrix are the library's views (nmz_explain_*),
 * which a server makes the same way for its models. */
#include "cli.h"

#include <stdio.h>

static int g_ascii = 0;

void print_set_ascii(int ascii) { g_ascii = ascii; }
int print_is_ascii(void) { return g_ascii; }
const char *sym(const char *utf8, const char *ascii) { return g_ascii ? ascii : utf8; }

void print_rule(void) {
    puts(g_ascii ? "------------------------------------------------------------------------"
                 : "────────────────────────────────────────────────────────────────────────");
}

void cli_print_line(const char *line, void *user) {
    (void)user;
    puts(line);
}

nmz_explain_opts cli_explain_opts(void) {
    nmz_explain_opts o = nmz_explain_defaults();
    o.ascii = g_ascii;
    o.legend = cli_explain();
    o.full = cli_full();
    if (o.full) o.max_rows = o.max_terms = 0;
    return o;
}
