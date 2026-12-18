/* the duration format at the edge of every range (src/duration.c) */
#include <stdio.h>
#include <string.h>

#include "../src/duration.h"

int main(void) {
    static const struct {
        double s;
        const char *want;
    } k[] = {{0, "0.0s"},           {3.24, "3.2s"},          {9.94, "9.9s"},         {9.96, "10s"},
             {99, "99s"},           {99.4, "99s"},           {99.6, "1m 40s"},       {100, "1m 40s"},
             {5999, "99m 59s"},     {6000, "1h 40m 0s"},     {179999, "49h 59m 59s"}, {180000, "2d 2h 0m 0s"},
             {180061, "2d 2h 1m 1s"}, {-1, "0.0s"}};
    char b[64];
    int i, bad = 0;
    for (i = 0; i < (int)(sizeof k / sizeof k[0]); i++)
        if (strcmp(cli_fmt_duration(k[i].s, b, sizeof b), k[i].want)) {
            printf("FAIL %g s: %s, want %s\n", k[i].s, b, k[i].want);
            bad++;
        }
    {
        static const struct {
            const char *s;
            long long want;
        } p[] = {{"0", 0}, {"45s", 45}, {"90m", 5400}, {"72h", 259200}, {"3d", 259200}, {"5", -1}, {"h", -1},
                 {"2w", -1}, {"-1h", -1}, {"1hh", -1}, {"", -1}};
        int q;
        for (q = 0; q < (int)(sizeof p / sizeof p[0]); q++)
            if (cli_parse_duration(p[q].s) != p[q].want) {
                printf("FAIL '%s': %lld, want %lld\n", p[q].s, cli_parse_duration(p[q].s), p[q].want);
                bad++;
            }
    }
    printf("%d durations, %d wrong\n", i, bad);
    return bad != 0;
}
