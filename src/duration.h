#ifndef NMZ_CLI_DURATION_H
#define NMZ_CLI_DURATION_H
#include <stddef.h>

/* a duration in seconds as the program prints it: 3.2s, 42s, 1m 40s, 1h 40m 0s, 2d 2h 0m 0s (duration.c) */
const char *cli_fmt_duration(double s, char *buf, size_t len);
/* the same in a printf's arguments (a buffer of the statement's own) */
#define CLI_DUR(s) cli_fmt_duration((s), (char[32]){0}, 32)
/* a typed age: a whole number and its unit, s, m, h or d (90m, 72h, 3d; 0 alone); -1 when it is not one */
long long cli_parse_duration(const char *s);

#endif
