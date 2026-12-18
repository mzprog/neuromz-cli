/*
 * Durations as the program prints them: every elapsed time, time left and "done in".
 *
 *   below 10 s         3.2s      (tenths: a short command's time)
 *   below 100 s        42s
 *   below 100 minutes  1m 40s ... 99m 59s
 *   below 50 hours     1h 40m 0s ... 49h 59m 59s
 *   from 50 hours      2d 2h 0m 0s
 *
 * Whole seconds are rounded before the range is chosen, so 99.6 s is 1m 40s, never 100s.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "duration.h"

const char *cli_fmt_duration(double s, char *buf, size_t len) {
    long long t;
    if (!(s >= 0)) s = 0; /* (NaN, negative: none yet) */
    if (s < 9.95) {
        snprintf(buf, len, "%.1fs", s);
        return buf;
    }
    t = s > 9e15 ? 9000000000000000LL : llround(s);
    if (t < 100) snprintf(buf, len, "%llds", t);
    else if (t < 6000) snprintf(buf, len, "%lldm %llds", t / 60, t % 60);
    else if (t < 50 * 3600) snprintf(buf, len, "%lldh %lldm %llds", t / 3600, t / 60 % 60, t % 60);
    else snprintf(buf, len, "%lldd %lldh %lldm %llds", t / 86400, t / 3600 % 24, t / 60 % 60, t % 60);
    return buf;
}

long long cli_parse_duration(const char *s) {
    char *end;
    long long n;
    if (!s || *s < '0' || *s > '9') return -1;
    n = strtoll(s, &end, 10);
    if (n < 0 || n > 100000000LL) return -1;
    if (!*end) return n == 0 ? 0 : -1; /* a number needs its unit, but for 0 */
    if (end[1]) return -1;
    switch (*end) {
    case 's': return n;
    case 'm': return n * 60;
    case 'h': return n * 3600;
    case 'd': return n * 86400;
    default: return -1;
    }
}
