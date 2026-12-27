/* duration.c — durations as the program prints and reads them: the command layer's (nmzc_format_duration,
 * nmzc_parse_duration), so the progress line says them as the commands do */
#include "duration.h"

#include "neuromz_client.h"

const char *cli_fmt_duration(double s, char *buf, size_t len) { return nmzc_format_duration(s, buf, len); }

long long cli_parse_duration(const char *s) { return nmzc_parse_duration(s); }
