/* build.c — the program's build id (C32): nmzc_build_id.h is written at
 * every build by cmake/build_id.cmake (the git short SHA of the source,
 * "-dirty" for a modified tree, and the build date). Kept to this file, so a
 * new id recompiles nothing else. */
#include "cli.h"
#include "nmzc_build_id.h"

const char *cli_build_id(void) { return NMZC_BUILD_ID; }
