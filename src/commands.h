/* commands.h — private to the commands' sources (commands.c, cmd_show.c,
 * cmd_generate.c, cmd_train.c): the short names of the
 * error helpers and the functions they share. */
#ifndef NMZ_CLI_COMMANDS_H
#define NMZ_CLI_COMMANDS_H

#include "cli.h"

#define fail cli_fail
#define fail_hint cli_fail_hint
#define lib_fail cli_lib_fail
#define need_net cli_need_net

/* functions of commands.c shared between its files */
int argmax(const float *v, int n);
int parse_header_opt(const char *a, int *header);
int parse_limit(int argc, char **argv, int *i, int *limit);
int cmd_pack(cli_state *st, int argc, char **argv);
int cmd_show(cli_state *st, int argc, char **argv);
void remember_data_source(cli_state *st, const char *spec);
int cmd_generate(cli_state *st, int argc, char **argv);
int device_option(int argc, char **argv, int *i, const char **out);
int cmd_train(cli_state *st, int argc, char **argv);
int cmd_test(cli_state *st, int argc, char **argv);
int predict_file(cli_state *st, int argc, char **argv);
int read_numbers(int argc, char **argv, int *i, float *out, int n, const char *what);

#endif
