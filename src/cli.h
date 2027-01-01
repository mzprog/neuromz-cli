/* cli.h — the `neuromz` program: a terminal for the NeuroMZ command layer (neuromz-client). The commands, their
 * options, their text and their --json are the layer's; the program has the shell, its line editor, Ctrl-C and
 * the progress line, and writes what the layer gives it to standard output and standard error. */
#ifndef NMZ_CLI_H
#define NMZ_CLI_H

#include <stddef.h>
#include <stdio.h>
#include <signal.h> /* sig_atomic_t (cli_wait_line) */

#include "neuromz_client.h"
#include "duration.h"

/* term.c: the terminal and the operating system */
double cli_now(void); /* seconds, monotonic where available */
int cli_stdout_is_tty(void);
int cli_stdin_is_tty(void);
int cli_term_width(void); /* columns of the terminal (80 if unknown) */
int cli_colour(void);     /* ANSI colours on stdout: a terminal, no NO_COLOR */
char *cli_home_dir(void); /* HOME / USERPROFILE, malloc'd; NULL = not set */
/* Windows: UTF-8 console output and UTF-8 argv; elsewhere nothing */
void cli_console_init(int *argc, char ***argv);
void cli_on_sigint(void (*fn)(int)); /* SIGINT's handler, kept; NULL = the default */
void cli_on_sigint_breaking(void (*fn)(int)); /* the same, and Ctrl-C breaks off a read of the terminal */
int cli_wait_line(volatile sig_atomic_t *stop); /* a line to read (1), or *stop set (0) */
/* the terminal's echo of typed keys: off while a command writes (keys typed ahead stay out of its output), on
 * again after; nothing when standard input is not a terminal. cli_echo_back is safe in a signal handler */
void cli_echo(int on);
void cli_echo_back(void);
/* a password from the terminal without echo, else a line of stdin, whole: malloc'd (wiped and freed by the caller),
 * NULL = none */
char *cli_read_password(const char *prompt);
/* an environment variable as UTF-8 (Windows: not the ANSI code page); 0 = set and not empty */
char *cli_env_utf8(const char *name); /* malloc'd (whole); NULL = not set or empty */
/* CMD through the system's shell on this machine (`! CMD`); its exit code, or -1 */
int cli_shell_run(const char *cmd, int out_to_err);
int cli_is_dir(const char *path); /* 1: a folder */
int cli_glob_all(const char *pattern, char ***out, int *n); /* files and folders (nmzc_glob) */
char *cli_read_line(FILE *f); /* malloc'd, no '\n'; NULL at EOF */
char *cli_strdup(const char *s);

/* edit.c: the shell's line on a terminal: Tab, arrows, history */
char *cli_edit_line(const char *prompt);
void cli_edit_history(int64_t max); /* the lines it keeps (client.conf's history; 0 = none) */

/* build.c: this program's build: "SHA DATE" */
const char *cli_build_id(void);

#endif
