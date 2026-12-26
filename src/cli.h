/* cli.h — internals of the `neuromz` command-line program. */
#ifndef NMZ_CLI_H
#define NMZ_CLI_H

#include <signal.h>
#include <stdint.h>
#include <stdio.h>

#include "neuromz.h"
#include "duration.h"

/* Any 2.x library will do, if it has what the program uses: with an
 * installed library (NMZ_USE_INSTALLED) these say clearly what is missing
 *. */
#if !defined(NMZ_HAVE_BACKENDS) || !defined(NMZ_HAVE_THREADS) || !defined(NMZ_HAVE_MODEL_WORDS)
#error "neuromz-cli needs a NeuroMZ library with device backends, threads and models described in words (NMZ_HAVE_BACKENDS, NMZ_HAVE_THREADS, NMZ_HAVE_MODEL_WORDS)"
#endif

/* remote mode (remote.c): a neuromz-server, from a profile of client.conf
 * or --host; the current model is a model on that server */
typedef struct cli_remote {
    int active;
    char profile[64];  /* "" = from --host */
    char host[256];
    int port;
    char token[512];
    char user[65];     /* a password login: the user ("" = the token) */
    char password[512];       /* read when first needed, kept for reconnecting, never written */
    int no_login;             /* the password could not be had (its error is printed): no client, no further message */
    char password_env[64];    /* the variable it comes from (default NEUROMZ_PASSWORD) */
    char password_command[512]; /* or a command that prints it (a password manager) */
    char project[65];  /* the project requests act in ("" = the server's default for the user) */
    char project_from[48]; /* where project came from: "--project", "NEUROMZ_PROJECT", "project use", "profile" */
    char save[8];      /* server | client */
    char keep_alive[24]; /* --keep-alive DURATION: the GPU stays loaded after each request */
    char model[80];    /* the current model on the server, "" = none */
    char from_file[1024]; /* the local file it was uploaded from (-m FILE, load FILE), "" = none */
    long fetched;      /* version of the copy in st->net (display commands), 0 = none */
    void *client;      /* nmzp_client */
    void *info;        /* nmzp_val: `-m NAME`'s models.describe answer, for the command that follows (one use) */
    char info_model[96]; /* the model it describes */
    int detach;          /* --detach: a job is submitted, its id printed, and the command returns */
    char queue_batch[32]; /* --queue-batch B: the job joins batch B */
    char last_job[32];    /* the job a detached command submitted last (train --stages) */
    char tags[104];       /* --tag T (repeatable): the job's tags, comma-separated */
    int shown_where;     /* the "(computed on ...)" line was printed in this session */
    int quiet;           /* --quiet: no provenance lines */
    char server_build[192]; /* "neuromz-server 2.0.0-dev, build SHA DATE", asked once when a note names it; room for
                             * the protocol's longest server name and version and a 48-byte build */
    char gpu_driver[16];   /* --gpu-driver or the profile's gpu_driver: sent with every request that computes */
    int compress;          /* dataset uploads compressed (zstd) when the server takes them: 1 (default), 0 */
    int compress_level;    /* zstd's level, 1..19 (client.conf compress_level; default NMZP_ZSTD_LEVEL) */
} cli_remote;

typedef struct cli_state {
    nmz_net *net;
    nmz_gen_session *gen; /* the generation session of `net`: its KV cache kept between `generate`s */
    char *path;      /* file the net was loaded from / saved to (or NULL) */
    int dirty;       /* changed since last save                          */
    int interactive; /* stdin is a terminal                              */
    int quit;
    int echo;        /* --echo: a piped shell prints each line it reads ("> ...") */
    const char *marker; /* --marker TEXT: a piped shell prints TEXT on its own line after each command */
    int oneshot;        /* running a single command from the shell argv   */
    const char *output; /* -o FILE in one-shot mode (saved after success) */
    char device[8];     /* requested: "auto" (the default), "cpu", "cuda" */
    int device_set;     /* given with --device / set device               */
    int device_ready;   /* the library has selected it                    */
    cli_remote remote;  /* remote mode (remote.c)                          */
} cli_state;

/* options.c: the global options, anywhere on the command line */
int cli_global_kind(const char *a);               /* 1 flag, 2 takes a value, 0 not global */
int cli_command_owns(const char *cmd, const char *opt);
void cli_flags_cmdline(int verbose, int full, int explain);
void cli_take_flags(int *argc, char **argv);       /* --verbose --full --explain of one command */
int cli_shell_refuses(int argc, char **argv);      /* -m and the like on a shell line: 1 = refused */
int cli_verbose(void);
int cli_full(void);
int cli_explain(void);

/* line.c — no fixed-size buffers anywhere */
char *cli_read_line(FILE *f);            /* malloc'd, no '\n'; NULL at EOF */
int cli_tokenize(const char *line, char ***out, const char **err); /* count or -1 */
void cli_free_tokens(char **tok, int n);
void cli_expand_home(int n, char **tok); /* ~/x -> HOME/x (and @~/x): each token after the command */
char *cli_home_path(const char *t);      /* the same for one path: a new string, NULL = nothing to expand */

/* util.c */
/* which training options were given: the library's flags (nmz_train_option) */
#define CLI_SET_LR NMZ_SET_LR
#define CLI_SET_MOMENTUM NMZ_SET_MOMENTUM
#define CLI_SET_BATCH NMZ_SET_BATCH
#define CLI_SET_EPOCHS NMZ_SET_EPOCHS
#define CLI_SET_TARGET NMZ_SET_TARGET
#define CLI_SET_SHUFFLE NMZ_SET_SHUFFLE
#define CLI_SET_OPTIMIZER NMZ_SET_OPTIMIZER
#define CLI_SET_BETAS NMZ_SET_BETAS
#define CLI_SET_SCHEDULE NMZ_SET_SCHEDULE
#define CLI_SET_VAL NMZ_SET_VAL
#define CLI_SET_CLIP NMZ_SET_CLIP
#define CLI_SET_CARRY NMZ_SET_CARRY
#define CLI_SET_PATIENCE NMZ_SET_PATIENCE
#define CLI_SET_SEQLEN NMZ_SET_SEQLEN
#define CLI_SET_DECAY NMZ_SET_DECAY
#define CLI_SET_WARMUP NMZ_SET_WARMUP
int cli_fail(const char *fmt, const char *arg); /* prints "error: ...", returns 1 */
int cli_lib_fail(const char *what);               /* adds nmz_last_error()          */
int cli_fail_hint(const char *fmt, const char *arg, const char *hint); /* + "hint: ..." (NULL: none) */
int cli_fail_file(const char *what, const char *path); /* "WHAT: no file /abs/path" */
int cli_need_net(cli_state *st);
int cli_parse_int(const char *s, long lo, long hi, long *out);
int cli_parse_u64(const char *s, uint64_t *out);
/* generate's seed without --seed: a new one each run, 1..999999999 (cmd_generate.c) */
uint64_t cli_gen_seed(void);
int cli_parse_double(const char *s, double *out);
int cli_is_option(const char *s);
const char *cli_opt_value(int argc, char **argv, int *i);
char *cli_strdup(const char *s);
void cli_set_path(cli_state *st, const char *path);
void cli_replace_net(cli_state *st, nmz_net *net, const char *path);
void cli_print_train_config(const nmz_train_opts *o, long per_epoch);
/* the training settings by name (the library's list): the main ones on one line, or all one per line; and --json's
 * "training" object */
void cli_print_train_settings(const nmz_net *net, int all);
void cli_json_train_settings(const nmz_net *net);
/* set's arguments are NAME VALUE pairs of words: 0, or 1 with the message printed */
int cli_set_pairs(int argc, char **argv);
int cli_train_option(int argc, char **argv, int *i, nmz_train_opts *o, unsigned *mask);
/* seq_len: for sequence nets, time steps per sample (0 = the model's setting) */
int cli_load_data(cli_state *st, const char *spec, int want_test, int limit, int header, int seq_len,
                  nmz_dataset **out);
/* data from tables: columns by name, windows from a series, .nmzd */
typedef struct cli_data_opts {
    int header, limit, seq_len;
    const char *inputs, *targets;
    int windowed;
    nmz_window_opts win;
    const char *val_rows; /* --val-window-rows: the validation file's column of window ends (default win.rows) */
    int inputs_only; /* prediction: target columns are not needed */
    int want_names;  /* through a table, for the input names (importance groups) */
    int learn_classes; /* training data: a new model takes its class labels (nmz_dataset_match_classes) */
    const char *window_option; /* the first window option given (--series, --stride, ...): each needs --window */
    int resize; /* --resize: an image model's images of another size fitted, not refused */
    double noise;        /* --noise N: an image-output model's inputs, its images with noise of sigma N (0..255) */
    uint64_t noise_seed; /* the noise's generator: the command's --seed */
    int diffusion;       /* a server's diffusion model: its data's draws come from noise_seed too */
} cli_data_opts;
/* an image-output model's input image C x H x W: 1, or 0 */
int cli_image_output_input(nmz_net *net, int *c, int *h, int *w);
/* generate's options for an image-output model: --image FILE --out FILE.png [--resize] [--seed N, no effect]; 1 = bad
 * (said) */
int cli_gen_image_args(int argc, char **argv, const char **in, const char **out, int *resize);
/* generate's options for a diffusion model: "TEXT" --out FILE.png [--steps N] [--guidance G] [--seed N] [--count N, {n}
 * in --out]; o->seed drawn when not given; 1 = bad (said) */
int cli_gen_diffuse_args(int argc, char **argv, const char **text, const char **out, nmz_diffuse_opts *o, long *count);
/* a diffusion model's images into --out's files, {n} the image's number: count of C x H x W in px, else PNG files'
 * bytes (a server's); where: "" or a server's note */
int cli_gen_write_images(const float *px, const unsigned char *const *png, const size_t *len, long count, int c, int h,
                         int w, const char *out, const nmz_diffuse_opts *o, const char *where);
void cli_print_train_head(int cancelled, int converged, int early, long epochs, long best, double loss, double target);
int cli_groups_arg(const char *spec, char **out);
/* --checkpoint-every N (epochs) or a time: 30m, 2h (minutes; 0m: none); the other one -1. 1 = bad (said) */
int cli_checkpoint_arg(const char *v, long *epochs, long *minutes);
void cli_checkpoint_path(const char *model, char *out, size_t n); /* beside the model's file, else here */
#define CLI_CHECKPOINT_MINUTES 30 /* a local run's checkpoints, as a server's default (checkpoint_minutes) */
void cli_sleep_ms(int ms);
const char *cli_build_id(void); /* this program's build: "SHA DATE" */
/* the server's program and build ("neuromz-server 2.0.0-dev, build 23ef77c 2026-11-29"), and the
 * capabilities this program uses that it lacks, comma-separated ("" = none), for older-server notes */
const char *cli_server_build(cli_state *st);
int cli_server_lacks(cli_state *st, char *out, size_t n);
const char *cli_conf_cpu_kernels(void);
const char *cli_conf_gpu_driver(void); /* client.conf's gpu_driver, "" = not set */
const char *cli_conf_compress(void);       /* client.conf's compress, "" = not set */
const char *cli_conf_compress_level(void); /* client.conf's compress_level, "" = not set */
const char *cli_conf_cudnn_path(void); /* client.conf's cudnn_path, "" = not set */
const char *cli_conf_cuda_module(void); /* client.conf's cuda_module, "" = not set */
void cli_print_outputs(const float *y, int n_out, int n_cls, const char *const *cls, int ce);
int cli_read_rows(const char *path, int n_in, float **out, int *n_rows);
void cli_stderr_line(const char *line);
void cli_data_defaults(cli_data_opts *d);
int cli_data_used(const cli_data_opts *d);
int cli_data_option(int argc, char **argv, int *i, cli_data_opts *d); /* 1 consumed, 0 not, -1 bad */
int cli_data_check(const cli_data_opts *d); /* the options together: 1 = refused (said) */
int cli_is_nmzd(const char *path);
char *cli_read_file(const char *path, size_t *n); /* the whole file, NUL-terminated; NULL on failure */
void cli_gen_session_drop(cli_state *st);       /* before the net changes or another command uses it */
int cli_nmzd_version(const char *path); /* 1, 2 (float64 columns), 0: not .nmzd */
/* like cli_load_data, through a table when columns, windows or a .nmzd file are involved */
int cli_is_csv(const char *path); /* ends in .csv */
/* where the data come from: the package's scripts, or a source build's target */
#ifdef _WIN32
#define CLI_DATA_HINT(script, target) \
    "powershell -File scripts\\" script ".ps1 (in the package), or from source: cmake --build build --target " target
#else
#define CLI_DATA_HINT(script, target) "sh scripts/" script ".sh (in the package), or from source: cmake --build build --target " target
#endif
void cli_unescape(char *s);                           /* \n -> newline, \\ -> backslash */
void cli_unescape_text_options(int argc, char **argv); /* --text, --stop, --say, --end */
/* generate's text: its first argument, or --file FILE (*owned: the file's text, to free) */
int cli_generate_text(int argc, char **argv, const char **text, char **owned);
/* generate --out FILE and --run CMD: each result written to FILE ({n}: its number, 1..N) and CMD run after it
 * ({out}: that file, {n}), on this machine whether the model is here or on a server; never stored */
typedef struct cli_gen_dest {
    const char *out, *run;
    int results, failed; /* results put; --run commands that failed */
    char **files;        /* the files written, for --json */
    int *codes;          /* each --run's exit code (-1: none ran) */
} cli_gen_dest;
int cli_gen_dest_option(cli_gen_dest *d, const char *opt, const char *val); /* 1: --out or --run taken */
int cli_gen_dest_check(const cli_gen_dest *d, long count);                    /* 0, or 1 with the error printed */
int cli_gen_dest_put(cli_gen_dest *d, int n, const char *prime, const char *text); /* 0, or 1: the file failed */
int cli_gen_dest_end(cli_gen_dest *d); /* --json's "outputs"; 1 when a file or a --run failed */
void cli_gen_window_note(int window);  /* the text goes past the model's context window (nmz_gen_window): said */
void cli_gen_stopped(void);            /* after Ctrl-C (cli_ctrl_c): said (--json: "interrupted") */
/* generation settings stored with a text model: set length N | temperature X | end TEXT */
typedef struct cli_gen_set {
    int has_length, length, has_temperature, has_end, has_chat_user, has_chat_agent;
    double temperature;
    const char *end, *chat_user, *chat_agent;
} cli_gen_set;
int cli_gen_setting(int argc, char **argv, int *i, cli_gen_set *gs);
void cli_print_gen_settings(int length, double temperature, const char *end); /* one line, with its newline */
void cli_json_gen(int length, double temperature, const char *end);
void cli_print_chat_format(const nmz_net *net); /* `chat user "..." agent "..."`, or how to set them; --json "chat" */
void cli_print_chat_text(const char *user, const char *agent); /* the same from the prefixes (NULL: none) */
void cli_print_text_line(const char *line, long long params); /* after `new text` */           /* --json: "generate": {...} */
void cli_text_escape(int on);                         /* generate --escape */
void cli_put_text(const char *p, size_t n);           /* generated text, escaped with --escape */
int cli_load_data_ex(cli_state *st, const char *spec, int want_test, const cli_data_opts *d, nmz_dataset **out);
/* FILE, glob patterns and @LIST arguments -> files (malloc'd) */
int cli_expand_files(int n_specs, char **specs, char ***out, int *n_out);
void cli_free_files(char **v, int n);
/* print one code point readably ("a", "⏎" for newline, "␣" for space; ASCII
 * mode: \n, ' ', U+0645) into buf */
const char *cli_char_label(uint32_t cp, char *buf, size_t n);

/* platform.c — the only file that talks to the operating system */
double cli_now(void);       /* seconds, monotonic where available */
/* NEUROMZ_TIMING=1: where a call's time goes, one line per step on stderr
 * ("timing: 0.0123 s (+0.0040) what"). Off: nothing is measured. */
void cli_timing_init(void);
int cli_timing_on(void);
void cli_timing(const char *fmt, ...);
int cli_stdout_is_tty(void);
int cli_stdin_is_tty(void);
/* client.conf's default place (%APPDATA%, $XDG_CONFIG_HOME or ~/.config) */
void cli_client_config_path(char *out, size_t n);
int cli_term_width(void);   /* columns of the terminal (80 if unknown) */
int cli_colour(void);       /* ANSI colours on stdout: a terminal, no NO_COLOR */
int cli_home_dir(char *out, size_t n); /* HOME / USERPROFILE; 0 = found */
/* a password from the terminal without echo, else a line of stdin; 0 = ok */
int cli_read_password(const char *prompt, char *out, size_t n);
/* the first line a shell command prints (password_command); 0 = it exited 0 */
int cli_command_line(const char *cmd, char *out, size_t n);
/* CMD through the system's shell on this machine; its exit code, or -1 (platform.c) */
int cli_shell_run(const char *cmd, int out_to_err);
int cli_make_parents(const char *file); /* the folders of a file's path, made where missing; 0 = there */
/* an environment variable as UTF-8 (Windows: not the ANSI code page); 0 = set and not empty */
int cli_env_utf8(const char *name, char *out, size_t n);
/* Windows: UTF-8 console output and UTF-8 argv; elsewhere nothing */
void cli_console_init(int *argc, char ***argv);
int cli_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y); /* every row, lazy windows too */
const char *cli_job_state_phrase(const char *state); /* "is running", "has succeeded", "was cancelled" */
#define CLI_S(n) ((n) == 1 ? "" : "s") /* a plural's ending: "%d row%s", n, CLI_S(n) */
FILE *cli_fopen(const char *path, const char *mode); /* UTF-8 file names everywhere */
FILE *cli_fopen_private(const char *path, const char *mode); /* the user's only: 0600 */
int cli_open_to_others(const char *path, unsigned *mode);    /* group/other permission bits */
int cli_file_exists(const char *path);               /* a regular file */
int cli_replace_file(const char *tmp, const char *path); /* tmp becomes path, in one step; 0 = ok */
int cli_remove_file(const char *path);               /* 0 = removed */
long long cli_file_size(const char *path);           /* -1 when it is not a file */
int cli_fseek64(FILE *f, long long offset);         /* from the start, past 2 GiB too; 0 = ok */
/* a file's size and modification time (ns), for the client's hash cache; 0 = ok */
int cli_file_stamp(const char *path, long long *size, long long *mtime);
int cli_has_wildcard(const char *s);
/* the files a pattern matches, sorted bytewise (malloc'd); 0 = ok, also with none */
int cli_glob(const char *pattern, char ***out, int *n);
int cli_glob_all(const char *pattern, char ***out, int *n); /* folders too */
/* --json: what a command prints to stdout and stderr, captured (temporary files) */
int cli_capture_begin(void);
void cli_capture_end(char **out_text, char **err_text);

/* cmd_train.c: every row's predictions as CSV (%.9g), "-" = stdout */
int cli_write_predictions(cli_state *st, const char *path, const nmz_dataset *ds, const float *y, int header,
                          int with_targets);
/* cmd_show.c: an importance result, printed and in --json (local and remote) */
void cli_print_importance(const nmz_importance *imp, const char *data);
/* util.c: an output value as both modes print it (%.6g; JSON and files: full precision) */
const char *cli_fmt_output(float v);
const char *cli_fmt_size(long long n, char *buf, size_t len);   /* "6 KB" */
const char *cli_fmt_count(long long n, char *buf, size_t len);  /* "124.4M" */
int cli_strcasecmp(const char *a, const char *b);
int cli_test_numbers(int argc, char **argv); /* `test 1 1`: 1 = refused */
void cli_wrote_file(const char *what, const char *path);       /* "trace -> t.json (6 KB)" */
void cli_json_file(const char *path);                          /* --json: "file", "bytes" */
/* commands.c: a trace as one JSON object {"model", "input", "target", "forward", "loss", "backward", "update"};
 * input: x[nx] or text (sequence models: the text, ids as targets) */
int cli_write_trace(const char *path, const nmz_trace_recorder *rec, const char *model, const float *x, int nx,
                    const char *text, const float *t, int nt);

/* json.c: --json, one object per command */
int cli_json_enabled(void);
void cli_json_enable(int on);
void cli_json_reset(void);
void cli_json_str(const char *k, const char *v); /* k NULL inside arrays */
void cli_json_num(const char *k, double v);
void cli_json_timing(double at, double step, const char *what); /* NEUROMZ_TIMING with --json */
void cli_json_float(const char *k, float v);
void cli_json_int(const char *k, long long v);
void cli_json_bool(const char *k, int v);
void cli_json_null(const char *k);
void cli_json_begin_obj(const char *k);
void cli_json_end_obj(void);
void cli_json_begin_arr(const char *k);
void cli_json_end_arr(void);
void cli_json_floats(const char *k, const float *v, int n);
#define CLI_JSON_OFF 0
#define CLI_JSON_ONE 1   /* --json: one object for the run */
#define CLI_JSON_LINES 2 /* --jsonl: one line per step, as it ends */
int cli_json_lines(void);
void cli_json_step(const char *name, int rc, const char *err_text); /* after a command (cli_run) */
void cli_json_run_error(const char *msg, const char *hint);          /* an error outside every step */
void cli_json_finish(const cli_state *st, int rc);                   /* the run's object (main) */
void cli_json_train(const nmz_train_result *r, int files, int samples);
void cli_json_epoch(const nmz_epoch_info *e);
char *cli_abspath(const char *path);                 /* malloc'd; the path itself if unresolvable */

/* device.c: where networks compute (--device auto|cpu|cuda) */
int cli_device_set(cli_state *st, const char *name, int by_user); /* 0 ok, 1 bad name */
/* select the requested backend if not done yet (before a command computes) */
int cli_device_apply(cli_state *st);
/* the selected device for a settings line: value "cuda", tag "[auto]" or
 * "[yours]", and why (device name and memory, or why auto took the CPU) */
void cli_device_describe(const cli_state *st, char *value, size_t nv, const char **tag, char *why, size_t nw);
void cli_device_memory_report(void); /* on a GPU: "GPU memory: ... at most" */
int cli_show_device(cli_state *st);

/* remote*.c: the same commands against a neuromz-server */
/* choose local or remote from client.conf, --profile, --host, --token; 0 = ok */
int cli_remote_setup(cli_state *st, const char *profile, const char *host, const char *token, const char *user,
                     const char *project);
/* run argv in remote mode: *handled = 0 leaves it to the local command (show, help...) */
int cli_remote_run(cli_state *st, int argc, char **argv, int *handled);
/* compare in remote mode: a model's structure, and its last-position-only pass over text as trace events */
int cli_remote_structure(cli_state *st, const char *name, nmz_net **out);
/* a comparison's numbers for one model of the server ("ids": the text, n ids; layer_n from 1): its answer */
struct nmzp_val;
int cli_remote_survival(cli_state *st, const char *name, const int *ids, int n, int layer_n, struct nmzp_val **out);
/* trace and step of a server's model: the program's sample and view choices go there; the pass and its view are
 * made there and the view's lines are printed here (seq NULL: a model of one sample). The target is t, or classes
 * (a text model's next ids, one per element of x: sent as ids, not one-hot) */
int cli_remote_view(cli_state *st, int apply, const nmz_tensor *x, const nmz_tensor *t, const int *classes, int argc,
                    char **argv, const nmz_explain_opts *eo, const nmz_explain_seq *seq, double *loss, long *step,
                    char **lines, size_t *n_lines);
/* show gates, show attention of a server's model: the statistics computed by the server (text NULL: of the
 * model's training data there, chars from character `from`, 0 = its default); dataset gets the training
 * data's name */
int remote_gate_stats(cli_state *st, const char *text, long from, long chars, nmz_gate_stats *out, int *n,
                      char *dataset, size_t dn);
int remote_attention_stats(cli_state *st, const char *text, long from, long chars, int layer_n, int head_n,
                           nmz_attn_stats *out, int **ids, int *n, char *dataset, size_t dn);
void cli_remote_free(cli_state *st);
const char *cli_remote_where(const cli_state *st); /* "server HOST:PORT"; --verbose: profile, user, project */
const char *cli_remote_server(const cli_state *st); /* "server HOST:PORT (P)": the run's provenance line */
const char *cli_remote_on(const cli_state *st, const char *extra); /* " (on server ..., extra)" with --verbose, else "" */
/* cmd_train.c: the progress line of training (local, and remote from the server's events) */
typedef struct cli_prog {
    int every, quiet, tty, max_epochs, ce, has_val;
    int drawn; /* characters of the live line now on screen (0 = none) */
    int width; /* terminal columns */
    long epoch;     /* the epoch running, 1-based: never less than before */
    double frac;    /* the part of the run done, 0..1: never less than before */
    double t0, last_draw, loss, val;
    double after;   /* a plan's stages after this run, in seconds (jobs wait MODEL); -1: none */
    char lead[48];  /* before the line: a plan's "stage 6/87  " */
    char phase[48]; /* what the epoch is at: "training 45%", "validating 45%", "saving"; "" between epochs */
} cli_prog;
void cli_prog_init(cli_prog *p, int max_epochs, int every, int has_val, int ce, int quiet);
void cli_prog_batch(cli_prog *p, long epoch, long batch, long n_batches);
/* the passes after an epoch's mini-batches: WHAT (evaluating, validating) done of total samples, or saving (total 0) */
void cli_prog_phase(cli_prog *p, long epoch, const char *what, long long done, long long total);
void cli_prog_epoch(cli_prog *p, const nmz_epoch_info *info);
/* the line as TEXT (a server's job that waits, prepares, or counts rows or passes), with the time since t0 if
 * timed */
void cli_prog_text(cli_prog *p, const char *text, int timed);
void cli_prog_end(cli_prog *p);
/* the run's time left at its pace so far, in seconds; -1 before there is enough to tell */
double cli_prog_left(const cli_prog *p);
/* how a training run ended, for its summary line */
typedef struct cli_train_end {
    int cancelled, converged, early, ce;
    int in_training; /* (2.3.0) loss and accuracy measured as the one epoch trained, not by a pass after it */
    long epochs, best;
    double loss, target, acc, vloss, vacc, secs;
    double psnr, vpsnr; /* an image output's (NaN otherwise) */
    int batch, accumulate; /* the mini-batch and the mini-batches an update (> 1: the line says the update's samples) */
    char val_what[410]; /* " (FILES)", " (last 10% of the data)": --verbose's validation line */
    char where[300];    /* --verbose: " (on server ...)" after a remote run, "" */
} cli_train_end;
void cli_print_train_summary(const cli_train_end *e);
#define CLI_SAMPLE_LENGTH 200 /* train --sample: the characters of each sample, unless --sample-length says */
#define CLI_SAMPLE_MAX 4000 /* (the messages say 4000) */
/* "  AUC per output (validation): 1 0.93 2 0.71" when any is known; --json "output_auc" */
void cli_warn_collapse(int bit, int a, int b, int layer, double v, int epoch); /* the collapse warnings */
void cli_keep_output_metrics(const nmz_epoch_info *info, double *auc, double *acc, int *n);
void cli_print_output_accuracy(const char *what, const char *key, const double *acc, int n);
void cli_print_output_metrics(const double *auc, const double *acc, int n);
/* cmd_train.c: the epoch line of train (shared with remote training) */
void cli_print_epoch(const nmz_epoch_info *info, int ce, int has_val, double t0);
void cli_print_acc(double acc);

/* cmd_new.c */
int cmd_new(cli_state *st, int argc, char **argv);
int cmd_preset(cli_state *st, int argc, char **argv); /* the presets folder: list, show, save, delete, restore */
/* the presets shipped with the program (generated from presets/NAME.preset), ending with {NULL, NULL} */
typedef struct cli_shipped_preset {
    const char *name, *text;
} cli_shipped_preset;
extern const cli_shipped_preset cli_shipped_presets[];
/* `new`'s arguments with --preset NAME replaced by the preset's (first, then the command's own); argv[0] kept */
typedef struct cli_args {
    int argc, n_own;
    char **argv, **own;
} cli_args;
int cli_preset_args(int argc, char **argv, cli_args *out); /* 0, or 1 with the error printed */
void cli_args_free(cli_args *a);
int cli_mkdir(const char *path);                      /* 0 = made or there already */
int cli_is_dir(const char *path);                     /* 1: a folder */
char *cli_edit_line(const char *prompt); /* the shell's line on a terminal: Tab, arrows, history (edit.c) */
void cli_on_sigint(void (*fn)(int));                  /* SIGINT's handler, kept; NULL = the default */
/* Ctrl-C that stops the work running (a generation) and comes back to the shell, not the program: on, the first
 * Ctrl-C sets cli_ctrl_c, the default handler coming back (a second Ctrl-C ends the program, as when the work does
 * not answer); off: the default handler. Both clear the flag: read it before turning it off */
extern volatile sig_atomic_t cli_ctrl_c;
void cli_catch_ctrl_c(int on);
void cli_print_new_summary(const char *const *descs, const char *const *types, int n, long long params, const char *loss,
                           const char *train); /* two lines */
void cli_print_net_summary(nmz_net *net); /* as `new` prints it */

/* commands.c */
/* Run one command (argv[0] is the command name). Returns 0 on success. */
int cli_run(cli_state *st, int argc, char **argv);
void cli_state_free(cli_state *st);
void cli_print_help(const char *topic, const char *sub); /* sub: help new TYPE */

/* print.c: the symbols, the rule, and the library's views (nmz_explain_*) to standard output */
typedef nmz_explain_opts print_opts; /* the views' choices (rows, terms, --full, --at C,Y,X) */
void print_set_ascii(int ascii);
int print_is_ascii(void);
/* Pick the UTF-8 or the ASCII spelling of a symbol. */
const char *sym(const char *utf8, const char *ascii);
void print_rule(void);
void cli_print_line(const char *line, void *user); /* a view's line to standard output */
nmz_explain_opts cli_explain_opts(void);          /* --ascii, --explain, --full */
/* cmd_seq.c: commands for sequence models */
int cmd_compare(cli_state *st, int argc, char **argv);
/* cmd_chat.c: a conversation with a text model, here or on a server */
int cmd_chat(cli_state *st, int argc, char **argv);
/* a chat answer as it arrives: printed without the spaces and newlines around it (leading ones skipped, trailing
 * ones held back until more text follows); text is what was printed, the answer the history keeps */
typedef struct cli_answer {
    char *text;
    size_t len, cap;
    char *held;
    size_t n_held, cap_held;
    int started, oom;
} cli_answer;
int cli_chat_piece(void *user, const char *p, size_t n); /* user: a cli_answer; non-zero: out of memory */
/* a chat session on the server (chat.open, chat.turn, chat.close): 0, or non-zero with the error printed.
 * The turn sends g's prime, length, temperature, top-k, seed, context and stops and streams the answer to a */
int cli_remote_chat_open(cli_state *st, char *sid, size_t n);
int cli_remote_chat_turn(cli_state *st, const char *sid, const nmz_gen_opts *g, cli_answer *a, int *reused);
void cli_remote_chat_close(cli_state *st, const char *sid);
int show_gates(cli_state *st, int argc, char **argv);
int show_attention(cli_state *st, int argc, char **argv);
int show_params(cli_state *st);
int net_has_attention(const nmz_net *net);
/* net layer index of the n-th (1-based) layer with attention, or -1 */
int seq_attention_layer(const nmz_net *net, int n);
/* net layer index of the n-th (1-based) recurrent layer, or -1 */
int seq_recurrent_layer(const nmz_net *net, int n);
void print_rule(void);

#endif
