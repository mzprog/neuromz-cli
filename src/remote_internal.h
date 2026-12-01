/* remote_internal.h — private to the remote mode's sources (remote.c,
 * remote_config.c, remote_data.c, remote_run.c; decision C39): the
 * functions another of them calls. */
#ifndef NMZ_CLI_REMOTE_INTERNAL_H
#define NMZ_CLI_REMOTE_INTERNAL_H

#include "cli.h"
#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"


/* the remote commands' requests: begin(&r, "op") starts one on the cli_state st in scope */
#define begin(r, op) remote_begin(st, (r), (op))

/* a job followed to its end (train, predict and importance jobs) */
typedef struct follow {
    int ce, has_val, ended, every, max_epochs, quiet, ran, held; /* held: it waited for room in the queue (S46) */
    double t0;
    /* the end: the final job object's parts */
    char state[16], out[80], err_name[40], err_msg[700];
    long long epochs, best;
    double loss, acc, vloss, peak, target, setup;
    int converged, early, has_early, detached;
    char type[16], model[80], dataset[80];
    nmzp_buf result; /* the end's "result", encoded (predict and importance jobs) */
} follow;

/* functions of remote.c shared between its files */
void state_path(char *out, size_t n);
int password_for(cli_state *st);
const char *with_files(const char *msg, char *buf, size_t n);
int upload(cli_state *st, req *r, const void *data, size_t n, reply *rp);
int need_model(cli_state *st);
void random_name(char *out, size_t n, const char *prefix);
void name_from_file(const char *file, char *out, size_t n);
char *read_all(const char *path, size_t *n);
int remote_data(cli_state *st, const char *spec, int want_test, int sequence, char *out, size_t n);
int model_info(cli_state *st, reply *rp);
int is_sequence(const reply *info);
int cross_entropy(const reply *info);
int fetch(cli_state *st);
int fetch_values(cli_state *st, const int *layers, int n_layers, int max_columns);
void device_arg(cli_state *st, nmzp_mw *w);
int fetch_caps(cli_state *st);
int need_cap(cli_state *st, const char *cap, const char *what);
void put_selection(nmzp_mw *w, const cli_data_opts *d);
int selection_caps(cli_state *st, const cli_data_opts *d);
void keep_alive_arg(cli_state *st, nmzp_mw *w);
int predict_job(cli_state *st, const char *ds, const cli_data_opts *d, int with_targets, long limit, const char *path, follow *s);
int r_test(cli_state *st, int argc, char **argv);
int r_predict(cli_state *st, int argc, char **argv);
int r_generate(cli_state *st, int argc, char **argv);

#endif
