/* remote_internal.h — private to the remote mode's sources (remote.c,
 * remote_config.c, remote_data.c, remote_run.c): the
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
    int ce, has_val, ended, every, max_epochs, quiet, ran, held; /* held: it waited for room in the queue */
    int warned; /* the collapse warnings printed (bits 1, 2, 4) */
    double t0;
    double secs; /* the end: the job's own time, the server's (-1: not given, then since t0) */
    /* the end: the final job object's parts */
    char state[16], out[80], err_name[40], err_msg[700];
    long long epochs, best;
    double loss, acc, vloss, vacc, peak, target, setup;
    double psnr, vpsnr; /* an image output's (NaN: not one) */
    cli_prog line; /* the progress line */
    int converged, early, has_early, detached;
    int in_training; /* the result's measured_in_training (2.3.0; an older server: never) */
    long long norm_fit_rows;  /* the rows the input normalization was fitted on in this job */
    long long n_train, n_val; /* the samples that trained and validated (0: an older server), and whether the */
    int val_random;           /* validation rows were taken at random (items, CSV rows) */
    char type[16], model[80], dataset[80];
    nmzp_buf result; /* the end's "result", encoded (predict and importance jobs) */
    double auc[64], out_acc[64]; /* the kept epoch's val_auc and val_output_accuracy */
    double ev_auc[64], ev_acc[64]; /* the epoch event's */
    int n_auc;
    long long batch, accumulate; /* the result's mini-batch and mini-batches an update */
    const char *sample;          /* train --sample: its prime (its texts come as "sample" events) */
} follow;

/* functions of remote.c shared between its files */
void state_path(char *out, size_t n);
int password_for(cli_state *st);
const char *with_files(const char *msg, char *buf, size_t n);
int need_model(cli_state *st);
void random_name(char *out, size_t n, const char *prefix);
void name_from_file(const char *file, char *out, size_t n);
long file_read(void *user, void *buf, size_t max); /* nmzp_read_fn of a FILE * */
int remote_file_sha256(const char *file, char hex[65]); /* through client.hashes; 0 = ok */
/* remote_data's kind: DATA_SEQUENCE, a sequence model's file (a text file goes as text); DATA_IMAGES, a model
 * that reads images (a CSV names them: those the server lacks go first) */
enum { DATA_SEQUENCE = 1, DATA_IMAGES = 2 };
int remote_data(cli_state *st, const char *spec, int want_test, int kind, char *out, size_t n);
int model_info(cli_state *st, reply *rp);
int is_sequence(const reply *info);
int data_kind(const reply *info);    /* remote_data's kind for models.describe's model */
int image_output(const reply *info); /* models.describe's "image_output": an image-output model (C:out) */
int is_diffusion(const reply *info); /* models.describe's "diffusion": a diffusion model (its image_output: what it writes) */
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
