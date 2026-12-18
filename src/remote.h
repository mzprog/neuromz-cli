/* remote.h — what remote.c shares with the commands of cmd_server.c: the
 * connection, requests and their answers (inside the program only). */
#ifndef NMZ_CLI_REMOTE_H
#define NMZ_CLI_REMOTE_H

#include "cli.h"
#include "nmzp.h"

/* a request map being written: "op" first */
typedef struct req {
    nmzp_buf b;
    nmzp_mw w;
    char op[40]; /* its operation (NEUROMZ_TIMING) */
} req;

typedef struct reply {
    int status; /* 0 = the answer (v), 1 = the server's ERROR (e), -1 = no connection (e.message) */
    nmzp_val *v;
    nmzp_error e;
} reply;

/* a model's summary from a server's answer (models.create, models.grow), as `new` prints it locally */
void remote_print_summary(const nmzp_val *v);
/* the connection (made when first needed; a password login asks for the password then) */
nmzp_client *remote_client(cli_state *st);
/* "op" and, for operations in a project, "project" (the selected one) */
nmzp_mw *remote_begin(cli_state *st, req *r, const char *op);
/* send r (consumed) and wait for the answer: 0, 1 (ERROR), -1 (no connection) */
int remote_call(cli_state *st, req *r, reply *rp);
/* the request with a stream of n bytes (§8.1): "size" added, the map closed (remote_data.c) */
int upload(cli_state *st, req *r, const void *data, size_t n, reply *rp);
/* the same, the stream the n bytes of the open file `in` from where it is, read as they are sent */
int upload_file(cli_state *st, req *r, FILE *in, long long n, reply *rp);
void remote_json_val(const char *k, const nmzp_val *v); /* --json: a server's value as it is */
int remote_download(cli_state *st, req *r, nmzp_buf *out, reply *rp);
/* the same, each piece to write(user, p, n) as it arrives (nothing held in memory) */
int remote_download_to(cli_state *st, req *r, nmzp_write_fn write, void *user, reply *rp);
int remote_predict_one(cli_state *st, const float *x, int n_in, float *y, int n_out); /* show sample */
void reply_free(reply *rp);
/* the error, with the server, user and project it came from; returns 1 */
int server_error(cli_state *st, const reply *rp);
/* the project requests act in, as a name for messages */
const char *remote_project(const cli_state *st);
/* show's first lines for the current model on the server: its name there, the server and project, its version,
 * and the saved versions of it (NAME@LABEL, with the server's model-versions) */
void remote_show_heading(cli_state *st);
/* project use: remembered for this profile in client.state; 0 = ok */
int remote_remember_project(cli_state *st, const char *project);

/* jobs wait ID... (0: every job succeeded) and jobs output ID [FILE] (remote.c) */
int remote_jobs_wait(cli_state *st, int n, char **ids);
int remote_jobs_follow(cli_state *st, const char *id); /* jobs show ID --follow */
int remote_show_storage(cli_state *st, int argc, char **argv); /* show storage */
int remote_jobs_output(cli_state *st, const char *id, const char *path);
/* datasets upload FILE: the dataset's name into out */
int remote_put_data(cli_state *st, const char *file, const char *format, char *out, size_t n);

/* cmd_server.c: users, projects, settings, tokens, jobs, datasets and models, the server.
 * *handled = 0 when argv is not one of them. */
int cmd_server_run(cli_state *st, int argc, char **argv, int *handled);
/* the same words in local mode: an explanation that they need a server */
int cmd_server_local(cli_state *st, int argc, char **argv, int *handled);

#endif
