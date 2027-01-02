# The `--json` contract

`neuromz --json ...` prints **exactly one JSON object** on standard output
for the whole run, on one line, whatever the command and whether it worked.
Nothing else goes to standard output; what the program would have printed
as text is not in the object: its fields say it. The rule holds for a
one-command run, for `-m FILE` (a `load` step, then the command) and for a
shell whose standard input is a pipe (one step per line it read).
`tests/json_contract_test.sh` runs every command this way and checks it.

`--jsonl` is for streams (a long script fed to the shell, a program driving
it): one object per step, each on its own line as soon as the step ends.

The global options go anywhere on the command line (`neuromz predict 1 0
-m xor.nmz --json` is `neuromz --json -m xor.nmz predict 1 0`).

## The object

```json
{"ok": true,
 "server": {"host": "127.0.0.1:41055", "profile": "srv", "project": "p"} | null,
 "model": {...} | null,
 "steps": [{"step": "load", "ok": true, ...}, {"step": "train", "ok": true, ...}],
 "error": {"message": "...", "hint": "..."}}
```

| field | |
|---|---|
| `ok` | `true` when every step and the run itself succeeded (the exit status is then 0) |
| `server` | the server the run talked to: `host` (`HOST:PORT`), `profile` (`null` with `--host`), `project` when one was chosen; `null` for a local run |
| `model` | the model at the end of the run: locally `file` (absolute, when it has one), `params`, `unsaved: true` when it changed since it was read or saved; on a server `name` and `file` (the local file it came from); `null` when there is none |
| `steps` | one object per command the run did, in order (below) |
| `error` | only when `ok` is false: the first failure's `message`, and `hint` when the program has one (what to do instead) |
| `stopped` | only when Ctrl-C stopped the run (below): `true` |
| `timings` | with `NEUROMZ_TIMING=1`: `[{"at", "step", "what"}]`, seconds since the start and since the previous one |

A step is `{"step": NAME, "ok": BOOL, FIELDS..., "notes": [...]?, "error": {...}?}`:
`step` is the command, with its view or subcommand (`show weights`, `models
list`); `notes` are the warnings and notes it gave, present only when there
are some; `error` only when the step failed. A field that does not apply is
left out, never given a placeholder. Strings are UTF-8: a byte of a text
that is not part of a character (a generated text that stops inside one)
is U+FFFD. Numbers have full precision: float32
values `%.9g`, doubles `%.17g`, so they read back bit for bit; NaN and the
infinities are `null`. Paths are absolute where the program wrote the
file. A run that fails before any step (a bad option, client.conf, a
command refused before anything is sent) has `"steps": []` and the run's
`error`.

A key is in an object once; `upload_bytes` and `upload_wire_bytes` are the
sum over every file the step sent (its data, `--val-file`, ...).

**Ctrl-C.** When Ctrl-C ends the run (the second one in a local command
that stops at the first, the first one while the run follows a job on a
server, or a shell waiting for its input) the object is still printed:
`ok` false, `stopped` true, the steps that ended before it, and `error`
with what the text mode says (`Stopped (Ctrl-C)`, or for a followed job
`detached: job jN goes on on server ...`). The exit status is the text
mode's (130 for a followed job; a local run ends by the signal, as in the
text mode). A first Ctrl-C that only stops the command early (a local
`train` keeps the epochs it finished, `generate` the text so far) ends the
step as usual and prints no such object.

```json
{"ok": false, "stopped": true, "server": {"host": "127.0.0.1:46087", "profile": "t"}, "model": null, "steps": [],
 "error": {"message": "detached: job j15 goes on on server 127.0.0.1:46087; `jobs wait j15` follows it again, `jobs show j15` tells where it is"}}
```

## The steps, command by command

The examples are real runs (long arrays cut with `"..."`, paths shortened).

### `load`, `-m FILE`

Locally: `file`, `params`, `inputs`, `outputs`. On a server: `file` (a
local file sent), `name`, `version`, `params` (a model of the server's),
`uploaded` (`false` when the server held that very file already: it is not
sent again).

```json
{"ok": true, "server": {"host": "127.0.0.1:41055", "profile": "srv"}, "model": {"name": "xor", "file": "/home/me/xor.nmz"},
 "steps": [{"step": "load", "ok": true, "file": "xor.nmz", "name": "xor", "version": 1, "uploaded": true},
           {"step": "predict", "ok": true, "outputs": [0.953863]}]}
```

### `new`

`params`, `loss`, `layers` (each layer described); on a server also `name`.

```json
{"ok": true, "server": null, "model": {"params": 17, "unsaved": true},
 "steps": [{"step": "new", "ok": true, "params": 17, "loss": "mse",
            "layers": ["dense 2->4 (xavier init)", "activation tanh", "..."]}]}
```

### `train`

`history` (one object per epoch: `epoch`, `loss`, `accuracy`, `val_loss`,
`val_accuracy`, `lr`, `improved`), `files`, `samples`, `epochs`, `loss`,
`accuracy`, `val_loss`, `val_accuracy`, `best_epoch`, `converged`,
`norm_fit_rows`; `psnr` and `val_psnr` (dB, an image output's: the kept
epoch's, and per history entry; absent for other models);
`output_accuracy` (each output's accuracy on the training set, for
several bce outputs) and `val_output_accuracy` (on the
validation set, the kept epoch's; also per history entry); `test` has
`output_accuracy` too; `train_samples`, `val_samples` and `val_random` (the
validation rows of items and CSV rows are taken at random). On a server:
`upload_bytes` and `upload_wire_bytes` when it sent files, `job` (the job's
id) and the fields above from the job's result; a training the program
splits into stages (a plan): `jobs` (the stages' ids), each stage's
`{"type", "state"}` under its id and `succeeded`, as `jobs wait` (the
count of stages is the length of `jobs`; until 2.3.0 a second `jobs` key
gave it, and an object had that key twice). A local run stopped
by Ctrl-C has `history` (the epochs it finished), `interrupted` (`true`)
and, when `-o FILE` saved the model as it is, `file`; the summary fields
are left out.

```json
{"step": "train", "ok": true, "history": [{"epoch": 1, "loss": 0.000985243, "accuracy": 1, "val_loss": null,
 "val_accuracy": null, "lr": 0.5, "improved": false}], "files": 1, "samples": 4, "epochs": 1, "loss": 0.000985243,
 "accuracy": 1, "val_loss": null, "val_accuracy": null, "best_epoch": 0, "converged": true, "norm_fit_rows": 0}
```

### `test`

`samples`, `loss`, `accuracy`; `perplexity` for text models, `heads` for a
heads model, `confusion` for a classifier (rows = the true class, columns =
the predicted one), here and on a server, with `classes`, the classes' names
in that order, when the model names them; with `--out FILE`: `file`,
`bytes`.

```json
{"step": "test", "ok": true, "samples": 4, "loss": 0.000993317, "accuracy": 1}
```

### `predict`

One sample: `outputs`. `--rows FILE`: `rows` (an array of outputs per
line). `--data FILE`: `rows` (the count) and, with `--out FILE`, `file`
and `bytes`; on a server also `upload_bytes` and `upload_wire_bytes` when
it sent the file.

```json
{"step": "predict", "ok": true, "file": "/home/me/p.csv", "bytes": 55, "rows": 4}
```

### `trace`, `step`

`loss`, `applied` (`step`: true); `step` also `step_number` (its number;
until 2.3.0 it was a second `step` key, beside the step's name),
`loss_after` (the same input after the update), `update_norm` and
`update_max` (the update's L2 norm and largest change); with `--out
FILE.json`: `file`, `bytes`.
The file itself is one JSON object: `{"model", "input", "target",
"forward": [...], "loss": {...}, "backward": [...], "update": [...]}`, each
event with `type`, `layer`, and only what applies (`time_step`, `detail`,
`scalars`, `items` with `shape` and `data`).

```json
{"step": "trace", "ok": true, "file": "/home/me/t.json", "bytes": 4835, "loss": 0.00147828, "applied": false}
```

### `gradcheck`

`checked`, `failures`, `kinks`, `max_abs_error`, `passed`.

```json
{"step": "gradcheck", "ok": true, "checked": 19, "failures": 0, "kinks": 0, "max_abs_error": 3.94819e-07, "passed": true}
```

### `show` and its views

* `show`: `inputs`, `outputs`, `layers` (`type`, `description`, `params`),
  `loss`, `params`, `steps`, `normalization`?, `classes`?
* `show weights`: the same, and `weights` (`layer`, `tensor`, `shape`,
  `values`: each row's first 12 columns, `columns_kept: 12`, or all of
  them with `--full`); `--out FILE.csv`: `file`, `bytes`, `parameters`
* `show params`: `params`, `parameters` (`layer`, `type`, `name`, `shape`,
  `count`, `component`, `decay`)
* `show filters`: `conv_layers` (`layer`, `filters`, `channels`,
  `kernel_h`, `kernel_w`, `weights`)
* `show vocab`: `size`, `characters` (`codepoint`, `count`)
* `show sample N`: `sample`, `inputs`, `outputs`, `targets`; with window options `raw`, `scaled` and (a model with input normalization) `normalized`, each the window row by row
* `show gates`: `gated_layers` (`layer`, `type`, `units`)
* `show attention`: `characters`, `window`, `layer`, `head`
* `show importance`: `samples`, `repeats`, `base_loss`, `scale_ratio`,
  `groups` (`rank`, `name`, `inputs`, `delta`, `ci95`, `weight_rms`,
  `verdict`, `no_effect`, `repeats`?, `targets`?, `targets_ci95`?), `seeds`?, `target_base`?
* `show stages` (round 6c, the network explorer's stages): `stages`
  (`stage` from 1, `name`, `layer` from 0, `source`: the stage it reads, 0
  the network's inputs, `units`, `inputs`, `links`: `"none"`, `"dense"`,
  `"one_to_one"`, `"kernel"` or `"table"`, `kernel`, `bias`, `values`,
  `activation`: its name or null)
* `show weights --stage S`: `stage`, `name`, `links`, `kernel`, `units`
  (`[first, last]`, from 1), `inputs` (`[first, last]`, from 1) or, for a
  `table` stage (an embedding), `tokens` (`[first, last]`, token ids from
  0), `bias` (a list, the neurons'; absent when the stage has none),
  `weights` (a list a neuron: its inputs' weights, or a `kernel` stage's
  filter's kernels channel after channel; absent for a stage with no
  weights)
* `show values --text T --stage S` (or `show values X1 ... Xn --stage S`
  on a model of numbers): `text` (as read, `\n` a line break) or `inputs`,
  `tokens` (the labels of the text's units), `pos` (from 0), `stage`,
  `name`, `activation`, `units` (`[first, last]`), `input`, `z`, `a` (a
  number a neuron each)

```json
{"step": "show weights", "ok": true, "stage": 2, "name": "layer 2 · rnn", "links": "dense", "kernel": 1,
 "units": [3, 4], "inputs": [1, 3], "bias": [0, 0], "weights": [[0.041, -0.135, 0.2], [0.11, 0.093, -0.102]]}
{"step": "show values", "ok": true, "text": "ann", "tokens": ["a", "n", "n"], "pos": 2, "stage": 2,
 "name": "layer 2 · rnn", "activation": "tanh", "units": [1, 2], "input": [-0.2, 0.18], "z": [-0.16, 0.17],
 "a": [-0.16, 0.168]}
```

* `show device`: `device`, `ready`, `requested`; with `--full` also
  `cpu_kernels`, `cpu_isa`, `gpu_driver`?, `cudnn`?, `protocol`. On a
  server: `device`, `ready`; with `--full` also `gpu_thread_states`?,
  `gpu_held_mb`?, `server_gpu_driver`?, `server_cudnn`?,
  `server_cpu_kernels`?, `gpu_released`?, `protocol` (the one both sides
  speak)
* `show server`: `server`, `version`, `uptime_s`, `user`, `role` and
  `role_project` (when you have a role in a project), `usage_bytes`,
  `limits` (those in force for you)
* `show server --full`, or for an admin: every field of its text:
  `server_build`, `server`, `version`, `protocol`, `library`,
  `library_build`, `uptime_s`, `auth_mode`, `user`, `auth`, `token` (the
  token's name, when you came with one), `project` (your default),
  `role` and `role_project`?, `limits` (the server's), `datasets_mb` and
  `datasets` (the server's object: `mb`, `peak_mb`, `held`,
  `available_mb`, ...), `model_cache_models`, `model_cache_mb` and
  `model_cache` (`models`, `in_use`, `mb`, `limit_mb`, `idle_minutes`,
  `hits`, `misses`, ...), `authentication` (`mode`, `methods`,
  `password_iterations`, `max_failures`, `lockout_s`), `settings`
  (`project`, `values`: each setting in force and where it comes from),
  `capabilities`, and `lacks` (the capabilities this program uses that
  the server lacks) when there are some

```json
{"step": "show server", "ok": true, "server": "neuromz-server", "version": "2.1.0", "uptime_s": 146, "user": "trainer",
 "role": "trainer", "role_project": "default", "usage_bytes": 106587, "limits": {"max_concurrent_jobs": 2,
 "max_queued_jobs": 16, "max_epochs": 10000, "max_keep_alive_minutes": 240}}
```

### `generate`, `chat`

`generate`: one running text: `seed`, `text` (the whole text, the
prime and every token after it) and, locally, `cached_tokens`; several (`--count`): `texts` (`seed`, `text`); a line-per-item
model: `items` (`text`, `known`). A diffusion model: `seed` and `files` (the PNGs written, in order). With `--out` or `--run`: `outputs`, one per result (`n`,
`file`: the file written, `run_exit`: the command's exit code, -1 when none ran). `chat --say`: `turns` (`user`, `agent`, `cached`: positions of the prompt the session's cache gave); a turn that fails is not in `turns`: the chat goes on to the next prompt, and the step is `ok` false with the first failure's `error`.
`set` and `show` of a text model: `chat` (`user`, `agent`: the turn format, `""` = none).
`preset list`: `presets` (`name`, `summary`: the file's first comment, `args`, `newer_shipped`: an edited copy while the program ships another version); `preset show`: `summary`,
`args`, `training` (the model's training settings, as `show`'s); `preset restore`: `restored` (the names written).
`show`: `training`, every training setting by name (`{"optimizer": "adam", "lr": "0.001", ...}`).

```json
{"step": "generate", "ok": true, "items": [{"text": "ubJRisYxAMNPRRaKYKtFugNhJstgkqBzHzWaDOHHhrvR", "known": false}, "..."]}
```

`generate TEXT --top N` (the text chosen one unit at a time, round 6b) is one step like any other, written
when the choosing ends (the run's object has no line per choice: `--json` prints one object, `--jsonl` one line
per command): `top`, `prime`, `text` (the whole text: the prime and the units chosen), `units` (`"tokens"` or
`"characters"`), `ids` (the text's unit ids, the prime's and then the chosen ones), `chosen` (each choice in
order: `choice`, its number in the list, `id`, `text` (the unit as `tokenize` shows it, `␣` a space),
`bytes` (hex), `p`), `next` (the list it ended at: `id`, `text`, `bytes`, `p`) and `interrupted` (`true` when
Ctrl-C ended it). The numbers are read from standard input, one a line; the lists and the questions are not
in the object (they are the text mode's), and a line that is no number of the list is in the step's `notes`.

```text
$ printf '2\n1\n0\n' | neuromz --json -m names.nmz generate an --top 3
```

```json
{"step": "generate", "ok": true, "top": 3, "prime": "an", "text": "andd", "units": "characters", "ids": [1, 10, 4, 4],
 "chosen": [{"choice": 2, "id": 4, "text": "d", "bytes": "64", "p": 0.21001558123852121},
            {"choice": 1, "id": 4, "text": "d", "bytes": "64", "p": 0.50151769814947544}],
 "next": [{"id": 4, "text": "d", "bytes": "64", "p": 0.50723922895733298}, {"id": 6, "text": "f", "bytes": "66", "p": 0.087810737016973089},
          {"id": 0, "text": "⏎", "bytes": "0a", "p": 0.076867403278408991}]}
```

(a small character model of a few names, trained a little: its probabilities.)

### `embed`, `collections`, `search`, `--context` (2.3.0, round 6d)

* `embed`: `model` (the model file here, its name on a server), `model_version` (a server's), `dim`, `pool`
  (`"mean"` or `"last"`), `tokens` (the units read), `vector` (D numbers, length 1); with `--out`: `file`, `bytes`.
* `collections create` and `collections show`: `collection`, the collection. Here: `name`, `file`, `model` (the model
  file), `fingerprint`, `dim`, `items`, `removed`, `size` (bytes with the index), `indexed`, `index_size`,
  `sources`, `next_id`, `created`, `changed` (unix seconds). On a server the server's object: `name`, `owner`,
  `project`, `model`, `model_version`, `model_version_oldest`, `model_now` (`null`: the model is gone), `dim`,
  `items`, `removed`, `size`, `index_size`, `indexed`, `sources`, `next_id`, `created`, `changed`, `writing` (the
  collect job writing it, or `null`). `show` adds `sources` (`source`, `items`) and with `--items` `items` (`id`,
  `source`, `start`, `end`, `line`, `text`; on a server `version` too).
* `collections list`: `collections` (the collections, as above).
* `collections add NAME TEXT...`: `collection`, `ids`, `added`. `collections add NAME --file FILE...`:
  `collection`, `files` (`file`, `ok`, `items`, `first_id`, `last_id`; here `bytes`, the file's; on a server `job`,
  `upload_bytes`, `upload_wire_bytes` and `ids`: `[[first, last], ...]`), `added`, the files' sum as the step's
  `bytes` here and `upload_bytes` / `upload_wire_bytes` on a server (as train's), and `interrupted` when Ctrl-C
  stopped it here (the items added stay); with `--detach` the job object and `detached`, as train's.
* `collections remove`: `collection`, `removed`; on a server `missing` (the ids it did not have).
* `collections delete`: as `models delete`: `dry_run`, `items` (`name`, `size`, `freed`, `items`; here `file`),
  `freed`, and when it deleted `deleted` (the names). Without `--yes` nothing is deleted (it cannot ask).
* `search`: `collection`, `search` (`"exact"` or `"hnsw"`), `k`, `model_version` (a server's), `search_ms` (the
  search's own time, the embedding of the text not counted), `hits` (`id`,
  `score`: the cosine similarity, `source`: `""` for a single text, `start`, `end`, `line`, `text`), best first.
* `generate TEXT --context NAME`: generate's fields, plus `context` (`collection`, `search`, `items`: the hits used,
  as `search`'s, `dropped`: the ids that did not fit the window) and `prompt` (the whole text the model read; `text`
  is still the question and what followed). `--prompt-only`: `context` and `prompt` alone, nothing generated.
* `chat --context NAME`: each turn of `turns` has `context` as above.
* `set context-layout`, `context-item`, `context-k`: `context_settings` (`layout`, `item`, `k`; `""` and `0`: unset).

```json
{"step": "search", "ok": true, "collection": "notes", "search": "exact", "k": 2,
 "hits": [{"id": 88, "score": 0.849700987, "source": "doc1.txt", "start": 2550, "end": 2588, "line": 12,
           "text": "and on. Sat a hills rivers rivers sat "}, "..."]}
```

### `compare`

`models` (`file`, `kind`, `last_loss`, `h_left`: what is left of the
gradient at the first step).

### `save`, `pack`, `import`, `set`, `reinit`, `version`, `help`

* `save`: `file`, `bytes`, `optimizer`; on a server also `name`
* `pack`: `file`, `bytes`, `in`, `rows`, `cols`, `bytes_in`, `columns`,
  `f64_columns`, `version`
* `import`: `params`, `context`
* `set`: `training` (every training setting by name, its value as `set` takes it: `{"lr": "0.005", ...}`)
  when one changed, `generate`, `chat`, or `device`
* `reinit`: `seed`
* `version`: `version`; with `--full`: `build`, `library`,
  `library_build`, `protocol`, `protocol_build`
* `help`: `commands` (`group`, `name`, `summary`); `help COMMAND`:
  `command`, `usage`, `details`
* `clear`, `quit`: no fields

```json
{"step": "save", "ok": true, "file": "/home/me/copy.nmz", "bytes": 528, "optimizer": true}
```

### The server's commands

The lists hold the server's objects as they are (PROTOCOL §13):
`models list`: `models`; `datasets list`: `datasets`; `jobs list`:
`jobs`; `batch list`: `batches`; `show progress-status`: `batches` and
`jobs`; `project list`: `projects`; `user list`: `users` (every user: the
program reads the server's pages until the last); `token list`: `tokens`.
`user show NAME`: `user`; `project show NAME`: `project`. `batch create`:
`batch` (its id). `jobs
show ID`: `job` (a running importance job's has `partial`: the groups finished so far). `jobs
prune`: `pruned` (`deleted`, `batches`, `followed`, `dry_run`). `quota show`, `retention show`, `settings show`:
`level`, `target`, `settings`, `usage`?. `models delete` and `datasets
delete`: `deleted` (every name deleted: a model's saved versions too);
`models delete --latest`: `restored` (`model`, `from`) for each model that
went back to a version. The deletes (`models delete`, `datasets delete`,
`datasets truncate`; 2.3.0, round 5e) also have what they listed before
they deleted: `dry_run` (the command was `--dry-run`: nothing was deleted,
and there is no `deleted`), `items`, `listed` (the listed bytes in all),
`freed` (the bytes the delete really frees, the server's figure; null when
the server cannot tell), `freed_known`, `kept` (each file that stays:
`what`, `bytes`, `why`, the server's own sentence) and `note` (an older
server: why `freed` is null). `models delete`'s `items`: one per name given,
`name`, `kind` (`model`, `version`, `latest`), `deleted` (the names it
takes), `restored_from`?, `size` (listed), `freed`, `kept`, `blocked_by`? (the
job that uses the model: the delete itself is refused while it does). `datasets
delete`'s and `truncate`'s `items`: the server's, `name`, `size`, `freed`
(its file and its parsed copy: it can be more than `size`), `parts`,
`models`; with them `unlinked` (`name`, `models`, `kept_for`: a dataset
another model also used, which only loses its link to those named),
`models` (`-m`: `name`, `datasets`, `known`, `note`?) and `blocked`
(`name`, `jobs`, `batches`: the jobs that wait, run or are paused and read
it; the delete itself is refused while they do); `truncate`'s also
`waiting_or_running` (`jobs`, `batches`: every one of the project, any of
which stops it). After a real delete
`done` has the same keys for what it removed (the figures above are those
of the list made first, also with `--yes`, which only skips the question;
an older server has no `done`). An older server's items have `freed` null. Without `--yes`
and with `--json` nothing is deleted (`error`: the command cannot ask):
NeuroMZ Lab runs `--dry-run --json`, shows its own dialog, then `--yes`. `models rename`: `model` (the new name), `renamed`
(`from`, `to` for the model and each version). `datasets upload`: `datasets` (`file`, `name`,
`upload_bytes`?, `upload_wire_bytes`?, `ok`). A job run with `--detach`:
`job` (the job object, as `jobs show` gives it; a plan's last stage, with
`jobs`, the stages' ids, before it), `state`, `detached`, `batch` when it
is in one, and `error` when it failed while it prepared. **Changed in
2.3.0, and scripts must follow it:** `job` was the job's id, a string
(`"job": "j5"`); it is the object now, its id in `job.id`. `jobs wait`:
each job's `{"type", "state"}` under its id, `succeeded`, `jobs` (the
count), and the fields of what each job made. `jobs output ID`: no fields
(the rows go to standard output); with `--out FILE`: `file`, `bytes` (it
goes on from the part an interrupted run left in `FILE.part`). `jobs cancel`: `jobs`, `cancelled`, and for each job cancelled its `job` under its id. `release`: `freed_mb`, `held_mb`,
`context_released`.

```json
{"step": "models list", "ok": true, "models": [{"name": "xor", "project": "default", "owner": "trainer",
 "storage": "server", "version": 1, "size": 528, "upload_sha256": "769dd8e6...", "params": 17, "...": "..."}]}
```

## Failures

```json
{"ok": false, "server": null, "model": {"file": "/home/me/xor.nmz", "params": 17},
 "steps": [{"step": "load", "ok": true, "file": "xor.nmz", "params": 17, "inputs": 2, "outputs": 1},
           {"step": "train", "ok": false, "error": {"message": "cannot read data: no file /home/me/missing.csv"}}],
 "error": {"message": "cannot read data: no file /home/me/missing.csv"}}
```

A server's refusal has `code`, the server's name for it (`not_found`, `conflict`, `invalid_name`, `unauthorized`,
`forbidden`, `quota_exceeded`, ...: PROTOCOL.md's §11) beside its message, which is the server's own words (since
2.3.0 the text and the message no longer begin with the name):

```json
{"step": "models delete", "ok": false, "error": {"message": "on server 127.0.0.1:40421: no model named 'x' in project default",
 "code": "not_found"}}
```

`test 1 1` (numbers where a data file goes):

```json
{"step": "test", "ok": false, "error": {"message": "test takes a data file (CSV, .nmzd, mnist), not numbers",
 "hint": "one sample is `predict 1 1`"}}
```

## `--jsonl`

```text
$ printf 'load xor.nmz\npredict 1 1\n' | neuromz --jsonl
{"step": "load", "ok": true, "file": "xor.nmz", "params": 17, "inputs": 2, "outputs": 1}
{"step": "predict", "ok": true, "outputs": [0.0402187]}
```

A failure outside every step (a bad option) is one line `{"ok": false,
"error": {...}}`; Ctrl-C (above) one line `{"ok": false, "stopped": true,
"error": {...}}`.

## Changes in 2.3.0

`show server` (`--full`, or an admin's), `user show` and `project show`
have every field of their text; `user list` has every user (it stopped at
1000); a job run with `--detach` has the job object in `job` (it was the
id: **a script that read it as the id reads `job.id` now**);
Ctrl-C prints the `stopped` object (it printed nothing); `upload_bytes`
and `upload_wire_bytes` are in a step once, their sum (a step that sent
two files had each twice).

**2.3.0, round 6a.** An error from a server has `code` (above). `show device` and `set device` have `machine`
(`"local"` this computer, `"server"` the server's). New steps: `tokenize` (`count`, `unknown`, `units`, `tokens`
`[{"id", "text", "bytes"}]`, the bytes in hex; id -1 for a character the vocabulary lacks), `predict TEXT` on a
text model (`text`, `top`, `next` `[{"id"?, "text", "p"}]`), `show vocab --full` of a BPE model (`size`, `recipe`,
`editable`, `why_not`, `tokens` `[{"id", "text", "bytes", "special"?, "required"?, "merge"?: [A, B]}]`), `vocab`
(`dry_run`, `remove` `[{"id", "text", "with"?}]`, `count`; removed: `added`, `also_gone`?, `size`), `batch pause` /
`batch resume` (`batch`, `model`?, `paused` / `resumed`: the job ids), `status --export` (`export`, `format`,
`stages`, `rows`, `batch`?), `project set` (`project`, `description`). A train step with several `--val-file` has
`val_losses` and `val_accuracies` (each file's, at the kept epoch), and its `history` epochs too.

**2.3.0, round 6b.** `generate TEXT --top N` (above: `top`, `prime`, `text`, `units`, `ids`, `chosen`, `next`,
`interrupted`?). `predict TEXT --top N` on a server older than round 6a (which gives its ten) has the note that
says so in the step's `notes`, as the text mode says it (it was printed in the text only). `predict`'s `top` is N as asked,
past 2^31 too (it was cut at 2147483647). A text that holds the byte 0x00 (a byte-level BPE model can make one) is
written whole, the byte as `\u0000` (it was cut there).

**2.3.0, round 6c.** The network explorer's views, new steps: `show stages`, `show weights --stage S`, `show
values` (above). On a server without the explorer (capability `explore`) they fail, the message saying the server
is older. `chat`'s turns and `train --sample`'s samples are whole when they hold the byte 0x00 (the history and the
sample were cut there).

**2.3.0, round 6d.** New steps: `embed`, `collections` (`create`, `list`, `show`, `add`, `remove`, `delete`),
`search`, and `context` / `prompt` in `generate` and `chat`'s turns with `--context NAME` (above); `set` has
`context_settings`. `show values` of a model of numbers has the position read in `pos` (0 for a stage of one
position), not the -1 asked. On a server without collections (capability `collections`) the new steps fail, the
message saying the server is older.

## Changes from 2.0.0

2.0.0 printed one object per command (`{"command": ..., "ok": ...,
"output": [the printed lines], "messages": [...]}`), so `-m FILE` gave two.
2.1.0 prints one object per run with `steps`; the printed text is gone
(`output`, `messages`), warnings are `notes` when there are some, and an
error is `{"message", "hint"}`. `trace --json FILE` and `show weights --csv
FILE` became `--out FILE` (`--json` is a global option only); `pack`'s
`out` and `bytes_out` and `predict`'s and `test`'s `out` became `file` and
`bytes`.
