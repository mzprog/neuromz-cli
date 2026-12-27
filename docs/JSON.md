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

## The steps, command by command

The examples are real runs (long arrays cut with `"..."`, paths shortened).

### `load`, `-m FILE`

Locally: `file`, `params`, `inputs`, `outputs`. On a server: `file`, `name`,
`version`, `uploaded` (`false` when the server held that very file
already: it is not sent again).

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
validation rows of items and CSV rows are taken at random); on a server
also `job`. A local run stopped by Ctrl-C has `history` (the epochs it
finished), `interrupted` (`true`) and, when `-o FILE` saved the model as
it is, `file`; the summary fields are left out.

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
and `bytes`.

```json
{"step": "predict", "ok": true, "file": "/home/me/p.csv", "bytes": 55, "rows": 4}
```

### `trace`, `step`

`loss`, `applied` (`step`: true); `step` also `step` (its number),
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
  `verdict`, `no_effect`, `repeats`?, `targets`?), `seeds`?, `target_base`?
* `show device`: `device`, `ready`, `requested`; with `--full` also
  `cpu_kernels`, `cpu_isa`, `gpu_driver`?, `cudnn`?
* `show server`: `server`, `version`, `uptime_s`, `user`, `role`,
  `usage_bytes`, `limits` (those in force for you); with `--full`, or for
  an admin, the server's limits, caches and capabilities

```json
{"step": "show server", "ok": true, "server": "neuromz-server", "version": "2.1.0", "uptime_s": 146, "user": "trainer",
 "role": "trainer", "usage_bytes": 106587, "limits": {"max_concurrent_jobs": 2, "max_queued_jobs": 16, "max_epochs": 10000,
 "max_keep_alive_minutes": 240}}
```

### `generate`, `chat`

`generate`: one running text: `text` (and `cached_tokens` in a shell
session); several (`--count`): `texts` (`seed`, `text`); a line-per-item
model: `items` (`text`, `known`). A diffusion model: `seed` and `files` (the PNGs written, in order). With `--out` or `--run`: `outputs`, one per result (`n`,
`file`: the file written, `run_exit`: the command's exit code, -1 when none ran). `chat --say`: the turns (`user`, `agent`, `cached`: positions of the prompt the session's cache gave).
`set` and `show` of a text model: `chat` (`user`, `agent`: the turn format, `""` = none).
`preset list`: `presets` (`name`, `summary`: the file's first comment, `args`, `newer_shipped`: an edited copy while the program ships another version); `preset show`: `summary`,
`args`, `training` (the model's training settings, as `show`'s); `preset restore`: `restored` (the names written).
`show`: `training`, every training setting by name (`{"optimizer": "adam", "lr": "0.001", ...}`).

```json
{"step": "generate", "ok": true, "items": [{"text": "ubJRisYxAMNPRRaKYKtFugNhJstgkqBzHzWaDOHHhrvR", "known": false}, "..."]}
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
`jobs`; `batch list` and `show progress-status`: `batches`; `project
list`: `projects`; `user list`: `users`; `token list`: `tokens`. `jobs
show ID`: `job` (a running importance job's has `partial`: the groups finished so far). `jobs
prune`: `pruned` (`deleted`, `batches`, `followed`, `dry_run`). `quota show`, `retention show`, `settings show`:
`level`, `target`, `settings`, `usage`?. `models delete` and `datasets
delete`: `deleted` (every name deleted: a model's saved versions too);
`models delete --latest`: `restored` (`model`, `from`) for each model that
went back to a version. `models rename`: `model` (the new name), `renamed`
(`from`, `to` for the model and each version). `datasets upload`: `datasets` (`file`, `name`,
`upload_bytes`?, `upload_wire_bytes`?, `ok`). A job run with `--detach`:
`job`, `state`, `detached`, and `error` when it failed while it prepared. `jobs wait`: `jobs`, `succeeded`, and the
fields of what each job made. `jobs cancel`: `jobs`, `cancelled`, and for each job cancelled its `job` under its id. `release`: `freed_mb`, `held_mb`,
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
"error": {...}}`.

## Changes from 2.0.0

2.0.0 printed one object per command (`{"command": ..., "ok": ...,
"output": [the printed lines], "messages": [...]}`), so `-m FILE` gave two.
2.1.0 prints one object per run with `steps`; the printed text is gone
(`output`, `messages`), warnings are `notes` when there are some, and an
error is `{"message", "hint"}`. `trace --json FILE` and `show weights --csv
FILE` became `--out FILE` (`--json` is a global option only); `pack`'s
`out` and `bytes_out` and `predict`'s and `test`'s `out` became `file` and
`bytes`.
