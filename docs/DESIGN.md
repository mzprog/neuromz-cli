# neuromz-cli — design

Why the `neuromz` program is built the way it is. Its decisions so far are
numbered with the library's, in
[neuromz/docs/DESIGN.md](https://github.com/mzprog/neuromz/blob/2.0.0-dev/docs/DESIGN.md):
§8 describes the program, and among the decisions 111–126 cover its first
public form and the split into repositories, 154–157 devices, 161–168 the
remote mode (protocol 2 since 166). The protocol's are in
[neuromz-protocol/docs/DESIGN.md](https://github.com/mzprog/neuromz-protocol/blob/2.0.0-dev/docs/DESIGN.md),
the server's in
[neuromz-server/docs/DESIGN.md](https://github.com/mzprog/neuromz-server/blob/2.0.0-dev/docs/DESIGN.md).
Decisions here are numbered C1, C2, …; C1–C4 are the versions, branches
and pins that every NeuroMZ repository shares.

## Versions, branches and pins

The owner's decision of 2026-11-28, in the same words in the DESIGN.md of
every NeuroMZ repository (neuromz, neuromz-cli, neuromz-protocol,
neuromz-server).

C1. **No releases and no version tags until the owner says the project is
    ready.** NeuroMZ is in active development. The version tags and GitHub
    releases published before 2026-11-28 (library 2.0.0 to 2.2.0, program
    2.0.0 to 2.3.0, protocol 1.0.0 and 2.0.0, server 0.1.0 and 0.2.0) were
    development snapshots and are withdrawn; where older decisions and
    changelog entries name those numbers, they name the snapshots. The
    NeuroMZ 1 code keeps its tags (`v1-legacy`, and `v1.0` in the library).
    No tag and no release is made in any repository until the owner says the
    project is ready.

C2. **Versions move in lockstep by MAJOR; the wire protocol has its own
    number.** All repositories share the same MAJOR version: the first
    release will be 2.0.0 for every repository, including repositories
    created later that never had a 1.x. MINOR and PATCH are each
    repository's own: several repositories may move together while others
    stay on older numbers. Any 2.x repository works with any other 2.x
    repository: newer features are negotiated through the capabilities of
    the protocol's handshake, and a missing feature gives a clear error,
    never a crash. A breaking change means 3.0.0 for all repositories. The
    wire protocol's version (the number in the handshake, now 2) is separate
    from the repositories' versions and changes only when the bytes on the
    wire change incompatibly. Until the release the version string of every
    repository is `2.0.0-dev`: CMake's `project(VERSION)` holds numbers
    only, so it says 2.0.0, and the full string is carried in a variable
    next to it and in a macro in the code. `neuromz --version` names the
    program, the library and the wire protocol (`neuromz-cli 2.0.0-dev
    (library 2.0.0-dev, wire protocol 2)`), and `neuromz-server --version`
    the same way.

C3. **Development happens on `2.0.0-dev`; `master` waits for the release.**
    Every repository has the branch `2.0.0-dev`, created from `master` on
    2026-11-28 and its default branch on GitHub; all development continues
    there. `master` stays where it was and is updated only at release time
    (until then the program's and the server's `master` pin the withdrawn
    tags, so they no longer build from a fresh clone). CI runs in full on
    pushes to `2.0.0-dev` and to `master` and on pull requests.

C4. **The repositories pin each other by full commit SHA.** Every
    FetchContent declaration between the repositories (the program and the
    server fetch the library and the protocol) and every ref that CI checks
    out by default (the program's and the protocol's CI build the server)
    names the full 40-digit SHA of a commit on the dependency's `2.0.0-dev`,
    never a tag or a branch, so a build is reproducible. The local-path
    options (`-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH`) and the manual CI
    inputs (`protocol_ref`, `server_ref`) stay, for working on several
    repositories at once or trying another commit; one job of the program's
    CI also builds against the library's `2.0.0-dev` as it is, to show
    breakage before a pin moves. **When a dependency changes, the pinned
    SHAs in the dependent repositories are updated in the same piece of
    work**, and the dependents' CI passes with the new pins before the work
    is done. A pin is a commit on `2.0.0-dev`, not necessarily the newest: a
    commit that changes only a dependency's CI or documentation needs no new
    pins, which also ends the one cycle (the protocol's CI builds the
    server, which pins the protocol).

For the program itself:

C5. **With an installed library, the program checks features, not
    versions.** `-DNMZ_USE_INSTALLED=ON` accepts any 2.x library
    (`find_package(neuromz 2.0)`), as C2 says any 2.x works with any 2.x;
    `src/cli.h` stops the build with a message naming what is missing when
    the library lacks a feature the program uses (`NMZ_HAVE_BACKENDS`,
    `NMZ_HAVE_THREADS`, `NMZ_HAVE_MODEL_WORDS`), instead of compile errors
    deep in the code. Against a server, the remote mode passes on the
    server's errors as they come (`unknown_operation`, `invalid_argument`,
    …): a feature the server lacks is a clear error, never a crash.
