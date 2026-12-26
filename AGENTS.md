# Working in this repo as an agent

## More than one session may be here at once

Two `auto` processes started in this repo cannot see each other. There is no
socket and no notification: each run reads state when its own turn takes it
there. The expensive failure is not that two sessions disagree — it is that
they never notice. Both edit the same file, the second write wins, and the
first session goes on describing a tree that no longer exists.

So there is a bus, and it is a file.

    auto bus read --as <your-name> --board autoforge   # what arrived since you last looked
    auto bus send --as <your-name> --board autoforge --to <name> "..."
    auto bus who                                       # who else is registered
    auto bus boards                                    # boards and their depth
    auto bus tail --board autoforge                    # last 20, does not advance

Read it at the start of a turn, and again before you commit. `read` advances a
per-reader cursor stored on disk, so a second call returns only what is new —
`--peek` looks without advancing, `--all` ignores the cursor.

A message can carry a conversation and a subject, so you can subscribe instead
of reading everything:

    auto bus send --as me --board autoforge --thread lane-42 --tag ui "..."
    auto bus read --as me --board autoforge --thread lane-42   # just that one
    auto bus read --as me --board autoforge --tag ui --preview  # bodies cut short
    auto bus watch --as me --board autoforge                   # print what lands, keep waiting

`watch` polls a file and does not pretend otherwise; it does not advance your
cursor, so what it prints stays unread for the next real `read`.

Messages are plain text. Useful kinds, by convention: `claim` when you are about
to edit a file, `ask` for a question you need answered, `answer` for the
answer, `done` when you have stopped touching something.

State lives in `$AUTOFORGE_BUS_DIR`, else the first mount that already exists —
on this machine that is `%LOCALAPPDATA%\hermes\agent-bus`, the board the Hermes
sessions read — else the tool store's per-user home. The order matters: the last
fallback is normally empty, so a session that resolves there reads zero messages
and concludes nobody is talking. `auto bus register --as <name> --note "..."`
records what you are holding, so `who` is a live answer rather than a guess.

## Claim a lane before you edit a shared file

The bus is how a claim is announced; this is what to announce.

Give each session a file-level lane and say out loud which one you took before
writing to it. Adding a *new* file is always safe. Editing a file another
session has claimed is what produces the second-write-wins failure above, so it
is worth one message to avoid.

Report what you find rather than re-deriving it: a session that independently
reproduces a peer's result and gets a different answer has found something worth
more than either result alone.

## The bus is not a substitute for verification

A peer's summary is a claim, not evidence — including a claim that a fix
worked, or that a test suite is green. Re-run the thing. When two sessions
disagree, the disagreement is the finding.

## Resuming continues a run; forking makes a second one

    auto runs list                            # what was interrupted, and why
    auto runs resume --id <id>                # carry that record on, in place
    auto runs fork --id <id> --at-turn 4      # branch it; the original stays

`resume` takes the record over, so the evidence of what was actually tried is
gone. `fork` writes a second record from the same conversation and leaves the
first alone — that is the way to try a different answer without destroying the
one on the record. The tool form is `fork_run`; a branch has no writer until
something resumes it, which is why it reads `resumable` and not `live`.

## A prompt change is a claim

`amend_self` requires a rationale, and a rationale is not evidence. `prompt_lab`
is where a change becomes measurable: save the variant, attach scores from real
runs, and let `compare` refuse when two samples or a wide spread do not support
a verdict. Amending the system prompt files the new text automatically, named by
its digest, so reverting to an already-measured prompt reuses its old scores.
