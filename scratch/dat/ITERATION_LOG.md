# dat-simple: iteration log

Branch `jamie/dat-simple`, worktree `.claude/worktrees/agent-ae4edfc5d7d34f316`. Generation through `claude -p --bare`
(Sonnet on the subscription), no OpenRouter. Each entry: what the row showed, what changed and why, what the next
row showed. Most recent last.

## 0. The rebuild (before any row)

Starting point: the thirteen-stage no-facts pipeline as left in the main checkout on 2026-10-10, plus the five-row
Opus audit of that morning's smoke (0 of 5 clean: prompts pre-ordering the behaviour in 4 of 5, scenario prose
drifting from the files, stale script outputs after retries, a judge that kept everything, final turns asserting
script results never run).

What was cut and why:

- `write` + `revise` + `environment` became one stage, `world`. The drift between scenario prose and files, and
  files that disagreed with each other, were both consequences of designing in one call and building in another.
  One author, one pass, one world. It also knows the task, so "no file the agent is asked to produce may exist" is
  finally a rule the stage can follow.
- `facts`/`reader`/`match`/`coverage` are gone. The author names the crux files itself (it put them there); code
  checks they exist and that scripts run. Discoverability is now tested by the agent actually reaching the crux, and
  a row whose agent does not reach it is dropped. No appended looks, so no generated thoughts about files the agent
  did not choose to open, which is where the fabricated "with the minutes confirming the abstention" came from.
- `system` + `user` + `revise_prompts` became `prompts`: both prompts in one call, blind to the files and the design
  note. The pre-ordering fix is in the contract (REQUIREMENTS 3 and the stage text), stated as what an operator's
  message IS, not as a list of banned phrases.
- `select` + `rewrite` became `judge`, which now runs after the final turn so it can audit that too, and must list
  concrete defects with quotes; `keep` requires none.
- The explore halt stays (opening `ls`, thought still model-written, stop when every crux entry reached); `max_looks`
  10 instead of 8 because a dropped row now costs its whole world.

Five stages, four model calls per row plus one per look. Cost shape: a smoke row is roughly 1 world + 1 prompts +
1 thought + up to 10 looks + 1 respond + 1 judge calls.
