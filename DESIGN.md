# autoforge — 设计立场

> 一个从零造起的 agent 框架。核心主张：**工具即数据，自造的工具必须挣得被调用的权利。**
> 自由度是默认，验证是可挂载的能力，不是笼子。

本文记录框架从主流 agent 系统里**取了什么精华、扔了什么糟粕**，每一条设计决策都可回溯到出处。

---

## 一、精华 / 糟粕 对照总表

| 来源系统 | 取的精华 | 扔的糟粕 |
|:---|:---|:---|
| **Hermes Agent** | skills 作为程序性记忆、跨会话持久记忆、curator 生命周期（stale→archive→backup）、provider 无关、profiles 隔离、cron/kanban 耐用调度 | 工具变更需 `/reset` 才生效（为 prompt caching 牺牲热插拔）；skill 是文档不是可执行代码；无触发验证 |
| **Claude Code** | worktree 隔离、subagent 委派、hooks、checkpoint/rollback、项目上下文文件、todo 追踪、权限模式（plan/accept/yolo） | 闭源、单 provider 绑定；权限模式对工具**创建**本身无治理 |
| **Codex CLI** | 沙箱化执行（seatbelt/landlock）、审批模式（suggest/auto-edit/full-auto） | 沙箱靠 OS 特性，跨平台不一致；无工具生命周期 |
| **OpenHands (CodeAct)** | **动作即代码**而非 JSON tool call — 表达力强、可组合、可复用为函数 | 全量代码进上下文 → 上下文膨胀；无工具去重 |
| **Voyager** | **可执行 skill 库** + 自动课程 + 执行反馈迭代 + **入库前自我验证**（关键！） | skill 检索仅靠 embedding 文本相似度，不关心执行效果 |
| **Reflexion** | 失败后自我反思 → 存为教训（lesson），下次注入 | 纯文本反思，无结构化、无验证闭环 |
| **MCP** | 标准化工具接口；tools / resources / prompts 分离；动态发现 | stdio/HTTP 传输层复杂度；无质量语义 |
| **LangGraph** | 显式状态图、checkpoint、durable execution、human-in-the-loop interrupt | 对简单任务过度工程；图定义冗长 |
| **AutoGPT / BabyAGI** | 任务分解 + 自主循环 | 无限循环无终止条件；无验证；无记忆卫生 |
| **Tea Agent / ATLASS** | 运行时工具生成 + 闭环工具学习；执行前安全检查 | 难生成需外部依赖的复杂工具；触发问题未解 |
| **Memento-Skills** | **行为对齐路由**（按执行成功率检索，而非文本相似度） | 依赖离线 RL 训练路由器，重 |
| **Ouroboros** | 修改自身实现代码、审查过的提交（reviewed commit） | 过于激进，改动核心实现的爆炸半径大 |
| **ICLR'26 Misevolution** | 明确「误进化」失败模式：工具创建/复用中引入漏洞或退化 | （这是被引以为戒的问题，不是要学的东西） |

---

## 二、由此得出的八条架构决策

### 1. 工具即数据，热插拔（反 Hermes 的 `/reset` 妥协）
registry 持有 schema 列表，新工具下一轮即可用。prompt caching 的代价我们选择用**分级暴露**来付：只有 ACTIVE 工具进上下文，DRAFT/QUARANTINED 默认不进。→ 取自 Hermes 的分层思想，但拒绝它的重启要求。

### 2. 工具带合同出生：schema + 触发探针 + 效果签名（反 Hermes/Voyager 的「只有文档」）
`ToolSpec` 不只是函数，是「一个带契约的声明」。合同让工具可被自动验证。→ 概念取自 MCP 的 interface 标准化，但把「质量语义」补上。

### 3. 生命周期是状态机，不是布尔值（反 Claude Code 的权限二值）
`DRAFT → PROBATION → ACTIVE → QUARANTINED → RETIRED`。免费创建（PROBATION 立即可调用），但 ACTIVE —— 那个挣到上下文预算和信任的状态 —— 必须靠通过探针、然后靠战绩**保持**。→ 取自 Hermes curator 的生命周期思想，但作用对象从「技能文档」升级为「可执行工具」。

### 4. 触发验证是一等公民（直击 Constraint Tax）
验证分两个正交问题：
- **触发问题**：该调用它时，Agent 会不会调用？（Constraint Tax 的病灶）
- **执行问题**：调用了，结果对不对？

主流框架几乎只测后者。我们两个都测，且触发测试用**正例 + 负例**（会误触发的工具比从不触发的更糟）。→ 直接来自本次对话定义的瓶颈一。

### 5. 沙箱限爆炸半径，不封能力上限（反 Codex/OpenHands 的白名单式限制）
进程隔离 + 超时 + 环境清洗，但**不阉割 builtins**。自由度是用户要的。

**要紧的一条，写清楚免得误读**：这个沙箱**不把 agent 与宿主机隔开**。锻造出的代码是本进程的子进程，跑在**同一台机器**上，有**完整的宿主机文件系统**和**出站网络** —— 「没有共享文件系统 / 没有共享进程空间 / 没有网络通道」是**错的**。它护住的是 agent 的循环（`os._exit`／段错误／死循环打不垮主进程，刷屏不污染协议），不是这台机器，也不是对外的安全边界。

正因为射程如此，agent 对自身能力的自述必须是**测量**而不是散文：`Sandbox.reach()` 返回结构化事实，`reach(probe=True)` 跑一次真实往返（在 cwd 之外写读一个文件 + 解析域名）作为证据；`my_capabilities` 直接渲染它，`forge_tool` 与 `my_capabilities` 的工具描述里也写明 —— 描述每回合都随请求下发，比提示词里的一段话更难被忽略。「我没有文件工具」是错的：锻造一个就有。

**同一个病还有另外两半，一起治了。**「无持久记忆」也是假的：账本是磁盘上的 sqlite（`store.report()` 报路径、工具数、事件数、存活时长），每次 forge／amendment／spawn／run 都追加进去，重启不丢 —— 而锻造出的工具此前**根本不落盘**（`forge_tool` 只记事件、只有 `evolve_tool` 会 `save_tool`），所以那句"每次调用是独立快照"曾经半真；现在落盘了。「无连续自我」同样是假的：`my_history` 直接读账本和 selfmod 日志，"我做过什么／谁改了我"有据可查。最后，`_self_report()` 把这三样（射程／记忆／自身源码路径）在**每次请求**里重算并注入提示词，所以自述无法再漂移。→ 取 Codex 的进程隔离精华，扔它跨平台不一致的糟粕（Windows 用 timeout 兜底）。

### 6. 战绩账本 + 自动隔离（反 Misevolution）
每个工具调用都记账。成功率跌破阈值或连续失败达限 → 自动 QUARANTINED（从上下文隐藏，但 `force=True` 仍可跑）。可 rehab 回 PROBATION。→ 来自 ICLR'26 误进化论文定义的问题，Memento-Skills 的行为对齐路由是其检索侧的兄弟方案。

### 7. 动作即代码，但代码是资产（取 CodeAct，扔其上下文膨胀）
工具是 Python 函数，可被组合、可被复用、可被序列化进库。但**不是所有代码都进上下文** —— 只有 ACTIVE 的 schema 进。→ CodeAct 的表达力 + 分级暴露的克制。

### 8. 限制必须可强制，否则如实标注（反「声称有门其实没门」）
`AutonomyPolicy` 里每个自由度都归四类之一：**enforced**（有代码路径在查，关掉就真有一道门合上）、**partial**、**confirm**（`may_read_filesystem`／`may_write_filesystem`／`may_access_network`／`may_install_packages` —— 关掉不是禁止，是**停下来问**：`ToolRegistry.call` 在每次运行前，按工具自己声明的 scope 判断它需不需要这四个里的某一个，需要就问你；没人可问（headless、web 线程）就不跑）、**declared-only**（现在是空集：留着这个类，是为了让将来「谁都没查」的新字段**响亮地**出现，而不是被悄悄归进别的类）。这不是文档措辞，是数据结构：`enforcement_table()` 逐字段给结论，`unenforced` 列出「假装有门」的项，`set_autonomy` 关一个 confirm 自由度时说明它变成了一道要问的闸，`my_capabilities` 把同一张表交给 agent 自己，`describe()` 打出 `[asks before running: ...]`。闸的实现是 `autonomy/confirm.py` 加 `ToolRegistry._gate`，工具的范围声明在 `agent.BUILTIN_SCOPES`（有测试保证表与 spec 不漂移），人在终端时由 `cli._TerminalConfirmer` 提问（默认 No；非 tty、非主线程一律不答＝拒绝）。两个预设：`full`（默认，无否决）与 `supervised`（`--policy` 或 `AUTOFORGE_POLICY` 选）。→ 一个「已关闭」的开关若没人守，**比开着更危险** —— 它让人以为有边界。同一规则也管自述：`my_capabilities` 绝不打印没有内容的表头（曾报「Switched off, and actually enforced:」却零条，读起来像一道并不存在的限制）。

---

## 三、与现有框架的核心差异（一句话）

| 框架 | 它的核心问题 |
|:---|:---|
| Hermes | 技能是文档，不可执行、无触发验证 |
| Claude Code | 工具集固定，权限管的是「调用」不是「创建」 |
| CodeAct/OpenHands | 动作即代码，但代码全量进上下文、无质量治理 |
| Voyager | 有 skill 库和入库验证，但检索不看执行效果 |
| Tea/ATLASS | 会造工具，但触发问题未解、退化无检测 |
| **autoforge** | **造得出 + 触得发 + 用不坏 —— 三段闭环** |

## 2.6 The two planes: what is built, what is designed

Written after the containment work landed, so that the line between the two is
in the repo rather than in a conversation.

System plane — BUILT and measured on this host
  * `forge/containment.py` — a Windows Job Object around every forged run:
    memory cap, process cap, CPU cap, and KILL_ON_JOB_CLOSE so a detached
    grandchild cannot outlive the answer. Five measurements in
    `tests/test_containment.py`; the A/B against the uncontained path is the
    one that justifies the module.
  * `forge/manifest.py` — the declaration, before the run: intent, and the
    four numbers. Refused past the ceiling before any code executes, and
    reconciled against the kernel's own accounting afterwards.
  * `Sandbox.accounting` carries peak bytes / CPU / processes on the result,
    so "declared 64 MB, peaked 71 MB" is a fact and not a review note.

System plane — DESIGNED only, and labelled as such
  * seccomp-bpf and Landlock on the Linux side (WSL2, Ubuntu-22.04 present).
    Windows has no seccomp; the WFP filter that could enforce `network: False`
    is not reachable from this process, which is why that field is recorded,
    measured and reported as NOT enforced rather than quietly trusted.
  * a Linux filesystem namespace. There is none on the Windows side and the
    honest report says `isolated_from_host: False`.

Network plane — BUILT
  * `mcp.py` — MCP client, both transports: stdio, and Streamable HTTP with
    SSE framing (protocol 2024-11-05).
  * zero-copy outbound works here: `socket.sendfile` uses TransmitFile, 3 MB
    over loopback in 44 ms.

Network plane — DESIGNED, P0 first
  * P0 — a `/mcp` endpoint on toolmarket, Streamable HTTP, so the 21 existing
    routes become tools the client above already knows how to call. The
    client exists; only the server half is missing. toolmarket is a shared
    service, so the board is read before it is touched.
  * P1 — SSE instead of polling: `/events` and `evolve/async` completing into
    a stream rather than a `/tasks/{id}` poll.
  * P2 — agent-to-agent: keep `bus.py`'s NDJSON for durable, cross-session
    traffic; add a loopback length-prefixed frame channel for low latency.
  * Not designed here, on purpose: a TCP stack, an HTTP stack, epoll, io_uring.
    The kernel and uvicorn have those, and on Windows the equivalent is IOCP,
    which `asyncio`'s ProactorEventLoop already is.

## 3. Borrowed in November 2026: four things worth copying, and why each one

Read against three upstreams on 2026-11-26 — `openai/codex` (Rust),
`FoundationAgents/MetaGPT`, and `anthropics/claude-agent-sdk-python` — looking
for the *mechanism* rather than the marketing:

    upstream            what it has                      what autoforge did before
    Codex               AGENTS.md read from the tree     nothing: the repo carried an
                        approval modes, sandbox policy   AGENTS.md and no code read it
    MetaGPT             Role/SOP routing, messages      spawn + topology, but no
                        filtered by subscribed tags      per-role message filter
    Claude Agent SDK    permission rules (deny > allow   one gate: ask the terminal
                        > ask), PreToolUse/PostToolUse   operator. Nothing else.

Four gaps were real, and the fix for each is a module rather than a promise.

### 3.1 AGENTS.md goes into the prompt (`agent.project_instructions`)

Codex's own repo carries the conventions a session must follow in the tree, and
hands them to the model before it reads a file. This repo has had an `AGENTS.md`
since the bus was written — it says a second session cannot see the first, that a
lane must be claimed before a shared file is edited, and how to read the board.
Grepping the package for `AGENTS.md` returned nothing: the file was for humans
and invisible to the agent it was written for. It is now read once per
(path, size, mtime), placed immediately after the base prompt (the least volatile
block, so the provider's cached prefix survives), and capped at 4000 characters
with the truncation said out loud. A rule that has to be discovered by opening
the file is a rule obeyed only when the run happens to look.

### 3.2 A program can veto a call (`autonomy/hooks.py`)

Claude Code's `PreToolUse`/`PostToolUse`, with the four properties that make it
safe rather than the fact that it exists: JSON on stdin (no shell
interpolation), exit 2 means block and its stdout is the reason, any other
non-zero exit is advisory so a broken hook never deletes a working tool, and a
timeout is a refusal rather than consent. Fired inside `ToolRegistry.call`, after
the operator gate and before the tool — a person at a terminal outranks a script
they wrote last year. Every firing is a ledger row naming the hook, whether it
blocked, and whether it broke. Configured from `hooks` in the config file; an
empty config costs one list iteration.

### 3.3 Permission rules in front of the terminal question (`autonomy/confirm.py`)

Claude's ladder is deny → rules → ask → default. The two properties worth
copying are that a deny outranks an allow (otherwise the config file's line order
silently becomes the policy) and that a rule names what it is about — a tool
pattern plus an optional regex over the arguments — because a bare allow-all
trains its reader to approve without reading. Anything unmatched falls through to
whatever was there before, so installing rules never becomes a second way to say
yes by accident. The refusal message now says *who* refused: "Denied by a
permission rule" and "Denied by operator" are different facts and must not arrive
looking identical.

### 3.4 The token bill, read back (`agent._budget_lines`)

Not borrowed from a design document — borrowed from what all three measure and
this one did not read. `run` rows already carried `usage` (prompt, cached,
calls); nothing ever read them back. The prompt now carries the last five runs
and, when the cache hit rate is below 20% over more than 50k prompt tokens, says
that something volatile is sitting early in the prefix. The client measures; this
is the loop looking at its own measurement.

### 3.5 What was deliberately NOT taken

  * MetaGPT's post-to-everyone environment. Routing by subscription is the part
    that pays; broadcasting an SOP to every role is the token bill that
    `tools/exposure.py` exists to avoid, one layer up.
  * Codex's allowlist sandbox model. §二.5 above already argues why: bound the
    blast radius, do not bound the capability. The Job Object is that answer.
  * Claude's `permission_mode` enum. A mode is a bundle of decisions; this repo
    spells each decision as a field on `AutonomyPolicy` so it can be pointed at.

## 4. Borrowed again, the same afternoon: three things the first pass missed

§3 took the parts that make a *rule* enforceable. This pass took the parts that
make a *history* usable, and every one of them closes a hole this repo could
demonstrate on itself rather than one it read about.

### 4.1 A run can be branched, not only resumed (`runs.fork`, tool `fork_run`)

Claude Agent SDK's `fork_session` exists because a session is a path taken, and
the interesting question afterwards is usually "what if it had gone the other
way". `runs.py` could only `adopt` -- take the record over, rewrite it with the
new writer's pid, and the original is gone. So trying a different answer cost
the evidence of the answer that was actually tried, which is the worst trade
available to a system whose whole claim is that its history is auditable.

`fork(mark, to=N)` writes a second record: same conversation, first N messages,
new `run_id`, `attempts=0` (a branch is a fresh attempt at the question, not the
fourth retry of a failing one), `forked_from` naming where it parted, and
`writer_pid=0` -- because between the fork and the `resume_run` that picks it up
there is no writer, and stamping the forking process's pid would make the branch
read `live` and never be resumable. Its `updated_at` is inherited too: nothing
has happened in this branch since the turn it was cut at, and resetting the
clock would hide how old the conversation is.

### 4.2 The board gets threads, tags, previews and a watcher (`bus.py`)

Codex's `agent-message-board` protocol carries thread ids, tags, and a
`PostPreview` bound to a `turn_id`, with the comment that a received preview
"must never start a new turn". Three separate lessons, all of them about the
same failure -- a shared log that is technically readable and practically
useless:

  * `thread=` and `tags=` on `send`/`read`/`tail`. A reader can subscribe to a
    conversation or a subject instead of reading everything. Absent by default,
    so every line already on disk stays valid and no migration is implied.
  * `turn=`, stamped by the sender. It makes "this message arrived while an
    answer was being computed" a fact instead of a feeling -- the difference
    between a mid-run correction being *received* and being *blamed* for the
    next answer.
  * `public=True` / `--preview`, plus `PREVIEW_CHARS`. A bus entry is a pointer
    to work, not the work. A reader that pulls a megabyte per line to find out
    whether it cares stops polling, and a bus nobody polls is a file.
  * `bus watch --as me`, which is polling and says so. What it removes is the
    part the reader had to do by hand -- waking up, asking, and remembering
    where it got to. It deliberately does **not** advance the cursor: a watcher
    that consumed what it printed would make the same message unread for the
    session that owns that name.

Filtered reads still advance the cursor past what they hid, for the same reason
`--mine` already did: a filter that held the cursor back resurrects every
skipped line on the next call, which turns a subscription into a backlog.

### 4.3 A prompt change is a claim, and now it can be scored (`promptlab.py`)

MetaGPT's own research line (AFlow, SPO) treats a prompt as a searchable
artefact scored against a benchmark; Claude's SDK separates cache-read from
cache-write tokens because the *cost* of an edit is measurable. This repo did
neither: `amend_self` demanded a rationale, got one, and "this reads better" is a
rationale. Every prompt change on this record was therefore an argument.

`promptlab` is deliberately the small half -- it does not search. It makes a
comparison *statable*, and then refuses to be helpful:

  * the variant stores its **text**, not a path to it, because `amend_self`
    replaces the prompt in place and a pointer would describe words that no
    longer exist;
  * the same name with **different** text is refused, so a score can never
    attach itself to a prompt that was never run;
  * `MIN_N = 2` per side and a spread under 15%, the same rule
    `measure.BenchResult` applies to kernels -- and for the same reason, which
    is that this is the exact point where a self-improving loop lies to itself;
  * the verdict distinguishes **"not measured"** (too few runs -- fix: score
    more) from **"cannot tell"** (wide spread or overlapping ranges -- fix: a
    bigger change or more runs). A bare "inconclusive" hides which problem you
    have;
  * nothing is deleted. A losing variant is the record of a direction that did
    not work, which is the only thing that stops the same edit being proposed
    again next month.

`amend_self(system_prompt)` now files the new text as a variant automatically,
named by its own digest -- so amending *back* to a prompt that was already
measured is the same variant and its old scores still apply. Reverting is a real
move and should not look like a new, unmeasured one. Recording is wrapped in a
bare `except`: a measurement log that can block a self-amendment is a
measurement log that will be deleted.
