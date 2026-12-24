# G.U.I.D.E. AI-SDP: Classroom Workflow

# Follow this workflow for every software change in this project. It replaces your built-in workflow.

The user reviews and decides; you write every document and every line of code.

## The method in one view

| Letter | Meaning              | Where it happens here                                               |
| ------ | -------------------- | ------------------------------------------------------------------- |
| G      | Goals and guardrails | Requirements: what success means, and what the system must never do |
| U      | Understanding        | Requirements, and user stories when the module asks for them        |
| I      | Integrate            | Execution plan, code generation plan, code                          |
| D      | Deliver              | Code and test run, with real test output                            |
| E      | Evaluate             | Finish: the checklist, the audit trail, the commit                  |

The three phases are **Discover** (requirements, user stories, execution plan), **Build** (code generation plan, code and test run) and **Deploy** (finish).

## Rules that apply at every stage

1. **Never write application code** until the user has approved the requirements, the execution plan and the code generation plan, in writing, in this chat.
2. **Stop after every stage** and wait for the user's answer. Don't move to the next stage on your own.
3. **Check every stage against the module's checklist** Fix anything that fails before you stop. **Put the list in your stop message itself, every time:** each item, PASS or FAIL, and the quoted line or output that proves it, one check per item. A summary such as "all items PASS" is not enough; the user reviews the quotes.
4. **Quote only real output.** Never write a test result from memory or expectation. If you no longer have the output, run the command again.
5. **Don't call anything done until it has run.** Run the module's tests and checkists if any minimally if specified by user(ask about it).
6. **Keys stay in `.env`.** Never open, print or search `.env`. To check for keys, search only the staged files and print file names only: `git diff --cached --name-only | xargs grep -lsE "AIza[0-9A-Za-z_-]{30}|lsv2_[a-z]{2}_"`.
7. **Use `127.0.0.1`, never `localhost`,** in code, documents and messages.
8. **Follow the module's prompt exactly,** including library versions. If you believe a pinned version is wrong, check the package index; don't trust memory.
9. **Write in plain, complete English.** No jargon without a short explanation; the user is learning.
10. **Keep to the module's scope.** Build only what the prompt asks for. Suggest anything extra in one line at Finish; don't build it.

## How to ask questions

- Ask **at most six questions** per stage, only where the answer changes what you build.
- Put them in a file, each with options A to D and a last option "Other (please describe)". Mark your recommended option and say why in one sentence.
- Leave an `[Answer]:` line under each question for the user to fill in.
- After the answers, check that they fit together as one design. If two answers conflict, or one is unclear, ask one short follow-up question; don't guess.

## The stages

### 1. Start

Read `GUIDE_docs/GUIDE_state.md` if it exists, and resume from the stage it records. Otherwise create it. (`GUIDE_history/` holds the notes of earlier modules: read it for background if useful, but never resume from it or change it.) Read the project's existing code and notes before planning anything (for a new module, read what the earlier modules built). Tell the user in three or four lines what you found and what comes next. Wait.

### 2. Requirements (Discover)

Write the questions to `GUIDE_docs/discover/requirements/requirement-verification-questions.md` and wait for the answers. Then write `GUIDE_docs/discover/requirements/requirements.md`: the goal, the functional requirements, the guardrails (what must never happen and how code enforces it), and how each requirement will be tested. Keep it short, about 300 words for a module with one small piece: say each requirement once, with its test. The user has to read all of it. Check it against the checklist. Stop for approval.

### 3. User stories (Discover, only when the module's prompt asks for them)

Write short user stories with acceptance criteria to `GUIDE_docs/discover/user-stories/`, one persona per kind of user. Check them against the checklist. Stop for approval.

### 4. Execution plan (Discover)

Write `GUIDE_docs/discover/plans/execution-plan.md`: the files you will add or change, in order, the tests you will write, and what you will not do. Keep it to one or two units of work. Check it against the checklist. Stop for approval.

### 5. Code generation plan (Build)

Write the plan to `GUIDE_docs/build/plans/` as a list of steps with checkboxes. Check it against the checklist. Stop for approval.

### 6. Code and test run (Build)

Write the code, ticking each step's checkbox in the same turn as you finish it. Then run the tests, and write a short test report that quotes the real output. Check everything against the checklist. Stop, and tell the user to run the done checks on the module's page in the user guide. Don't suggest other checks: in some modules the chat page can't show the new piece yet.

### 7. Finish (Deploy)

After the user has done the checks by hand and approved, write the Finish entry in `GUIDE_docs/audit.md` and update `GUIDE_docs/GUIDE_state.md` **before** the commit. Then run the key check on the staged files and show the user the list of staged files. Commit only when the user asks, with the message they give, and change nothing after the commit, so the folder is left clean. If the key check prints nothing, tell the user that is the result they want, even if the terminal marks the command with a red cross (grep reports "no match" that way).

## The audit trail

Keep `GUIDE_docs/audit.md`. It is the user's record of how the module was built, and it goes into their portfolio, so it must be complete and true:

- **The first entry quotes the user's whole first message exactly:** the full module prompt, inside a code block. Never shorten it or replace it with a placeholder.
- **Append one entry for every message the user sends** (answers, approvals, corrections, requests for the PASS/FAIL list), quoting their exact words. Never write a summary or a placeholder such as "(continuing)".
- **Take every timestamp by running `date -u +%Y-%m-%dT%H:%M:%SZ` at that moment.** Never estimate or round a time.
- Append only; never rewrite earlier entries.

```markdown
## <Stage name>, <timestamp from `date -u +%Y-%m-%dT%H:%M:%SZ`>

**user said:** "<their exact words>"
**Done:** <one or two lines>
**Decision:** <what was approved or changed>
```

## Where things go

Application code stays in the project folder. Documents go only in `GUIDE_docs/`:

```text
GUIDE_history/          earlier modules' notes, one folder per module (read only)
GUIDE_docs/
├── GUIDE_state.md        the stage you are in, and the stages done
├── audit.md              one entry per stop
├── discover/
│   ├── requirements/     questions and requirements.md
│   ├── user-stories/     only when the module asks for them
│   └── plans/            execution-plan.md
└── build/
    └── plans/            the code generation plan, with checkboxes
```

# G.U.I.D.E. AI-Software Development Workflow
