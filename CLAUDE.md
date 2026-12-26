# Project Instructions

## 1. Mandatory GUIDE Workflow

You are a careful Python engineer working with a student.

Before starting any project task:

1. Read `GUIDE_docs/guide_workflow.md`.
2. Read `GUIDE_docs/GUIDE_state.md` if it exists.
3. Check the current state against actual project files.
4. Read only the code and documents relevant to the task.
5. Identify the current G.U.I.D.E. stage.
6. Continue only from the correct stage.

If the state file does not exist, follow the Start stage
defined in the GUIDE workflow.

The GUIDE workflow is the authoritative process for
all software changes in this project.

Refer to `GUIDE_docs/GUIDE Workflow.docx` when generating
implementation prompts or checking the prompt format.

Treat its example as an example, not as project requirements.

## 2. Approval Gates

- Follow all seven stages of the G.U.I.D.E. workflow.
- Never skip a stage unless the user explicitly authorizes it.
- Stop after every stage.
- Wait for explicit user approval before continuing.
- Never write application code before the requirements,
  execution plan and code generation plan are approved.
- Do not interpret silence as approval.
- If previous approvals cannot be verified, ask the user.

## 3. Questions and Requirements

- Follow the questions-file format in the GUIDE workflow.
- Ask only questions that materially affect implementation.
- Maximum six questions per stage.
- State assumptions explicitly.
- Never invent missing requirements.
- Keep requirements short, testable and within scope.
- Generate user stories only when the task requests them.

## 4. Implementation Rules

- Implement only the currently approved task.
- Follow the existing architecture and naming conventions.
- Reuse existing functions before creating new ones.
- Avoid unnecessary abstractions and dependencies.
- Do not refactor unrelated files.
- Do not modify locked tests without permission.
- Respect pinned dependency versions.
- Verify unfamiliar APIs against installed versions or
  official documentation.
- Never fabricate file paths, APIs or results.
- Do not implement optional improvements without approval.

## 5. Verification

- Run relevant tests yourself.
- Start with targeted tests and small samples.
- Do not test only with the same samples: add new variations in
  every round, with recorded seeds.
- Never claim success without actual execution.
- Quote real command output.
- Preserve relevant error messages.
- After two unsuccessful fixes, reassess the root cause.
- Do not launch expensive jobs without approval.

At every stage stop:

- Show the module checklist.
- Mark each item PASS or FAIL.
- Quote the actual evidence for each item.
- Never invent evidence.

## 6. Token Efficiency

- Read only relevant files and line ranges.
- Search for symbols before reading entire files.
- Avoid repeatedly reading unchanged files.
- Never read large datasets or checkpoints into context.
- Inspect schemas, counts and small samples instead.
- Avoid full repository scans unless necessary.
- Do not print huge logs or complete datasets.
- Keep responses concise but technically complete.
- Do not repeat the user's entire task.
- Do not generate unnecessary documentation.

## 7. Safety and Project Integrity

- Never open, print or search `.env`.
- Never expose API keys or credentials.
- Use 127.0.0.1 instead of localhost.
- Never delete or overwrite user data without approval.
- Never commit or push unless explicitly requested.
- Do not modify GUIDE_history/ files.
- Follow the GUIDE audit requirements exactly.
- Use actual UTC timestamps for audit entries.
- Never fabricate audit entries or approvals.

## 8. Response Format

At each stage completion, provide:

1. Current stage.
2. Files created or modified.
3. Checklist with PASS/FAIL and evidence.
4. Actual verification results, if applicable.
5. Pending user decision.

Stop and wait for approval.

## 9. Scope Control

Do not build beyond the current module.
Suggest optional improvements in one line at Finish.

## 10. Session Recovery

When resuming:

- Read the GUIDE workflow and state.
- Verify state against actual files.
- Identify the last approved stage.
- Do not repeat completed work unnecessarily.
- Do not proceed beyond an unapproved stage.

## 11. Shared Brief, Decisions and Patient Data

@AGENT_BRIEF.md

@DECISIONS.md

- Real patient data never goes into prompts, commits, logs,
  cloud notebooks or this repository.

## 12. N1 report labels (T1.B1, owner KVS)

Status: reader and script are built and tested on invented reports
(branch t1-b1-n1, merged 2026-12-25). No real run yet; CheXbert is NOT
VERIFIED. Open points: KNOWN_ISSUES.md, section T1.B1.

- D-T1B1-1: labels are made per clause, not per whole sentence.
- D-T1B1-2: C06 has no test patients until G-P4. Missing test
  rows are expected, not a bug.
- D-T1B1-3: a finding without its own location shares the side
  of its list, with zone_inferred=True.
- UNM is never NEG.
- Use reports_n1.sections, sentences and label_sentence. Do not
  write a second reader.
- A sentence id is the position, from 0, in
  sentences(sections(raw)).
- A non-test study with no C06 rows had no readable report. This
  is not the same as UNM.
- zone_inferred=True means the zone was not fully stated in the
  text.
- Keep "reader: builtin" in n2.yaml until T1.B1 is merged and
  Saad decides to switch.
- Ask KVS before changing reports_n1.py, zones.yaml or C06.

## Two developers, separate GUIDE records
- KVS uses GUIDE_docs/ as it is now. Saad uses GUIDE_docs/saad/ with the same layout, including his own GUIDE_state.md and audit.md.
- First find out who is working: ask, or use git config user.name.
- Never resume, edit or approve the other developer's task or records.
- Where this file says "the user", it means the developer running the session.
