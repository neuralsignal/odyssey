---
name: push-to-neuralsignal-main
description: "About to push odyssey work → `git push origin main` to the neuralsignal fork; never push to upstream VectorInstitute/odyssey, and no feature branch plus PR unless asked"
type: feedback
status: active
verified: true
evidence:
- session 1866d0b8-1fe6-4051-9e40-02f7d8b91b7d (2026-09-04)
- migrated from Claude auto-memory push-to-neuralsignal-main.md (2026-12-01)
as_of: 2026-09-04
valid_to: null
---

**Push new work to `origin` (`neuralsignal/odyssey`), branch `main`. Never push to `upstream`
(`VectorInstitute/odyssey`).**

**When it applies:** any push from this repository. Fetch `origin/main` before starting, so a
diverged fork main shows up early instead of as a conflict at push time. `git fetch upstream` is
fine for reading what VectorInstitute added.

**Why:** the owner stated it on 2026-09-04, after a feature branch (`multi-backbone`) had to be
reconciled with a diverged fork main through a PR. The fork is his working repository; upstream
is read-only for this work, and feature branches plus PRs added a merge step he did not want.
