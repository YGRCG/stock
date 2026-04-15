# Repository Guidelines

## Project Structure & Module Organization
This repository is currently a clean bootstrap: only the Git metadata exists, and no application code has been committed yet. Keep the top level minimal as the project takes shape.

Recommended layout:

- `src/` for production code
- `tests/` for automated tests
- `docs/` for design notes and operational runbooks
- `assets/` for static files such as sample data, images, or reference materials

Prefer small, focused modules. Mirror `src/` paths inside `tests/` where practical, for example `src/pricing/feed.py` with `tests/pricing/test_feed.py`.

## Build, Test, and Development Commands
No build system or package manifest is committed yet, so there are no repository-defined commands today. When tooling is added, document the canonical commands in the project root and keep them stable.

Common baseline commands for this repo at its current stage:

- `git status` to inspect local changes
- `git add AGENTS.md` to stage documentation updates
- `git diff --cached` to review staged content before committing

If you introduce a runtime or package manager, add a short command table here in the same change.

## Coding Style & Naming Conventions
Use consistent, language-idiomatic defaults once code is introduced. Until a formatter is chosen:

- Use 4 spaces for indentation in source files
- Use descriptive file and module names
- Prefer `snake_case` for Python-style modules and tests
- Prefer `PascalCase` for class names and `camelCase` only where the language ecosystem expects it

Adopt an autoformatter and linter early, then treat their output as authoritative.

## Testing Guidelines
Create tests alongside each new feature or bug fix. Place test files under `tests/` and name them after the unit under test, such as `test_orders.py` or `orders.spec.ts`, depending on the stack selected.

Do not merge behavior changes without a repeatable local test command. If no automated framework exists yet, include manual verification steps in the pull request.

## Commit & Pull Request Guidelines
This branch has no commit history yet, so establish a simple convention now:

- Write commit subjects in the imperative mood, for example `Add initial pricing parser`
- Keep the subject line concise and focused on one change
- Separate unrelated work into different commits when possible

Pull requests should describe the change, list validation performed, and link any relevant issue. Include screenshots only for UI or report output changes.

## Agent-Specific Notes
Keep repository guidance current. If you add structure, tooling, or workflow rules, update this file in the same change so future contributors are not forced to infer project standards.
