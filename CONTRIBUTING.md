# Contributing

`main` is protected. Every change goes through a pull request.

1. Branch from `main`: `git switch -c feature/short-name`
2. Make the change, with tests.
3. Run the checks:
   ```bash
   pip install -r requirements-dev.txt
   ruff check . && ruff format .
   pytest
   ```
4. Push and open a pull request.

## To merge

- **CI passed** is green: lint, tests on Python 3.11 to 3.13 with at least 80% coverage, dependency audit, and a Docker build with a smoke test.
- One teammate has approved. You cannot approve your own PR, and a new push needs a new approval.
- Every review conversation is resolved.

PRs are squash-merged and the branch is deleted automatically.

## What reviewers check

- It does what the issue asks, and the tests would fail without the change.
- Edge cases: unknown users and items, empty data, bad input.
- Nothing secret or internal is committed.
- The code is easy to read.

## Releases

Every merge to `main` publishes `ghcr.io/palkushim/fob-project:edge`. For a version:

```bash
git switch main && git pull
git tag v1.0.0 && git push origin v1.0.0
```

This runs CI again, publishes the versioned image and creates the GitHub release.
