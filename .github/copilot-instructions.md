# Copilot instructions for `ropt`

## Project

- `ropt` is a Python library for robust optimization workflows. It requires Python 3.12 or newer.
- The package is under `src/ropt`. Main areas include configuration, backends, workflows, results, plugins, samplers, realization filters and aggregators, and execution.
- Optimizer integrations are provided by plugins. The built-in SciPy plugin is the default.
- These instructions apply to `ropt` only. Follow the relevant repository's instructions when working in another repository in the workspace.

## Development and validation

- Use `uv` for local development commands.
- Set up the environment with `uv sync --all-extras --dev`. Tests need the optional dependencies.
- Run the standard test suite with `uv run pytest tests -q`.
- The full CI test command, including slow and external tests, is `uv run pytest tests --run-slow --run-external`. Some HPC tests require access to a real cluster.
- Run the CI static checks with:

  ```bash
  uv run ruff format --check src/ropt tests examples
  uv run ruff check src/ropt tests examples
  uv run mypy src/ropt tests examples
  ```

- Build and validate the documentation with `uv run zensical build --clean --strict`. This creates `site/`; remove that generated directory after the check if it is untracked.
- CI definitions are in `.github/workflows/`. The test matrix covers Python 3.12–3.15.

## Code conventions

- Avoid over-engineering or adding unnecessary abstractions.
- Follow the existing patterns and keep changes focused. Prefer clear names and small functions. Don't use very small functions when they can be easily inlined, unless they are clearly re-used.
- Keep types precise. Mypy runs in strict mode; avoid `Any` when a more specific type is available. Prefer `assert` or `cast` as a type guard over `# type: ignore`.
- Keep comments minimal and explain only non-obvious constraints. Do not add comments, docstrings, or annotations to code that is not otherwise being changed.
- Do not use the walrus operator (`:=`).
- Ruff is configured in `pyproject.toml` and checks `src/ropt`, `tests`, and `examples`. Format only the files changed when formatting locally.
- Name tests `test_<subject>_<behaviour>`; do not use `test_that_...`. Keep tests fast and deterministic. For regression tests, verify the test fails against the unfixed code. Avoid `time.sleep`; use synchronization primitives to control ordering, and do not catch `BaseException` in tests.

## Documentation conventions

- Use concise Google-style docstrings for public API: a one-line summary, then `Args:` and `Returns:`, with `Raises:` and `Attributes:` where applicable. Align descriptions in `Args:`, `Raises:`, and `Attributes:` blocks. Do not add docstrings to private functions.
- Put narrative documentation in the Zensical Markdown files under `docs/`, not in `.rst` files. Reference pages are autodoc; keep narrative in the manual.
- Keep `docs/index.md`, `docs/getting_started/**`, and `docs/running/**` readable for Python users who are not developers.
- Write plain, factual technical prose with common words. Avoid decoration, opinions, rhetorical filler, and anthropomorphism; simplify the wording without simplifying the technical content.
- Do not use em dash punctuation in documentation or docstrings. Use commas, parentheses, colons, or separate sentences instead.
- Structure pages with a framing paragraph, the smallest runnable example, then details. Open with a `!!! note` when a page is easily confused with a sibling, and bold terms when introducing them.
- Put links inline where they are needed; do not end pages with a hand-written link list or a "Next" section. Link to other manual pages with relative `.md` paths and API objects with mkdocstrings references such as ``[`Results`][ropt.results.Results]``.
- Tutorials should link to a script under `examples/` and explain it step by step, with one heading per tutorial step. Keep examples embedded in broader manual pages within that page's section.
- Verify documentation claims against source code, not other documentation pages. `tests/test_doc.py` checks documentation references that the strict build may not detect.
- Update relevant documentation for user-visible changes, and validate documentation changes with the strict build command above.
- Do not create Markdown files that summarize changes.

## Code review

- Prioritize concrete correctness, reliability, compatibility, and security problems.
- Check that changed behavior has suitable tests and that user-visible changes have relevant documentation.
- Report actionable findings with enough context to identify the affected behavior. Avoid generic praise and style suggestions that are not required by the repository conventions.
