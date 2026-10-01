# Releasing treax

Versions come from git tags (`hatch-vcs`): the tag `v0.1.0` builds version `0.1.0`;
untagged commits build `0.0.1.devN+g<hash>`.

## One-time setup (maintainer)

1. On PyPI, add a *trusted publisher* for the project `treax`: owner
   `jan-david-fischbach`, repository `treax`, workflow `release.yml`, environment
   `pypi` (for a first release use "pending publisher").
2. In the GitHub repository settings create the environment `pypi` (optionally with
   required reviewers, so every upload needs an approval).

## Release

1. Update `CHANGELOG.md` (move "unreleased" to the version and date) and merge it.
2. Check locally:

   ```bash
   rm -rf dist && uv build
   uvx twine check dist/*
   uv run --isolated --no-project --with dist/*.whl python -c "import treax; print(treax.__version__ if hasattr(treax, '__version__') else 'ok')"
   ```

3. Tag and push: `git tag -a v0.1.0 -m "treax 0.1.0" && git push origin v0.1.0`.
4. The `Release` workflow builds the sdist and wheel, checks them, runs the test suite
   against the built wheel and, after approval of the `pypi` environment, uploads them
   with trusted publishing (`uv publish`). Then create the GitHub release from the tag.

Manual alternative (API token): `uv build && uv publish --token <pypi-token>`.

The documentation site is built by the `Docs` workflow; deploying it (e.g. GitHub
Pages via `mkdocs gh-deploy`) is also a maintainer step.
