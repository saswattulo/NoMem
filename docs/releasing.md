# Releasing

For maintainers. Releases go to PyPI as
[`nomem-ai`](https://pypi.org/project/nomem-ai/) and
[`nomem-mcp`](https://pypi.org/project/nomem-mcp/) (the `uvx nomem-mcp`
launcher in `packages/nomem-mcp`) through GitHub Actions with PyPI trusted
publishing, and then to the [MCP Registry](https://registry.modelcontextprotocol.io)
from `server.json` with GitHub OIDC. No token is stored anywhere.

## One-time setup

1. Sign in to [pypi.org](https://pypi.org) (create an account and turn on
   two-factor authentication if needed).
2. Go to [Your account, Publishing](https://pypi.org/manage/account/publishing/)
   and add a **pending publisher**:
    - PyPI project name: `nomem-ai`
    - Owner: `saswattulo`
    - Repository: `NoMem`
    - Workflow: `publish.yml`
    - Environment: `pypi`
3. Add a second pending publisher, identical except PyPI project name
   `nomem-mcp`. Both packages are uploaded by the same job, so both need it.
4. In the GitHub repository, open Settings, Environments, and create an
   environment named `pypi` (optionally require your approval for it).

The MCP Registry needs no setup: the workflow logs in with GitHub OIDC,
which lets this repository publish names under `io.github.saswattulo/`.
The registry checks that the PyPI README of `nomem-mcp` contains
`mcp-name: io.github.saswattulo/nomem` (it is in
`packages/nomem-mcp/README.md`; keep it there).

## Each release

1. Bump the version everywhere it appears, and add a section to
   `CHANGELOG.md`:
    - `version` in `pyproject.toml` and `__version__` in `nomem/__init__.py`
    - `version` and both `nomem-ai[...]==` pins in
      `packages/nomem-mcp/pyproject.toml`
    - both `version` fields in `server.json`

    `python scripts/check_versions.py` prints the version, or lists what
    differs. The tests and the publish workflow run it too, and the workflow
    also stops if the release tag is not `v<version>`.
2. Check locally:

    ```bash
    pip install -e ".[dev]"
    pytest
    python -m build
    python -m build packages/nomem-mcp --outdir dist
    twine check --strict dist/*
    ```

3. Merge to `main`, then create a GitHub release with a tag such as
   `v0.7.0`. The `publish to PyPI` workflow builds both packages, uploads
   them, waits for `nomem-mcp` to appear on PyPI, and publishes
   `server.json` to the MCP Registry.
4. Check `pip install nomem-ai==0.7.0` and `uvx nomem-mcp@0.7.0 --version`
   in a fresh environment, and
   `curl "https://registry.modelcontextprotocol.io/v0/servers?search=io.github.saswattulo/nomem"`.
5. Update `content/docs/` (the agent-facing content set used as source
   material for blog/LinkedIn/social posts): refresh the numbers in
   `content/docs/04-benchmarks.md` against the new `docs/_accuracy_table.md`
   / `docs/_comparison_table.md` / `docs/scaling.md`, add a row to the
   releases table and, if anything architectural or algorithmic changed, a
   paragraph to `content/docs/05-timeline.md`. This is a required step of
   every release, not an occasional cleanup — the whole point of that
   folder is that it stays current enough for another agent to draft from
   without re-deriving the numbers.

To try the upload first, add a pending publisher on
[test.pypi.org](https://test.pypi.org) the same way and point a copy of the
workflow at it with `repository-url: https://test.pypi.org/legacy/`.

## Manual upload (fallback)

```bash
python -m build
twine upload dist/*     # asks for a PyPI API token
```

## Docs site

The site is built from `docs/` with MkDocs Material and deployed by the
`docs` workflow on every push to `main`. One-time setup: in the repository's
Settings, Pages, set **Source** to **GitHub Actions**. Preview locally with:

```bash
pip install -e ".[docs]"
mkdocs serve
```
