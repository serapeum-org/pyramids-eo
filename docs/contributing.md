# Contributing

When contributing to this repository, please first discuss the change you wish to make via issue,
email, or any other method with the owners of this repository before making a change.

Please note we have a [code of conduct](CODE_OF_CONDUCT.md), please follow it in all your interactions
with the project.

## Development setup

pyramids-eo is pure Python on top of [pyramids](https://github.com/serapeum-org/pyramids). Environments
are managed with [pixi](https://pixi.sh):

```console
pixi install -e dev          # create the dev environment
pixi run -e dev pytest       # run the test suite
pixi run -e dev mypy         # type-check
pre-commit install           # enable the git hooks
```

## Pull Request Process

1. Create a feature branch off `main` — never commit directly to `main`.
2. Write tests for your change and make sure the full suite passes locally.
3. Do **not** hand-edit `docs/change-log.md` or the version in `pyproject.toml` — `cz bump` writes both at
   release time from your commit messages. Write
   [Conventional Commits](https://www.conventionalcommits.org) instead; the versioning scheme is
   [SemVer](http://semver.org/). A hand-added `## <version>` heading that matches no git tag makes the release
   fail while calculating the next version.
4. Update the documentation for any user-facing change.
5. Open a pull request and fill in the template; a maintainer will review and merge.
