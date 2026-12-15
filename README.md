# Calibrate Backend

[![codecov](https://codecov.io/gh/ARTPARK-SAHAI-ORG/calibrate-backend/graph/badge.svg)](https://codecov.io/gh/ARTPARK-SAHAI-ORG/calibrate-backend)
[![License: AGPL v3][agpl-shield]][agpl]

Backend for [Calibrate](https://calibrate.artpark.ai), a framework for evaluating AI agents which let you move from slow, manual testing to a fast, automated, and repeatable testing process for your entire agent stack.

## Installation

Install dependencies using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen
```

For local development with tests:

```bash
uv sync --frozen --group dev
```

## Running locally

Create `src/.env`.

```
cp src/.env.example src/.env
```

See [`ENV.md`](ENV.md) for what each variable means.

Start the development server:

```bash
cd src
uv run uvicorn main:app --reload
```

The app will be available at: http://localhost:8000

API documentation: http://localhost:8000/docs

## Contributing

Related repositories:

- [Calibrate frontend](https://github.com/ARTPARK-SAHAI-ORG/calibrate-frontend)
- [Calibrate CLI](https://github.com/ARTPARK-SAHAI-ORG/calibrate)

Reference docs:

- [Architecture diagram](https://docs.google.com/presentation/d/e/2PACX-1vQMXtGLWFnT6pGuYLS-P8GU6iHVVRFHYksgntIpcs-OzNp9DrPdq7ra38eYrCBxe8Y--6ZhK8Z-fyD8/pub?start=false&loop=false&delayms=3000)

After cloning the repo, enable the project's git hooks so the pre-commit test runner fires on commits to `main`:

```bash
git config core.hooksPath .githooks
```

Every contributor needs to run it once.

### Local database

For local development, [TablePlus](https://tableplus.com/) is a handy GUI for opening and inspecting the SQLite database.

### Running tests

From the **repository root** (not `src/`):

```bash
pytest tests
```

## Citation

If you use Calibrate in your work, please cite it:

```bibtex
@software{calibrate2026,
  author = {Dalmia, Aman and Doshi, Jigar},
  title  = {Calibrate: An open-source framework for evaluating AI agents},
  year   = {2026},
  url    = {https://calibrate.artpark.ai},
  note   = {Source code: \url{https://github.com/ARTPARK-SAHAI-ORG}}
}
```

## License

This project is licensed under the [GNU Affero General Public License v3.0][agpl]. See [LICENSE.md](LICENSE.md).

[agpl]: https://www.gnu.org/licenses/agpl-3.0
[agpl-shield]: https://img.shields.io/badge/License-AGPL_v3-blue.svg
