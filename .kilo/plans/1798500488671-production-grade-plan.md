# Production-Grade Plan for GoldSwing AI MT5 Project

## Goal
Make the repository production-grade: reproducible, tested, secure, observable, and deployable with clear operational runbooks.

## Scope
- Python training/data pipeline (`train_gold_onnx.py`, `prepare_hf_market_data.py`, `train_all_forex.py`)
- MT5 bridge/web dashboard (`mt5_bridge.py`, `web_app.py`, `mt5_control_lock.py`)
- MQL5 EA/indicators (`advisors/*.mq5`, `indicators/*.mq5`)
- CI (`.github/workflows/ci.yml`) and tests (`test_*.py`)

## Current gaps
- No dependency lockfile (`requirements.txt` uses ranges only).
- No lint/type-check/format enforcement.
- No centralized config/validation or secrets handling.
- Sparse observability (print-based logs, no structured logging/metrics).
- No artifact integrity checks for ONNX models.
- No containerized/local deployment guide for dashboard.
- Manual training orchestration lacks resumability/checkpointing.
- Limited security hardening beyond loopback binding.

## Implementation tasks
1. Packaging and reproducibility
   - Add `pyproject.toml` with project metadata, dependencies, console scripts.
   - Generate and commit `requirements.lock` via pip-compile.
   - Pin Python version and document virtualenv setup.
2. Quality gates
   - Add `ruff`, `mypy`, `pytest` with coverage threshold (e.g. 80%).
   - Add pre-commit hooks.
   - Expand CI to run lint, typecheck, tests, coverage upload, and artifact checks.
3. Configuration and secrets
   - Introduce validated settings module (`config.py`) using environment variables.
   - Remove hardcoded paths; support `MT5_DIR`, `MT5_MQL5_ROOT`, dashboard host/port.
   - Add `.env.example`; never commit secrets.
4. Observability
   - Replace prints with structured JSON logging.
   - Add health/readiness endpoints and basic metrics for dashboard and bridge.
   - Log correlation IDs for order lifecycle.
5. Reliability and safety
   - Add retries/backoff for MT5 calls and HF downloads.
   - Validate model input/output contracts before use.
   - Add checksum verification for ONNX artifacts and model metadata.
   - Ensure kill switch and control lock fail closed.
6. Testing
   - Add unit tests for bridge safety, config validation, logging.
   - Add integration tests with mocked MT5.
   - Add property-based tests for feature generation.
   - Add MQL contract regression tests.
7. Training pipeline
   - Make `train_all_forex.py` resumable and idempotent.
   - Persist training reports and validation metrics per symbol.
   - Add data schema validation and missing-data handling.
8. Security
   - Bind dashboard to loopback by default; require explicit opt-in for network.
   - Add CSRF/token protection for state-changing endpoints.
   - Add rate limiting and audit logging for orders.
9. Operations
   - Add Dockerfile/docker-compose for dashboard (optional Windows host bridge).
   - Add runbooks for deploy, rollback, incident response.
   - Document model promotion and validation criteria.

## Validation
- CI green on Ubuntu and Windows.
- `pytest --cov` meets threshold.
- `ruff check` and `mypy` pass.
- Dashboard health endpoint returns 200.
- Training produces ONNX + validation report for at least one symbol.

## Risks
- MT5 dependency is Windows-only; CI must mock or skip platform-specific tests.
- HF dataset availability and licensing must be verified.
- Production trading requires broker-specific cost assumptions.

## Open questions
- Desired deployment target (local-only vs hosted dashboard)?
- Required compliance/audit retention period?
- Preferred observability stack (Prometheus/Grafana vs logs only)?
