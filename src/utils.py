import ipaddress
import mimetypes
import socket
import os
import signal
import shutil
import tarfile
import logging
import threading
import time
import json
from contextlib import contextmanager
from datetime import datetime, timedelta
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)
from urllib.parse import quote, urlparse

import boto3
from botocore.config import Config
import openpyxl
import sentry_sdk
from sentry_sdk.utils import event_from_exception
from fastapi import HTTPException
from pydantic import BaseModel, Field, StringConstraints

from shared_enums import TestType

logger = logging.getLogger(__name__)


def env_str(var: str, fallback: str) -> str:
    """`os.getenv` with empty string treated as unset.

    Compose passes `${VAR:-}` for optional fields, which arrives as "" not
    None — `os.getenv(var, fallback)` would then return "" instead of falling
    back. Using `or` collapses both unset and empty to the fallback.
    """
    return os.getenv(var) or fallback


def default_agent_llm_model() -> str:
    """The model of an agent built in Calibrate that has none saved: what a new
    agent starts on, and what a run, simulation or chat falls back to."""
    return env_str("DEFAULT_AGENT_LLM_MODEL", "google/gemini-3.5-flash-lite")


def env_bool(var: str, fallback: bool) -> bool:
    """Parse a truthy/falsy env var. Empty/unset → fallback."""
    raw = os.getenv(var)
    if not raw:
        return fallback
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(var: str, fallback: int) -> int:
    """Parse an int env var. Empty/unset/unparseable → fallback."""
    raw = os.getenv(var)
    if not raw:
        return fallback
    try:
        return int(raw)
    except ValueError:
        return fallback


def _fake_calibrate_agent_path() -> str:
    """Absolute path to the in-repo fake eval CLI, chmod +x'd on demand.

    Callers spawn ``Popen([cli, ...])``, so this must be a directly-executable
    ``argv[0]``; the chmod (idempotent) re-arms the exec bit if a checkout drops it.
    """
    script = Path(__file__).resolve().parent / "testing" / "fake_calibrate_agent.py"
    try:
        os.chmod(script, 0o755)
    except OSError:  # pragma: no cover - defensive (e.g. read-only filesystem)
        pass
    return str(script)


def get_calibrate_agent_cli() -> str:
    """Executable for the eval engine (PyPI package ``calibrate-agent``).

    For integration testing (``FAKE_AI_PROVIDERS=1``) return the in-repo fake so
    the run → results pipeline runs with no real provider call, key, or cost.
    Production (flag unset) is untouched.
    """
    if env_bool("FAKE_AI_PROVIDERS", False):
        return _fake_calibrate_agent_path()
    return "calibrate-agent"


def capture_exception_to_sentry(exception: Exception) -> None:
    """
    Capture an exception to Sentry and mark it as unhandled.

    This ensures job failures appear as unresolved issues in Sentry
    rather than handled/resolved exceptions.
    """
    event, hint = event_from_exception(
        exception,
        client_options=sentry_sdk.get_client().options,
        mechanism={"type": "generic", "handled": False},
    )
    sentry_sdk.capture_event(event, hint=hint)
    # Flush to ensure the event is sent immediately (important for background tasks)
    sentry_sdk.flush(timeout=2)


# Sent on every request Calibrate makes to a customer's agent: a test run, a
# benchmark, a simulation, or a connection check. Their own tracing reads it to
# tell an evaluation turn from a production one, so nobody has to configure a
# marker header by hand.
CALIBRATE_EVAL_HEADER = "X-Calibrate-Eval"


def with_calibrate_eval_header(
    agent_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """The agent's configured headers plus Calibrate's own marker. The marker is
    set last, so a configured header of the same name cannot suppress it."""
    return {**(agent_headers or {}), CALIBRATE_EVAL_HEADER: "1"}


def _is_private_ip(addr: str) -> bool:
    """Return True if addr is loopback, private, link-local, or otherwise non-public."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return (
        ip.is_loopback
        or ip.is_private
        or ip.is_reserved
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
    )


def public_url_error(url: str) -> Optional[str]:
    """Why url is not a public HTTP(S) address, or None if it is.

    The backend calls agent and webhook addresses from its own server, so an
    address inside that server's network (localhost, 169.254.169.254, a private
    range) would let a user read what only the server can reach. Checks both the
    hostname and every address it resolves to.
    """
    parsed = urlparse(url) if isinstance(url, str) else None
    if parsed is None or parsed.scheme not in ("http", "https"):
        return "must use http or https"
    if not parsed.hostname:
        return "must include a hostname"
    hostname = parsed.hostname.lower()
    if hostname in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"):
        return "must not point to localhost"
    if hostname.endswith(".local"):
        return "must not point to a private network address"
    try:
        addr_infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return "hostname could not be resolved"
    if not addr_infos:
        return "hostname could not be resolved"
    # ponytail: checked here, then resolved again when the call is made, so a
    # hostname that changes its address in between gets through. Closing that
    # means pinning the call to the checked address inside calibrate-agent.
    if any(_is_private_ip(info[4][0]) for info in addr_infos):
        return "must not resolve to a private or reserved network address"
    return None


def build_tool_configs(agent_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build tool configurations for calibrate CLI from agent tools.

    Handles both structured output tools and webhook tools:
    - Structured output tools: Include type, name, description, and parameters
    - Webhook tools: Include type, name, description, and full webhook configuration

    Args:
        agent_tools: List of tool dicts from get_tools_for_agent()

    Returns:
        List of tool config dicts ready for calibrate config
    """
    tool_configs = []
    for tool in agent_tools:
        tool_config = tool.get("config", {})
        tool_type = tool_config.get("type", "structured_output")

        tool_entry = {
            "name": tool["name"],
            "description": tool["description"],
        }

        if tool_type == "webhook":
            # Checked again here, not only on save, so a tool saved before the
            # check existed cannot reach the server's own network.
            error = public_url_error((tool_config.get("webhook") or {}).get("url"))
            if error:
                raise HTTPException(
                    status_code=400,
                    detail=f"Tool {tool['name']}: webhook url {error}",
                )
            tool_entry["type"] = "webhook"
            tool_entry["parameters"] = tool_config.get("parameters", [])
            tool_entry["webhook"] = tool_config.get("webhook", {})
        else:
            # For structured output tools (default)
            tool_entry["type"] = "structured_output"
            tool_entry["parameters"] = tool_config.get("parameters", [])

        tool_configs.append(tool_entry)

    return tool_configs


# Timeout threshold for marking jobs as failed (5 minutes)
JOB_TIMEOUT_SECONDS = 3600
# Presigned URL caching constants
PRESIGNED_URL_EXPIRY_SECONDS = 3600  # 1 hour
PRESIGNED_URL_REFRESH_BUFFER_SECONDS = 300  # Refresh 5 minutes before expiry

# In-memory task storage (shared across routers)
tasks = {}
tasks_lock = threading.Lock()


# Lifecycle status for the run/job family (STT/TTS eval, agent tests,
# simulations, and annotation-eval jobs). `cancelled` is retained as a
# forward-compatible superset value; abort is tracked in `details.aborted`,
# not here. Kept as a `#` comment (not a docstring) so this internal note does
# NOT leak into the OpenAPI schema / public SDK — Pydantic promotes an enum's
# docstring to the schema `description`.
class TaskStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    CANCELLED = "cancelled"
    DONE = "done"
    FAILED = "failed"


# Lifecycle status for the annotation family — labelling jobs
# (`pending → in_progress → completed`) and the public annotation-eval view
# (which normalizes the internal `done` to `completed`). `queued`/`failed` are
# included as a forward-compatible superset for eval jobs surfaced here.
# `#` comment (not a docstring) on purpose — see TaskStatus note above.
class AnnotationStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


# Concrete value sets reused across routers for entity/job "type" fields.
# Additional mapped type sets (TestType / AgentInteractionType / EvaluatorType) live in shared_enums.py.
DataTypeLiteral = Literal["text", "audio"]
OutputTypeLiteral = Literal["binary", "rating"]
EvaluatorKindLiteral = Literal["single", "side_by_side"]

# Shared field docs so evaluator_type / data_type / output_type read identically
# everywhere they appear (evaluators, public, simulations). Enum meanings render
# as a markdown bullet list.
EVALUATOR_TYPE_DESCRIPTION = (
    "What the evaluator judges:\n\n"
    "- `tts`: TTS audio\n"
    "- `stt`: one transcript\n"
    "- `llm`: a reply with its conversation history\n"
    "- `llm-general`: a standalone input and output pair\n"
    "- `conversation`: a full conversation\n"
    "- `tool-call`: the tool calls an agent made\n"
)
TOOL_CALL_EVALUATOR_TYPE = "tool-call"
DATA_TYPE_DESCRIPTION = (
    "The modality the judge reads:\n\n"
    "- `text`\n"
    "- `audio`\n"
)
OUTPUT_TYPE_DESCRIPTION = (
    "How the evaluator scores:\n\n"
    "- `binary`: pass or fail\n"
    "- `rating`: a numeric score, using the scale in `output_config`\n"
)
SimulationRunType = Literal["text", "voice"]
AgentTestJobType = Literal["llm-unit-test", "llm-benchmark"]
EvalJobType = Literal["stt-eval", "tts-eval", "annotation-eval"]
# Keep in sync with db.ANNOTATION_TASK_TYPES and db.VALID_EVALUATOR_TYPES
# (Literal requires literal members, so the vocabulary is mirrored here).
AnnotationTaskTypeLiteral = Literal["stt", "llm", "llm-general", "conversation", "tts"]
MemberRoleLiteral = Literal["owner", "admin"]  # mirrors DB CHECK(role IN ('owner','admin'))
# How a labelling form treats the reasoning box on a judgement.
ReasoningMode = Literal["optional", "required", "hidden"]
EvaluatorUuid = Annotated[str, StringConstraints(min_length=36, max_length=36)]
NonBlankStr = Annotated[str, StringConstraints(pattern=r"\S")]
TestUuid = Annotated[str, StringConstraints(min_length=36, max_length=36)]

# Evaluator names that collide with reserved bulk-CSV output columns (an
# evaluator's name becomes a `<name>`/`<name>_reasoning` column in eval result
# rows, so a name matching a built-in column would clobber it). Compared
# case-insensitively after trimming.
RESERVED_EVALUATOR_NAMES = frozenset({"name", "conversation_history"})

# Bulleted gloss of the agent `type` enum, shared across every model that
# exposes it (agents, agent-tools, agent-tests, simulations) so the two values
# read identically everywhere.
AGENT_TYPE_DESCRIPTION = (
    "- `agent`: built inside Calibrate\n"
    "- `connection`: your existing agent connected to Calibrate"
)
# Bulleted gloss of the agent `interaction_type` enum. A separate axis from
# `type` above: `type` is how the agent is reached, `interaction_type` is what
# kind of task it's built for. It only gates which test types can link to the
# agent (conversation/response/tool_call tests need `conversation`, general
# tests need `general`); it does not change how the agent is invoked.
AGENT_INTERACTION_TYPE_DESCRIPTION = (
    "What the agent expects in the request body:\n\n"
    "- `conversation`: a normal back-and-forth agent, answers within an ongoing "
    'conversation. Receives `{"messages": [...]}`\n'
    "- `general`: a one-shot agent, takes a single plain input and produces a "
    'single plain output, no conversation. Receives `{"input": "..."}`'
)
# Status a job can carry at *creation* time: it either starts immediately
# (`in_progress`) or waits for a concurrency slot (`queued`). Narrower than
# TaskStatus so create-response docs advertise only the reachable values.
InitialTaskStatus = Literal["queued", "in_progress"]

EXAMPLE_TEST_UUID = "b1c2d3e4-f5a6-7890-bcde-f12345678901"
# Bulleted gloss of the test `type` enum, shared by every model that exposes it
# (full test responses and the trimmed list shape) so the values read the same
# everywhere.
TEST_TYPE_DESCRIPTION = (
    "What the test judges:\n\n"
    "- `response`: judges the generated reply\n"
    "- `tool_call`: diffs the generated tool calls\n"
    "- `conversation`: judges the full conversation\n"
    "- `general`: judges a single plain-text input/output pair with no conversation involved (e.g. summarization, extraction, classification)\n"
)


class TestListConfig(BaseModel):
    description: Optional[str] = Field(
        None,
        description="Short description of the test, shown in list views and searched on",
    )


class TestListResponse(BaseModel):
    """Trimmed test shape for list/index endpoints. The full config and hydrated
    evaluators live on the detail endpoint (`GET /tests/{uuid}`); the list keeps
    only what list and attach-dropdown views render."""

    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="Unique ID for the test",
        examples=[EXAMPLE_TEST_UUID],
    )
    name: str = Field(description="Name of the test")
    type: TestType = Field(description=TEST_TYPE_DESCRIPTION)
    config: Optional[TestListConfig] = Field(
        None,
        description="Trimmed config carrying only the test's description. Fetch the test by ID for the full config and evaluators",
    )
    created_at: str = Field(
        description="When the test was created (ISO 8601 UTC)"
    )
    updated_at: str = Field(
        description="When the test was last updated (ISO 8601 UTC)"
    )


def to_test_list_response(test_dict: Dict[str, Any]) -> "TestListResponse":
    """Project a test row down to the trimmed list shape.

    Keeps only `config.description` and drops the heavy `config.history` /
    `evaluation` / `settings` blocks and evaluator hydration (an N+1). List and
    attach-dropdown views read only uuid/name/type/description; the edit and
    duplicate dialogs refetch the full test by ID."""
    config = test_dict.get("config")
    list_config = (
        TestListConfig(description=config.get("description"))
        if isinstance(config, dict)
        else None
    )
    return TestListResponse(
        uuid=test_dict["uuid"],
        name=test_dict["name"],
        type=test_dict["type"],
        config=list_config,
        created_at=test_dict["created_at"],
        updated_at=test_dict["updated_at"],
    )


class EvaluatorRunEntry(BaseModel):
    """One evaluator's aggregate metrics for an STT/TTS provider, paired with evaluator UUID.

    Canonical aggregate location: clients should read aggregate stats from
    here, not from the parallel ``provider_results[i].metrics[<display name>]``
    entries (those are kept for back-compat and may be retired in a later
    release).
    """

    evaluator_uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the evaluator",
    )
    metric_key: (
        str  # key as emitted in metrics.json (derived from CLI/config at run time)
    )
    aggregate: Dict[str, Any]
    name: Optional[str] = None  # filled on API read from DB + job snapshot
    description: Optional[str] = None  # filled on API read from current DB row
    evaluator_version_id: Optional[str] = Field(
        None,
        min_length=36,
        max_length=36,
        description="Pinned evaluator version ID at job-submit time",
    )
    output_type: Optional[OutputTypeLiteral] = Field(
        None, description="Output type. Drives per-row typing"
    )


class ProviderResult(BaseModel):
    provider: str
    success: Optional[bool] = None  # None while in progress, True/False when done
    metrics: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = (
        None  # dict (new format) or list (backward compat)
    )
    results: Optional[List[Dict[str, Any]]] = None
    evaluator_runs: Optional[List[EvaluatorRunEntry]] = None


class TaskCreateResponse(BaseModel):
    task_id: str = Field(
        min_length=36,
        max_length=36,
        description="Unique identifier for this evaluation job",
        examples=["a3b2c1d0-e5f4-3210-abcd-ef1234567890"],
    )
    status: InitialTaskStatus = Field(
        description="Current status of the evaluation job"
    )
    dataset_id: Optional[str] = Field(
        None,
        min_length=36,
        max_length=36,
        description="ID of the dataset being evaluated",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    dataset_name: Optional[str] = Field(
        None, description="Name of the dataset being evaluated"
    )


class TaskStatusResponse(BaseModel):
    task_id: str = Field(
        min_length=36,
        max_length=36,
        description="Evaluation job ID",
    )
    status: TaskStatus = Field(
        description="Current status of the evaluation job"
    )
    language: Optional[str] = None
    dataset_id: Optional[str] = Field(
        None,
        min_length=36,
        max_length=36,
        description="Source dataset ID",
    )
    dataset_name: Optional[str] = None
    provider_results: Optional[List[ProviderResult]] = None
    leaderboard_summary: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    is_public: bool = False
    share_token: Optional[str] = None


def kill_process_group(pid: int, job_id: str) -> bool:
    """Kill a process group by PID.

    Args:
        pid: Process ID (also used as PGID when start_new_session=True)
        job_id: Job ID for logging

    Returns:
        True if process was killed or didn't exist, False on error
    """
    if not pid:
        return True

    try:
        os.killpg(pid, signal.SIGTERM)
        logger.info(f"Job {job_id}: Sent SIGTERM to process group {pid}")

        time.sleep(0.5)

        try:
            os.killpg(pid, signal.SIGKILL)
            logger.info(f"Job {job_id}: Sent SIGKILL to process group {pid}")
        except (ProcessLookupError, PermissionError):
            # Process already terminated after SIGTERM
            logger.info(
                f"Job {job_id}: Process group {pid} already terminated after SIGTERM"
            )

        return True
    except ProcessLookupError:
        logger.info(f"Job {job_id}: Process group {pid} not found (already dead)")
        return True
    except PermissionError:
        logger.warning(f"Job {job_id}: No permission to kill process group {pid}")
        return False
    except Exception as e:
        logger.error(f"Job {job_id}: Error killing process group {pid}: {e}")
        return False


def kill_processes_from_dict(pids_dict: dict, job_id: str) -> None:
    """Kill multiple processes from a dict mapping (e.g., provider -> PID).

    Args:
        pids_dict: Dict mapping names to PIDs (e.g., {"deepgram": 12345, "openai": 12346})
        job_id: Job ID for logging
    """
    if not pids_dict:
        logger.info(f"Job {job_id}: No running PIDs to kill")
        return

    for name, pid in pids_dict.items():
        if not pid:
            continue
        try:
            os.killpg(pid, signal.SIGTERM)
            logger.info(f"Job {job_id}: Sent SIGTERM to process group {pid} ({name})")

            time.sleep(0.5)

            try:
                os.killpg(pid, signal.SIGKILL)
                logger.info(
                    f"Job {job_id}: Sent SIGKILL to process group {pid} ({name})"
                )
            except ProcessLookupError:
                logger.info(
                    f"Job {job_id}: Process group {pid} ({name}) already terminated"
                )
        except ProcessLookupError:
            logger.info(f"Job {job_id}: Process group {pid} ({name}) not found")
        except PermissionError:
            logger.warning(
                f"Job {job_id}: No permission to kill process group {pid} ({name})"
            )
        except Exception as e:
            logger.error(
                f"Job {job_id}: Error killing process group {pid} ({name}): {e}"
            )


def is_job_timed_out(
    updated_at: str, timeout_seconds: int = JOB_TIMEOUT_SECONDS
) -> bool:
    """Check if a job has timed out based on its updated_at timestamp.

    Args:
        updated_at: ISO format timestamp string (from SQLite, stored in UTC)

    Returns:
        True if the job hasn't been updated in more than JOB_TIMEOUT_SECONDS
    """
    try:
        # Parse the timestamp (SQLite format: "YYYY-MM-DD HH:MM:SS", stored in UTC)
        last_update = datetime.fromisoformat(updated_at.replace(" ", "T"))
        # Use UTC for comparison since SQLite CURRENT_TIMESTAMP is in UTC
        timeout_threshold = datetime.utcnow() - timedelta(seconds=timeout_seconds)
        return last_update < timeout_threshold
    except Exception as e:
        logger.warning(f"Error parsing timestamp {updated_at}: {e}")
        return False


@lru_cache(maxsize=4)
def _build_s3_client(
    endpoint_url: Optional[str],
    aws_access_key_id: Optional[str],
    aws_secret_access_key: Optional[str],
    aws_region: str,
):
    """Construct (and cache) one boto3 S3 client per credential/endpoint combo.

    Client construction costs ~2ms — negligible once, ruinous in a loop. Read
    paths that presign per row (e.g. `presign_annotation_items_audio` over a
    620-item annotation task) called this once per item, which dominated the
    whole request. Cached on the resolved settings rather than globally so a
    test or a runtime env change still builds a matching client. boto3 clients
    are thread-safe for the calls made here (signing + get/put object).
    """
    # One shared client means one shared connection pool, so it has to be wide
    # enough for the request thread pool plus the background job runners —
    # botocore's default of 10 would leave concurrent artifact transfers opening
    # and discarding sockets.
    config_kwargs = {"max_pool_connections": 50}
    if endpoint_url:
        config_kwargs["request_checksum_calculation"] = "when_required"
        config_kwargs["response_checksum_validation"] = "when_required"

    kwargs = {"region_name": aws_region, "config": Config(**config_kwargs)}
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if aws_access_key_id and aws_secret_access_key:
        kwargs["aws_access_key_id"] = aws_access_key_id
        kwargs["aws_secret_access_key"] = aws_secret_access_key

    return boto3.client("s3", **kwargs)


def get_s3_client():
    """Get S3-compatible client. Honors S3_ENDPOINT_URL for GCS interop.

    Treats empty strings as unset so docker-compose passing through
    `${AWS_REGION:-}` (etc.) doesn't override the code default with "".

    When S3_ENDPOINT_URL is set (i.e. talking to a non-AWS endpoint like GCS),
    pin checksum behavior to "when_required" — boto3 >=1.36's default
    "when_supported" adds x-amz-checksum-* headers that GCS's S3 interop layer
    rejects with SignatureDoesNotMatch. AWS S3 itself handles either setting.
    """
    # Reuse the validating mode check so an invalid OBJECT_STORAGE_MODE fails the
    # same way here as everywhere else (rather than silently building a real
    # client for a typo'd value).
    if is_local_object_storage():
        return None

    return _build_s3_client(
        os.getenv("S3_ENDPOINT_URL") or None,
        os.getenv("AWS_ACCESS_KEY_ID") or None,
        os.getenv("AWS_SECRET_ACCESS_KEY") or None,
        os.getenv("AWS_REGION") or "ap-south-1",
    )


LOCAL_STORAGE_BUCKET = "local-dev-artifacts"

# URL path prefix for the dev-mode local object-storage stand-in. In local mode
# (`OBJECT_STORAGE_MODE=local`) there is no S3 — files are served/uploaded via
# `GET/PUT {LOCAL_ARTIFACTS_URL_PREFIX}<key>` (see the route in main.py). The
# download-URL builder and the audio-path normalizer both key off this, so it
# lives here as the single source of truth.
LOCAL_ARTIFACTS_URL_PREFIX = "/local-artifacts/"


def get_object_storage_mode() -> str:
    """Return the configured artifact storage mode.

    ``s3`` is the production default. ``local`` is a development-only shim that
    stores objects under ``LOCAL_ARTIFACT_ROOT`` using the same object keys.
    """
    mode = (os.getenv("OBJECT_STORAGE_MODE") or "s3").strip().lower()
    if mode not in {"s3", "local"}:
        raise ValueError("OBJECT_STORAGE_MODE must be either 's3' or 'local'")
    return mode


def is_local_object_storage() -> bool:
    return get_object_storage_mode() == "local"


def get_local_artifact_root() -> Path:
    configured = os.getenv("LOCAL_ARTIFACT_ROOT")
    if configured:
        root = Path(configured)
    else:
        root = Path(env_str("DB_ROOT_DIR", ".")) / "artifacts"
    return root.expanduser().resolve()


def get_local_artifact_path(key: str) -> Path:
    root = get_local_artifact_root()
    parts = [part for part in key.replace("\\", "/").split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError("Invalid local artifact path")
    path = (root.joinpath(*parts)).resolve()
    path.relative_to(root)
    return path


def get_local_artifact_url(key: str) -> str:
    path = quote(key.lstrip("/"), safe="/")
    relative_url = f"{LOCAL_ARTIFACTS_URL_PREFIX}{path}"
    base_url = os.getenv("LOCAL_ARTIFACT_BASE_URL")
    if not base_url:
        return relative_url
    return f"{base_url.rstrip('/')}{relative_url}"


def get_s3_output_config():
    """Get the configured artifact bucket.

    In local development mode this returns a stable sentinel bucket so existing
    ``s3://bucket/key`` paths keep working without AWS.
    """
    if is_local_object_storage():
        return os.getenv("LOCAL_ARTIFACT_BUCKET") or LOCAL_STORAGE_BUCKET

    bucket = os.getenv("S3_OUTPUT_BUCKET")

    if not bucket:
        raise ValueError("S3_OUTPUT_BUCKET environment variable is required")

    return bucket


def upload_file_to_s3(
    s3_client,
    local_path: Union[str, Path],
    bucket: str,
    s3_key: str,
) -> None:
    """Upload a local file to S3 with a guessed Content-Type.

    Setting Content-Type ensures browsers render supported files (JSON, audio,
    text) inline instead of forcing a download (which happens when S3 defaults
    to binary/octet-stream).
    """
    if is_local_object_storage():
        destination = get_local_artifact_path(s3_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, destination)
        logger.info("Stored local artifact at %s", destination)
        return

    content_type, _ = mimetypes.guess_type(str(local_path))
    extra_args = {"ContentType": content_type} if content_type else None
    s3_client.upload_file(str(local_path), bucket, s3_key, ExtraArgs=extra_args)


def download_file_from_s3(
    s3_client,
    bucket: str,
    s3_key: str,
    local_path: Union[str, Path],
) -> None:
    """Download a single object to ``local_path``.

    In local mode this copies from ``LOCAL_ARTIFACT_ROOT`` using the same key
    (``bucket`` is ignored, mirroring :func:`upload_file_to_s3`), so job runners
    can fetch their inputs without a real S3 client.
    """
    if is_local_object_storage():
        source = get_local_artifact_path(s3_key)
        if not source.is_file():
            raise FileNotFoundError(
                f"Audio file not found for storage key {s3_key!r} "
                f"(expected at {source}). Upload the file before running evaluators."
            )
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, local_path)
        return

    s3_client.download_file(bucket, s3_key, str(local_path))


def upload_top_level_files_to_s3(
    s3_client,
    local_dir: Path,
    bucket: str,
    key_prefix: str,
) -> None:
    """Upload only regular files directly under ``local_dir`` (e.g. run-level ``logs``, ``leaderboard.csv``).

    Subdirectories are ignored. Use :func:`upload_directory_tree_to_s3` for a full tree.
    """
    if not local_dir or not local_dir.is_dir():
        return
    prefix = key_prefix.rstrip("/")
    for p in local_dir.iterdir():
        if p.is_file():
            s3_key = f"{prefix}/{p.name}"
            upload_file_to_s3(s3_client, p, bucket, s3_key)


def upload_directory_tree_to_s3(
    s3_client,
    local_root: Path,
    bucket: str,
    key_prefix: str,
) -> None:
    """Recursively upload every file under ``local_root`` to ``s3://bucket/{key_prefix}/<relative>``."""
    if not local_root or not local_root.exists():
        return
    local_root = local_root.resolve()
    prefix = key_prefix.rstrip("/")
    for root, dirs, files in os.walk(local_root):
        for file in files:
            local_file_path = Path(root) / file
            relative_path = local_file_path.relative_to(local_root)
            s3_key = f"{prefix}/{relative_path.as_posix()}"
            upload_file_to_s3(s3_client, local_file_path, bucket, s3_key)


class UploadTooLarge(ValueError):
    """An uploaded archive ran past the byte budget it was read with."""


def extract_uploaded_archive(
    fileobj,
    dest: Path,
    *,
    keep: Callable[[str], bool],
    max_bytes: int,
) -> Path:
    """Unpack the files `keep` accepts out of an uploaded tar, into `dest/run`.

    Members are matched by name and rebuilt one at a time rather than handed to
    ``extractall``, so a crafted archive cannot write outside `dest`. Raises
    :class:`UploadTooLarge` and ``ValueError`` on an archive that will not open.
    Returns the folder the files were written into.

    `max_bytes` bounds BOTH what is read from the caller and what is written to
    disk. A tar is compressed, so bounding only the upload lets a small archive
    of repetitive content unpack to hundreds of times its size and fill the disk
    the database lives on. Written bytes are counted as they land rather than
    taken from each member's header, which an archive is free to understate.
    """
    archive_path = dest / "upload.tar"
    written = 0
    with open(archive_path, "wb") as out:
        while chunk := fileobj.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise UploadTooLarge(
                    f"Archive is larger than {max_bytes // (1024 * 1024)} MB."
                )
            out.write(chunk)

    extracted = dest / "run"
    unpacked = 0
    try:
        with tarfile.open(archive_path) as tar:
            for member in tar.getmembers():
                if not member.isfile() or not keep(member.name):
                    continue
                relative = Path(member.name)
                # macOS `tar` writes an AppleDouble sidecar beside each file,
                # `._leaderboard.csv` next to `leaderboard.csv`. It matches the
                # same name patterns but holds binary metadata, and sorts first
                # wherever a reader globs for one of these by extension.
                if relative.name.startswith("._"):
                    continue
                if relative.is_absolute() or ".." in relative.parts:
                    continue
                source = tar.extractfile(member)
                if source is None:
                    continue
                target = extracted / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as handle:
                    while chunk := source.read(1024 * 1024):
                        unpacked += len(chunk)
                        if unpacked > max_bytes:
                            raise UploadTooLarge(
                                f"Archive unpacks to more than "
                                f"{max_bytes // (1024 * 1024)} MB."
                            )
                        handle.write(chunk)
    except tarfile.TarError as exc:
        raise ValueError(f"Could not read the archive: {exc}")
    finally:
        archive_path.unlink(missing_ok=True)
    return extracted


def locate_run_root(extracted: Path, marker: str, *, what: str) -> Tuple[Path, List[str]]:
    """Find the folder holding a calibrate run's result folders, and name them.

    A result folder is one holding `marker`, which is what separates it from the
    `leaderboard` folder sitting alongside. Only the shallowest matches count:
    calibrate leaves working folders whose own nested runs would otherwise read
    as extra results. Raises ``ValueError`` when there are none, or when they
    sit under more than one run.
    """
    matches = sorted(extracted.rglob(marker))
    if not matches:
        raise ValueError(
            f"No `{marker}` in the archive. Send the calibrate output folder."
        )
    shallowest = min(len(match.parts) for match in matches)
    matches = [match for match in matches if len(match.parts) == shallowest]
    roots = {match.parent.parent for match in matches}
    if len(roots) > 1:
        raise ValueError(
            f"The archive holds {what} folders under more than one run folder. "
            f"Send one run at a time."
        )
    return roots.pop(), [match.parent.name for match in matches]


def list_object_keys(s3_client, bucket: str, prefix: str = "") -> List[str]:
    """List object keys under ``prefix``.

    In local mode this walks ``LOCAL_ARTIFACT_ROOT`` and returns keys relative to
    it (``bucket`` ignored, mirroring the upload/download helpers), so listing
    works without a real S3 client. In S3 mode it paginates ``list_objects_v2``.
    """
    if is_local_object_storage():
        root = get_local_artifact_root()
        base = get_local_artifact_path(prefix) if prefix.strip("/") else root
        if not base.exists():
            return []
        return [
            p.relative_to(root).as_posix()
            for p in sorted(base.rglob("*"))
            if p.is_file()
        ]

    keys: List[str] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def generate_presigned_download_url(
    s3_key: str,
    bucket: Optional[str] = None,
    expiration: int = PRESIGNED_URL_EXPIRY_SECONDS,
) -> Optional[str]:
    """Generate a presigned URL for downloading (get_object) from S3.

    Args:
        s3_key: The S3 object key
        bucket: S3 bucket name (defaults to S3_OUTPUT_BUCKET env var)
        expiration: URL expiration time in seconds (default: 1 hour)

    Returns:
        Presigned URL string, or None if generation fails
    """
    try:
        if is_local_object_storage():
            return get_local_artifact_url(s3_key)

        s3 = get_s3_client()
        s3_bucket = bucket or get_s3_output_config()

        return s3.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": s3_bucket,
                "Key": s3_key,
            },
            ExpiresIn=expiration,
        )
    except Exception as e:
        logger.warning(f"Failed to generate presigned download URL for {s3_key}: {e}")
        return None


def normalize_stored_audio_path(audio_path: Optional[str]) -> Optional[str]:
    """Trim a persisted audio reference to a canonical storage reference.

    Annotation items store either a bare key (``tts/media/<uuid>.wav``) or an
    ``s3://bucket/key`` URI — exactly what ``POST /presigned-url`` returns. Just
    strip surrounding whitespace and any leading slash; an ``s3://`` URI is left
    intact (it has no leading slash to strip)."""
    if not audio_path:
        return audio_path
    return str(audio_path).strip().lstrip("/")


def resolve_stored_audio_bucket_and_key(audio_path: str) -> Tuple[str, str]:
    """Parse a normalized or raw stored audio reference into (bucket, key)."""
    normalized = normalize_stored_audio_path(audio_path) or ""
    if normalized.startswith("s3://"):
        parts = normalized[5:].split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""
        return bucket, key
    if normalized.startswith("http://") or normalized.startswith("https://"):
        raise ValueError(
            "audio_path must be a storage key or s3:// URI, not an external URL"
        )
    return get_s3_output_config(), normalized


def presign_audio_path(
    audio_path: Optional[str],
    expiration: int = PRESIGNED_URL_EXPIRY_SECONDS,
) -> Optional[str]:
    """Convert an s3://bucket/key path (or plain key) to a presigned download URL."""
    if not audio_path:
        return audio_path
    normalized = normalize_stored_audio_path(audio_path)
    # An external URL is already fetchable — pass it through. This also keeps
    # resolve_stored_audio_bucket_and_key below from seeing one (it would raise).
    if normalized and (
        normalized.startswith("http://") or normalized.startswith("https://")
    ):
        return normalized
    bucket, key = resolve_stored_audio_bucket_and_key(audio_path)
    if not key:
        return audio_path
    return (
        generate_presigned_download_url(key, bucket=bucket, expiration=expiration)
        or audio_path
    )


# Long TTL for audio playback URLs handed to annotation reads. Unauthenticated
# annotators (public labelling / view routes) may keep a labelling job open for
# a whole work session, so a 1-hour URL would expire mid-session and break
# playback. 12h comfortably covers a working day and stays well under S3
# SigV4's 7-day presign ceiling.
ANNOTATION_AUDIO_URL_EXPIRY_SECONDS = 12 * 3600


def org_logo_url(settings: Dict[str, Any]) -> Optional[str]:
    """A download address for the workspace's logo, or None when it has none."""
    path = settings["branding"]["logo_path"]
    return path and generate_presigned_download_url(
        path, expiration=ANNOTATION_AUDIO_URL_EXPIRY_SECONDS
    )


def messages_with_file(payload: Any) -> List[Dict[str, Any]]:
    """Every message of an annotation item that carries a `file`."""
    if not isinstance(payload, dict):
        return []
    messages = [
        *(payload.get("chat_history") or []),
        *(payload.get("transcript") or []),
        *(payload.get(key) for key in ("input", "agent_response", "output")),
    ]
    return [
        m for m in messages if isinstance(m, dict) and isinstance(m.get("file"), dict)
    ]


ITEM_FILES_FOLDER = "annotation-files/"


def item_file_prefix(org_uuid: str) -> str:
    """Folder holding the files one workspace uploaded for its annotation items."""
    return f"{ITEM_FILES_FOLDER}{org_uuid}/"


def claim_item_files(payload: Dict[str, Any], org_uuid: str) -> None:
    """Keep only a workspace's own storage key on each file of an item, in place.

    Reads sign whatever key is stored, so a key outside the workspace's folder
    would hand out another workspace's file. Raises ValueError on one."""
    for message in messages_with_file(payload):
        path = message["file"]["path"]
        if not path.startswith(item_file_prefix(org_uuid)) or ".." in path:
            raise ValueError(path)
        message["file"].pop("url", None)


def sign_item_files(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add a fresh `url` beside the stored `path` of every file, in place."""
    for item in items:
        for message in messages_with_file(item.get("payload")):
            path = message["file"].get("path")
            # Older items may hold an unrelated `file` a client put on a message.
            if str(path).startswith(ITEM_FILES_FOLDER):
                message["file"]["url"] = generate_presigned_download_url(
                    path, expiration=ANNOTATION_AUDIO_URL_EXPIRY_SECONDS
                )
    return items


def why_evaluators_cannot_run(item: Dict[str, Any]) -> Optional[str]:
    """The reason an item cannot be judged, or None when it can.

    Evaluators read text only. A voice note is readable when its message's
    `content` holds the transcript."""
    kinds = {
        message["file"].get("type")
        for message in messages_with_file(item.get("payload"))
        if message["file"].get("type") != "audio"
        or not (message.get("content") or "").strip()
    }
    names = [
        name
        for kind, name in (
            ("image", "images"),
            ("video", "videos"),
            ("audio", "voice notes without a transcript"),
        )
        if kind in kinds
    ]
    if not names:
        return None
    listed = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
    return f"The evaluator cannot run on this item because it has one or more {listed}"


def presign_annotation_items_audio(
    items: List[Dict[str, Any]],
    task_type: Optional[str],
    expiration: int = ANNOTATION_AUDIO_URL_EXPIRY_SECONDS,
) -> List[Dict[str, Any]]:
    """Sign every file in the items' messages, and for a `tts` annotation task
    replace each item's stored `payload.audio_path`
    (an S3 key/URI, never a persisted signed URL) with a freshly presigned
    download URL so the clip plays in the browser.

    Mutates the item payloads in place and returns the same list. No-op for
    items with neither files nor `audio_path`, so it is safe
    to call on every annotation-item read path. Signing on read (rather than
    storing a URL) keeps frozen evaluator-run snapshots replayable — the key
    never expires, only the URL minted per request does.
    """
    sign_item_files(items)
    if task_type != "tts":
        return items
    for item in items:
        payload = item.get("payload") if isinstance(item, dict) else None
        if isinstance(payload, dict) and payload.get("audio_path"):
            payload["audio_path"] = presign_audio_path(
                payload["audio_path"], expiration=expiration
            )
    return items


JUDGE_TURN_KEYS = ("role", "content", "tool_calls", "tool_call_id")


def message_text(value: Any) -> Any:
    """A reply field is a string, or `{content, label?, versions?}`; return its text."""
    if isinstance(value, dict):
        return value.get("content")
    return value


def judge_turn(turn: Any) -> Any:
    """Drop `label`, `versions` and any other extra key so the judge sees only the default text."""
    if not isinstance(turn, dict):
        return turn
    return {k: v for k, v in turn.items() if k in JUDGE_TURN_KEYS}


def is_tool_call_evaluator(ev: Dict[str, Any]) -> bool:
    return ev.get("evaluator_type") == TOOL_CALL_EVALUATOR_TYPE


def evaluators_fitting_row(
    evaluators: List[Dict[str, Any]], row_is_tool_call: bool
) -> List[Dict[str, Any]]:
    """Tool-call evaluators judge only tool-call rows, every other evaluator only the rest."""
    return [ev for ev in evaluators if is_tool_call_evaluator(ev) == row_is_tool_call]


def is_tool_call_row(item: Dict[str, Any]) -> bool:
    """True when an annotation item is judged on the tool call it made rather
    than on a text reply. Safe on any item — returns False for stt/tts/
    conversation rows, which carry none of these fields.

    Two shapes qualify. An item built from a tool-call test or trace carries
    `expected_tool_calls` / `actual_tool_calls`, and the mere presence of
    either list settles it whatever the agent produced: an agent that answered
    in words instead of calling the tool is the failure being judged, and the
    empty list it leaves behind must not read as a text row.
    Any other item qualifies only the original way — a tool call in place of a
    reply: no `agent_response` / `output` text and a non-empty `tool_calls`
    list.

    The canonical home for this rule — `db._TOOL_CALL_ITEM_CONDITION` mirrors
    it in raw SQL for a WHERE clause and must move with it."""
    payload = item.get("payload")
    if not isinstance(payload, dict):
        return False
    if isinstance(payload.get("expected_tool_calls"), list) or isinstance(
        payload.get("actual_tool_calls"), list
    ):
        return True
    text = message_text(payload.get("agent_response"))
    if text is None:
        text = message_text(payload.get("output"))
    calls = payload.get("tool_calls")
    return not text and isinstance(calls, list) and bool(calls)


def generate_presigned_upload_url(
    s3_key: str,
    content_type: str,
    bucket: Optional[str] = None,
    expiration: int = PRESIGNED_URL_EXPIRY_SECONDS,
) -> Optional[str]:
    """Generate a presigned URL for uploading (put_object) to S3.

    Args:
        s3_key: The S3 object key
        content_type: The content type of the file to upload
        bucket: S3 bucket name (defaults to S3_OUTPUT_BUCKET env var)
        expiration: URL expiration time in seconds (default: 1 hour)

    Returns:
        Presigned URL string, or None if generation fails
    """
    try:
        if is_local_object_storage():
            return get_local_artifact_url(s3_key)

        s3 = get_s3_client()
        s3_bucket = bucket or get_s3_output_config()

        return s3.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": s3_bucket,
                "Key": s3_key,
                "ContentType": content_type,
            },
            ExpiresIn=expiration,
        )
    except Exception as e:
        logger.warning(f"Failed to generate presigned upload URL for {s3_key}: {e}")
        return None


def get_max_concurrent_jobs() -> int:
    """Get the maximum number of concurrent jobs from environment variable.

    Defaults to 2 if not set.
    """
    return int(os.getenv("MAX_CONCURRENT_JOBS"))


def get_max_concurrent_jobs_per_org() -> int:
    """Get the maximum number of concurrent jobs per org from environment variable.

    Defaults to 1 if not set. Set to 0 to disable org-level limit.

    For one release we read `MAX_CONCURRENT_JOBS_PER_ORG` (new name) and fall back
    to `MAX_CONCURRENT_JOBS_PER_USER` (old name) — the migration renamed the
    scope from per-user to per-org. The old env var keeps working so deployments
    can roll forward without a coordinated config change.
    """
    raw_new = os.getenv("MAX_CONCURRENT_JOBS_PER_ORG")
    if raw_new is not None:
        return int(raw_new)
    raw_old = os.getenv("MAX_CONCURRENT_JOBS_PER_USER")
    if raw_old is not None:
        logger.warning(
            "MAX_CONCURRENT_JOBS_PER_USER is deprecated; rename to "
            "MAX_CONCURRENT_JOBS_PER_ORG."
        )
        return int(raw_old)
    return 1


# Job queue lock to ensure thread-safe queue operations. Reentrant so a caller
# can hold it across `can_start_*_job(...)` + the job INSERT (see
# `job_slot`) even though those helpers take it themselves.
_job_queue_lock = threading.RLock()


@contextmanager
def job_slot(capacity_check: callable):
    """Claim a queue slot: yields the status a new job should be created with.

    `can_start_*_job(...)` only locks while counting, so on its own it is a
    check-then-act race: two submissions can both see a free slot and both
    launch, blowing past MAX_CONCURRENT_JOBS. Request handlers run in the
    thread pool, so this is reachable from plain concurrent HTTP calls. Write
    the job row inside the `with` so it counts against the limit before the
    next caller counts. Starting the worker thread belongs outside.

        with job_slot(lambda: can_start_job(EVAL_JOB_TYPES, org)) as status:
            job_id = create_job(..., status=status)
    """
    with _job_queue_lock:
        yield (
            TaskStatus.IN_PROGRESS.value
            if capacity_check()
            else TaskStatus.QUEUED.value
        )


# Registry of job starter callbacks by job type
_job_starters: Dict[str, callable] = {}


def register_job_starter(job_type: str, starter_callback: callable) -> None:
    """Register a callback function for starting jobs of a specific type.

    Args:
        job_type: The job type (e.g., "stt-eval", "tts-eval")
        starter_callback: Function that takes a job dict and starts the job.
    """
    _job_starters[job_type] = starter_callback
    logger.info(f"Registered job starter for type: {job_type}")


def try_start_queued_job(job_types: List[str]) -> bool:
    """Try to start the next queued job if there's capacity.

    Checks both global limit and per-org limit for each queued job.

    Args:
        job_types: List of job types to consider (e.g., ["stt-eval", "tts-eval"])

    Returns:
        True if a job was started, False otherwise.
    """
    from db import (
        count_running_jobs,
        count_running_jobs_for_org,
        get_queued_jobs,
        update_job,
    )

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_jobs(job_types)

        logger.info(f"Job queue check: {running_count}/{max_jobs} jobs running")

        if running_count >= max_jobs:
            logger.info("Max concurrent jobs reached, not starting new job")
            return False

        queued_jobs = get_queued_jobs(job_types)
        if not queued_jobs:
            logger.info("No queued jobs to start")
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        job_to_start = None

        for job in queued_jobs:
            org_uuid = job.get("org_uuid")
            if max_jobs_per_org > 0 and org_uuid:  # 0 means disabled
                org_running_count = count_running_jobs_for_org(org_uuid, job_types)
                if org_running_count >= max_jobs_per_org:
                    logger.info(
                        f"Org {org_uuid} has {org_running_count}/{max_jobs_per_org} jobs running, skipping job {job['uuid']}"
                    )
                    continue
            job_to_start = job
            break

        if not job_to_start:
            logger.info("No queued jobs can be started (all orgs at their limit)")
            return False

        job_id = job_to_start["uuid"]
        job_type = job_to_start.get("type")

        # Find the appropriate starter callback
        starter_callback = _job_starters.get(job_type)
        if not starter_callback:
            logger.error(f"No job starter registered for type: {job_type}")
            return False

        # Update status to in_progress before starting
        update_job(job_id, status=TaskStatus.IN_PROGRESS.value)
        logger.info(f"Starting queued job {job_id} of type {job_type}")

        try:
            # Start the job (this should spawn a thread)
            starter_callback(job_to_start)
            return True
        except Exception as e:
            # If starting fails, mark as done with error
            logger.error(f"Failed to start job {job_id}: {e}")
            update_job(
                job_id,
                status=TaskStatus.DONE.value,
                results={"error": f"Failed to start job: {str(e)}"},
            )
            return False


def can_start_job(job_types: List[str], org_uuid: str) -> bool:
    """Check if there's capacity to start a new job immediately.

    Checks both global limit and per-org limit.

    Args:
        job_types: List of job types to consider for counting running jobs.
        org_uuid: UUID of the org requesting the job.

    Returns:
        True if a new job can be started, False otherwise.
    """
    from db import count_running_jobs, count_running_jobs_for_org

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_jobs(job_types)
        if running_count >= max_jobs:
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        if max_jobs_per_org > 0:  # 0 means disabled
            org_running_count = count_running_jobs_for_org(org_uuid, job_types)
            if org_running_count >= max_jobs_per_org:
                return False

        return True


# ============ Agent Test Job Queue Functions ============


def try_start_queued_agent_test_job(job_types: List[str]) -> bool:
    """Try to start the next queued agent test job if there's capacity.

    Checks both global limit and per-org limit for each queued job.

    Args:
        job_types: List of job types to consider (e.g., ["llm-unit-test", "llm-benchmark"])

    Returns:
        True if a job was started, False otherwise.
    """
    from db import (
        count_running_agent_test_jobs,
        count_running_agent_test_jobs_for_org,
        get_queued_agent_test_jobs,
        update_agent_test_job,
    )

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_agent_test_jobs(job_types)

        logger.info(
            f"Agent test job queue check: {running_count}/{max_jobs} jobs running"
        )

        if running_count >= max_jobs:
            logger.info("Max concurrent jobs reached, not starting new agent test job")
            return False

        queued_jobs = get_queued_agent_test_jobs(job_types)
        if not queued_jobs:
            logger.info("No queued agent test jobs to start")
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        job_to_start = None

        for job in queued_jobs:
            org_uuid = job.get("org_uuid")
            if max_jobs_per_org > 0 and org_uuid:  # 0 means disabled
                org_running_count = count_running_agent_test_jobs_for_org(
                    org_uuid, job_types
                )
                if org_running_count >= max_jobs_per_org:
                    logger.info(
                        f"Org {org_uuid} has {org_running_count}/{max_jobs_per_org} agent test jobs running, skipping job {job['uuid']}"
                    )
                    continue
            job_to_start = job
            break

        if not job_to_start:
            logger.info(
                "No queued agent test jobs can be started (all orgs at their limit)"
            )
            return False

        job_id = job_to_start["uuid"]
        job_type = job_to_start.get("type")

        # Find the appropriate starter callback
        starter_callback = _job_starters.get(job_type)
        if not starter_callback:
            logger.error(f"No job starter registered for type: {job_type}")
            return False

        # Update status to in_progress before starting
        update_agent_test_job(job_id, status=TaskStatus.IN_PROGRESS.value)
        logger.info(f"Starting queued agent test job {job_id} of type {job_type}")

        try:
            # Start the job (this should spawn a thread)
            starter_callback(job_to_start)
            return True
        except Exception as e:
            # If starting fails, mark as done with error
            logger.error(f"Failed to start agent test job {job_id}: {e}")
            update_agent_test_job(
                job_id,
                status=TaskStatus.DONE.value,
                results={"error": f"Failed to start job: {str(e)}"},
            )
            return False


def can_start_agent_test_job(job_types: List[str], org_uuid: str) -> bool:
    """Check if there's capacity to start a new agent test job immediately.

    Checks both global limit and per-org limit.

    Args:
        job_types: List of job types to consider for counting running jobs.
        org_uuid: UUID of the org requesting the job.

    Returns:
        True if a new job can be started, False otherwise.
    """
    from db import count_running_agent_test_jobs, count_running_agent_test_jobs_for_org

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_agent_test_jobs(job_types)
        if running_count >= max_jobs:
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        if max_jobs_per_org > 0:  # 0 means disabled
            org_running_count = count_running_agent_test_jobs_for_org(
                org_uuid, job_types
            )
            if org_running_count >= max_jobs_per_org:
                return False

        return True


# ============ Simulation Job Queue Functions ============


def try_start_queued_simulation_job(job_types: List[str]) -> bool:
    """Try to start the next queued simulation job if there's capacity.

    Checks both global limit and per-org limit for each queued job.

    Args:
        job_types: List of job types to consider (e.g., ["text", "voice"])

    Returns:
        True if a job was started, False otherwise.
    """
    from db import (
        count_running_simulation_jobs,
        count_running_simulation_jobs_for_org,
        get_queued_simulation_jobs,
        update_simulation_job,
    )

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_simulation_jobs(job_types)

        logger.info(
            f"Simulation job queue check: {running_count}/{max_jobs} jobs running"
        )

        if running_count >= max_jobs:
            logger.info("Max concurrent jobs reached, not starting new simulation job")
            return False

        queued_jobs = get_queued_simulation_jobs(job_types)
        if not queued_jobs:
            logger.info("No queued simulation jobs to start")
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        job_to_start = None

        for job in queued_jobs:
            org_uuid = job.get("org_uuid")
            if max_jobs_per_org > 0 and org_uuid:  # 0 means disabled
                org_running_count = count_running_simulation_jobs_for_org(
                    org_uuid, job_types
                )
                if org_running_count >= max_jobs_per_org:
                    logger.info(
                        f"Org {org_uuid} has {org_running_count}/{max_jobs_per_org} simulation jobs running, skipping job {job['uuid']}"
                    )
                    continue
            job_to_start = job
            break

        if not job_to_start:
            logger.info(
                "No queued simulation jobs can be started (all orgs at their limit)"
            )
            return False

        job_id = job_to_start["uuid"]
        job_type = job_to_start.get("type")

        # Find the appropriate starter callback
        starter_callback = _job_starters.get(job_type)
        if not starter_callback:
            logger.error(f"No job starter registered for type: {job_type}")
            return False

        # Update status to in_progress before starting
        update_simulation_job(job_id, status=TaskStatus.IN_PROGRESS.value)
        logger.info(f"Starting queued simulation job {job_id} of type {job_type}")

        try:
            # Start the job (this should spawn a thread)
            starter_callback(job_to_start)
            return True
        except Exception as e:
            # If starting fails, mark as done with error
            logger.error(f"Failed to start simulation job {job_id}: {e}")
            update_simulation_job(
                job_id,
                status=TaskStatus.DONE.value,
                results={"error": f"Failed to start job: {str(e)}"},
            )
            return False


def can_start_simulation_job(job_types: List[str], org_uuid: str) -> bool:
    """Check if there's capacity to start a new simulation job immediately.

    Checks both global limit and per-org limit.

    Args:
        job_types: List of job types to consider for counting running jobs.
        org_uuid: UUID of the org requesting the job.

    Returns:
        True if a new job can be started, False otherwise.
    """
    from db import count_running_simulation_jobs, count_running_simulation_jobs_for_org

    with _job_queue_lock:
        max_jobs = get_max_concurrent_jobs()
        running_count = count_running_simulation_jobs(job_types)
        if running_count >= max_jobs:
            return False

        max_jobs_per_org = get_max_concurrent_jobs_per_org()
        if max_jobs_per_org > 0:  # 0 means disabled
            org_running_count = count_running_simulation_jobs_for_org(
                org_uuid, job_types
            )
            if org_running_count >= max_jobs_per_org:
                return False

        return True


def normalize_metrics(metrics):
    """Convert old list-of-dicts metrics format to new dict format.

    Old format: [{"wer": 2.4}, {"string_similarity": 0.15}, {"metric_name": "ttfb", "mean": 0.1, ...}, ...]
    New format: {"wer": 2.4, "string_similarity": 0.15, "ttfb": {"mean": 0.1, ...}, ...}
    """
    if metrics is None:
        return None
    if isinstance(metrics, dict):
        return metrics
    if isinstance(metrics, list):
        result = {}
        for item in metrics:
            if isinstance(item, dict):
                if "metric_name" in item:
                    metric_name = item["metric_name"]
                    value = {k: v for k, v in item.items() if k != "metric_name"}
                    result[metric_name] = value
                else:
                    result.update(item)
        return result if result else metrics
    return metrics


def is_evaluator_metric_aggregate(value: Any) -> bool:
    """True for nested evaluator outputs in metrics.json (excludes wer scalars, ttfb, etc.)."""
    return isinstance(value, dict) and "type" in value


def ordered_evaluator_metric_keys(metrics: Optional[Dict[str, Any]]) -> List[str]:
    if not metrics or not isinstance(metrics, dict):
        return []
    return [k for k, v in metrics.items() if is_evaluator_metric_aggregate(v)]


def read_evaluators_map_from_config(output_dir: Optional[Path]) -> Dict[str, str]:
    """Read root config.json evaluators_map as {metric_key: evaluator_uuid}."""
    if not output_dir:
        return {}
    config_path = output_dir / "config.json"
    if not config_path.exists():
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except Exception as e:
        logger.warning(f"Failed to read evaluator map from {config_path}: {e}")
        return {}

    raw = config.get("evaluators_map")
    if not isinstance(raw, dict):
        return {}
    return {
        str(name): str(evaluator_id)
        for evaluator_id, name in raw.items()
        if evaluator_id and name
    }


def build_evaluator_runs_for_eval_job(
    metrics: Any,
    evaluator_id_by_metric_key: Optional[Dict[str, str]] = None,
) -> List[EvaluatorRunEntry]:
    """Pair evaluator aggregates with UUIDs from calibrate's config map."""
    metrics_dict = normalize_metrics(metrics)
    if not isinstance(metrics_dict, dict):
        return []
    keys = ordered_evaluator_metric_keys(metrics_dict)
    if not keys:
        return []
    evaluator_id_by_metric_key = evaluator_id_by_metric_key or {}
    runs: List[EvaluatorRunEntry] = []
    for mk in keys:
        eu = evaluator_id_by_metric_key.get(mk)
        if not eu:
            continue
        agg = metrics_dict.get(mk)
        if agg is None:
            continue
        runs.append(
            EvaluatorRunEntry(
                evaluator_uuid=eu,
                metric_key=mk,
                aggregate=dict(agg) if isinstance(agg, dict) else {"value": agg},
            )
        )
    return runs


# Coerced as floats. Non-evaluator columns calibrate writes as strings into
# results.csv but that are numeric by contract. Conservative list — anything
# unknown is left as a string so we don't silently drop a future text column.
_NUMERIC_ROW_KEYS = frozenset(
    {
        "wer",
        "cer",
        "sarvam_llm_wer",
        "sarvam_llm_cer",
        "sarvam_intent_score",
        "sarvam_entity_score",
        "semantic_wer",
        "audio_duration_seconds",
        "string_similarity",
        "similarity",
        "processing_time",
        "ttfb",
        "ttft",
        "latency",
        "duration",
        "audio_duration",
    }
)


def _coerce_numeric(value: Any) -> Any:
    """Return float(value) when the string parses as numeric. Otherwise unchanged."""
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return None
        try:
            f = float(s)
            return f
        except ValueError:
            return value
    return value


def coerce_evaluator_score(raw: Any, output_type: str) -> Any:
    """Coerce a raw evaluator value out of CSV/JSON into the right Python
    type per ``output_type``. Falls back to passthrough on unparseable input.

    Single source of truth shared by the API-facing post-processor
    (`post_process_provider_results`) and the annotation-eval persistence
    path (`annotation_eval_runner._row_evaluator_value`). Previously these
    had divergent implementations — annotation-eval handled stringified
    floats like ``"1.0"`` / ``"0.0"`` (which calibrate's simulation flow
    emits), the API path didn't, so binary evaluators rendered as the
    raw string instead of a bool on the FE. Unified here.

    Binary handling has to cope with the full range of representations
    calibrate emits across its three flows: bool, ``"True"``/``"False"``
    strings, ``"1"``/``"0"`` strings, ``"1.0"``/``"0.0"`` stringified
    floats, and bare numerics.

    Rating returns ``int`` when the value is whole-numbered (the common
    case — 1-5 / 1-10 scales), ``float`` when fractional, preserving
    precision for any future fractional rating scale.

    Empty strings and ``None`` collapse to ``None`` — calibrate writes
    blanks for evaluator columns on rows that failed before the judge ran,
    and we don't want those leaking out as the literal string ``""``.
    """
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip() == "":
        return None
    if output_type == "binary":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return bool(raw)
        s = str(raw).strip().lower()
        if s in ("true", "yes", "pass", "passed"):
            return True
        if s in ("false", "no", "fail", "failed"):
            return False
        # Numeric strings — covers "1", "0", "1.0", "0.0", "1.00", etc.
        try:
            return bool(float(s))
        except (TypeError, ValueError):
            return raw
    if output_type == "rating":
        try:
            f = float(raw)
        except (TypeError, ValueError):
            return raw
        return int(f) if f.is_integer() else f
    return raw


def _row_value_looks_like_error(raw_value: Any, reasoning: Any) -> bool:
    """Heuristic: did calibrate write an error marker instead of a real judgement?
    Patterns observed: literal string "ERROR" in the value cell, or empty value
    with reasoning starting with 'Error' / 'Exception'."""
    if isinstance(raw_value, str) and raw_value.strip().lower() in {"error", "err"}:
        return True
    if (raw_value is None or raw_value == "") and isinstance(reasoning, str):
        head = reasoning.strip().lower()[:20]
        if head.startswith("error") or head.startswith("exception"):
            return True
    return False


def presign_tts_provider_results_audio(
    provider_results: List[Dict[str, Any]],
    status: str,
) -> List[Dict[str, Any]]:
    """For DONE/FAILED TTS jobs, presign each result row's audio and expose its
    raw S3 key. Mutates rows in place and returns the same list.

    ``audio_path`` becomes a presigned download URL; ``audio_s3_path`` carries
    the raw stored key/URI so clients can copy it into a TTS annotation item
    (which stores the key, not a signed URL). Rows already holding an http URL
    are left untouched; s3:// URIs get the key exposed but are not re-signed.
    """
    if status not in (TaskStatus.DONE.value, TaskStatus.FAILED.value):
        return provider_results

    for provider_result in provider_results:
        for result_row in provider_result.get("results") or []:
            audio_s3_key = result_row.get("audio_path")
            if not audio_s3_key or audio_s3_key.startswith("http"):
                continue
            result_row["audio_s3_path"] = audio_s3_key
            if audio_s3_key.startswith("s3://"):
                continue
            presigned_url = generate_presigned_download_url(audio_s3_key)
            if presigned_url:
                result_row["audio_path"] = presigned_url

    return provider_results


def post_process_provider_results(
    provider_results: Optional[List[Dict[str, Any]]],
    evaluator_snapshots: Optional[List[Dict[str, Any]]] = None,
    evaluator_id_by_metric_key: Optional[Dict[str, str]] = None,
) -> None:
    """Single canonical post-processor for STT/TTS provider_results before they
    leave the API. Idempotent — safe to call on already-shaped data.

    Mutations performed in place:

    1. ``evaluator_runs`` populated per-provider as soon as that provider's
       ``metrics.json`` is on disk (the in-progress path historically only
       set this once the *whole* run finished). Built from
       ``ordered_evaluator_metric_keys`` + the metric_key→uuid map.
    2. Each ``evaluator_runs`` entry gets ``evaluator_version_id`` and
       ``output_type`` filled from the job-time evaluator snapshot, so the
       FE can render rubric-aware widgets without a second DB roundtrip.
    3. Per-row outputs are namespaced under ``row["evaluator_outputs"][uuid]``
       (``{value, reasoning, version_id, output_type, error?}``) by lifting
       the flat ``<column_name>`` / ``<column_name>_reasoning`` keys.
       Legacy flat keys are KEPT for one deprecation window — clients that
       have migrated read from ``evaluator_outputs`` only.

       The lift is driven by ``evaluator_id_by_metric_key`` (calibrate's
       authoritative ``config.json/evaluators_map``) when present — that's
       the only string we *know* identifies an evaluator output column.
       Falls back to the snapshot's display name when the map is missing
       (in-progress jobs whose config.json hasn't landed, or pre-migration
       legacy data). The fallback path is vulnerable to collisions with
       built-in row columns (``id``, ``gt``, ``pred``, ``wer``, ...) and
       with duplicate evaluator names, so it's a back-compat path only.
    4. Values are typed: binary → ``bool``, rating → numeric. Known numeric
       row columns (wer/cer/string_similarity/processing_time/etc.) are
       parsed from string to ``float`` here too.
    5. Per-row judge failures (calibrate wrote ``"ERROR"`` instead of a real
       value, or left it blank with an ``"Error: ..."`` reasoning) surface
       as ``evaluator_outputs[uuid].error = True`` with the original message
       preserved in ``.reasoning``.
    """
    if not provider_results:
        return

    snapshot_by_uuid: Dict[str, Dict[str, Any]] = {}
    snapshot_by_name: Dict[str, Dict[str, Any]] = {}
    for snap in evaluator_snapshots or []:
        if not isinstance(snap, dict):
            continue
        uid = snap.get("uuid") or snap.get("evaluator_id")
        if uid:
            snapshot_by_uuid[str(uid)] = snap
        nm = snap.get("name")
        if nm:
            # Calibrate writes columns under the *rendered* display name. Index
            # by name so we can recover the UUID when lifting flat row keys.
            snapshot_by_name[str(nm)] = snap

    evaluator_id_by_metric_key = evaluator_id_by_metric_key or {}

    for pr in provider_results:
        # ---------- Step 1 + 5: evaluator_runs from metrics.json ----------
        runs = pr.get("evaluator_runs")
        metrics = pr.get("metrics")
        if not runs and metrics is not None and evaluator_id_by_metric_key:
            try:
                built = build_evaluator_runs_for_eval_job(
                    metrics, evaluator_id_by_metric_key
                )
                runs = [r.model_dump() for r in built] if built else None
                if runs:
                    pr["evaluator_runs"] = runs
            except Exception as e:
                logger.warning(f"post_process: failed to build evaluator_runs: {e}")

        # Backfill evaluator_version_id / output_type onto each run entry from
        # the snapshot — the metric-key map gives us UUIDs but not types.
        for run in pr.get("evaluator_runs") or []:
            if not isinstance(run, dict):
                continue
            uid = run.get("evaluator_uuid")
            snap = snapshot_by_uuid.get(uid) if uid else None
            if snap:
                # `setdefault` won't overwrite an existing-but-None value
                # (the Pydantic model dumps these as None when unset), so
                # explicitly fill any None slot from the snapshot.
                if run.get("evaluator_version_id") is None:
                    run["evaluator_version_id"] = snap.get("evaluator_version_id")
                if run.get("output_type") is None:
                    run["output_type"] = snap.get("output_type")
                if run.get("name") is None:
                    run["name"] = snap.get("name")

        # ---------- Steps 3 + 4 + bonus: per-row evaluator_outputs ----------
        rows = pr.get("results") or []
        if not rows:
            continue

        # Build the {column_name -> snapshot_dict} pairs we'll lift each row
        # against. Prefer the calibrate-authoritative `evaluators_map` when
        # available — it's the only string we *know* identifies an evaluator
        # output column rather than a built-in row column. Fall back to the
        # snapshot's display name when the map is missing (in-progress reads
        # before config.json lands, or legacy pre-map data); that fallback
        # is vulnerable to reserved-column / duplicate-name collisions, so
        # it's accepted only when there's no better option.
        if evaluator_id_by_metric_key:
            lift_pairs = [
                (col_name, snapshot_by_uuid.get(uid))
                for col_name, uid in evaluator_id_by_metric_key.items()
            ]
        else:
            lift_pairs = list(snapshot_by_name.items())

        for row in rows:
            if not isinstance(row, dict):
                continue

            # Row-level failure signal from calibrate (status="success"|"failed",
            # error=<exception type+message>|""). CSV gives empty string for
            # both fields on missing — normalize empty to None so the FE can
            # just truthy-check.
            row_status = row.get("status")
            if isinstance(row_status, str) and row_status.strip() == "":
                row["status"] = None
                row_status = None
            row_error = row.get("error")
            if isinstance(row_error, str) and row_error.strip() == "":
                row["error"] = None
                row_error = None
            row_failed = isinstance(row_status, str) and row_status.lower() == "failed"

            outputs = row.get("evaluator_outputs")
            if not isinstance(outputs, dict):
                outputs = {}

            for column_name, snap in lift_pairs:
                if not snap:
                    continue
                uid = snap.get("uuid") or snap.get("evaluator_id")
                if not uid:
                    continue
                # Calibrate column names: "<column>" carries the value,
                # "<column>_reasoning" carries the judge's free-text rationale.
                if column_name not in row and f"{column_name}_reasoning" not in row:
                    continue
                raw_value = row.get(column_name)
                reasoning = row.get(f"{column_name}_reasoning")
                if isinstance(reasoning, str) and reasoning.strip() == "":
                    reasoning = None
                # When the whole row failed before the judge ran, calibrate
                # leaves the value + reasoning blank. Treat as errored and
                # surface the row-level error message so the FE has
                # something meaningful to render in the evaluator cell.
                is_err = (
                    row_failed and raw_value in (None, "")
                ) or _row_value_looks_like_error(raw_value, reasoning)

                if is_err:
                    typed_value: Any = None
                else:
                    output_type = (snap.get("output_type") or "").lower()
                    if output_type in ("binary", "rating"):
                        typed_value = coerce_evaluator_score(raw_value, output_type)
                    else:
                        # Unknown/unspecified — leave as-is so we don't lossy-
                        # convert future evaluator types we haven't met.
                        typed_value = raw_value

                entry: Dict[str, Any] = {
                    "value": typed_value,
                    "reasoning": (
                        reasoning if reasoning is not None
                        else (row_error if (is_err and row_failed) else None)
                    ),
                    "evaluator_version_id": snap.get("evaluator_version_id"),
                    "output_type": snap.get("output_type"),
                    # `name` is the human-facing display name from the
                    # snapshot, not the calibrate column key — they're
                    # equal in practice but we surface the snapshot's
                    # name so the FE shows what the user sees in the
                    # evaluator list, not calibrate's internal key.
                    "name": snap.get("name") or column_name,
                }
                if is_err:
                    entry["error"] = True
                outputs[uid] = entry

            if outputs:
                row["evaluator_outputs"] = outputs

            # Coerce known numeric row columns (wer/cer/...) from string→float
            # so the FE doesn't need parallel coercion paths.
            for key in list(row.keys()):
                if key in _NUMERIC_ROW_KEYS:
                    row[key] = _coerce_numeric(row[key])


def load_evaluator_metric_key_map(details: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Read the calibrate-side ``{metric_key: evaluator_uuid}`` map from a
    job's on-disk ``output_dir/config.json``. Returns ``{}`` if the dir is
    missing or the read fails — both are normal mid-flight states (job
    queued, output_dir already cleaned up, etc.) and should not throw.

    Extracted to share between STT and TTS GET handlers, which both need
    this map to drive ``post_process_provider_results`` mid-flight.
    """
    if not details:
        return {}
    output_dir_str = details.get("output_dir")
    if not output_dir_str:
        return {}
    try:
        candidate = Path(output_dir_str)
        if not candidate.exists():
            return {}
        return read_evaluators_map_from_config(candidate)
    except Exception:
        return {}


def compute_share_token_toggle(
    job: Optional[Dict[str, Any]],
    is_public: bool,
    *,
    token_field: str = "share_token",
    token_factory: Optional[Any] = None,
) -> tuple:
    """Shared logic for every visibility-toggle PATCH endpoint.

    Returns ``(token_to_persist, token_to_return)``:

    * ``token_to_persist`` keeps any existing token across off→on→off
      cycles so a previously-distributed share URL keeps working when
      sharing is re-enabled. (Codex P2 caught the bug where 3/4
      handlers were NULLing the token on disable.) Lookup queries
      already filter on ``is_public = 1``, so a stored-but-disabled
      token cannot resolve.
    * ``token_to_return`` is suppressed (None) when sharing is off so
      the FE never displays a share URL while the link is dead.

    ``token_factory`` defaults to ``str(uuid.uuid4())`` for parity with
    the historical STT/TTS/annotation-eval shapes. Pass
    ``secrets.token_urlsafe(24)`` for the labelling-job ``view_token``.
    """
    if token_factory is None:
        import uuid as _uuid

        token_factory = lambda: str(_uuid.uuid4())

    existing = (job or {}).get(token_field)
    if is_public:
        token_to_persist = existing or token_factory()
    else:
        token_to_persist = existing
    return token_to_persist, (token_to_persist if is_public else None)


def enrich_evaluator_runs_with_current_names(
    provider_results: Optional[List[Any]],
    evaluator_snapshots: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Mutates each provider result dict in place and refreshes evaluator run metadata."""
    if not provider_results:
        return
    from db import get_evaluator

    snapshot_by_uuid = {
        s["uuid"]: s
        for s in (evaluator_snapshots or [])
        if isinstance(s, dict) and s.get("uuid")
    }

    for pr in provider_results:
        runs_raw = pr.get("evaluator_runs")
        if not runs_raw:
            continue
        for run in runs_raw:
            if not isinstance(run, dict):
                continue
            uid = run.get("evaluator_uuid")
            row = get_evaluator(uid) if uid else None
            snapshot = snapshot_by_uuid.get(uid) if uid else None
            run["name"] = (
                (row.get("name") if row else None)
                or (snapshot.get("name") if snapshot else None)
                or run.get("metric_key")
                or ""
            )
            run["description"] = row.get("description") if row else None


def read_leaderboard_xlsx(leaderboard_dir: Path) -> Optional[List[dict]]:
    """Read the leaderboard summary from the xlsx file in leaderboard directory.

    Looks for any .xlsx file in the directory (commonly stt_leaderboard.xlsx or tts_leaderboard.xlsx).
    """
    if not leaderboard_dir.exists():
        logger.warning(f"Leaderboard directory does not exist: {leaderboard_dir}")
        return None

    xlsx_files = list(leaderboard_dir.glob("*.xlsx"))
    if not xlsx_files:
        logger.warning(
            f"No xlsx files found in leaderboard directory: {leaderboard_dir}"
        )
        all_files = list(leaderboard_dir.iterdir())
        logger.info(f"Files in leaderboard directory: {[f.name for f in all_files]}")
        return None

    xlsx_file = xlsx_files[0]
    logger.info(f"Reading leaderboard from: {xlsx_file}")

    try:
        wb = openpyxl.load_workbook(str(xlsx_file), data_only=True)
        logger.info(f"Workbook sheets: {wb.sheetnames}")

        if "summary" not in wb.sheetnames:
            logger.warning(
                f"'summary' sheet not found in {xlsx_file.name}, sheets: {wb.sheetnames}"
            )
            return None

        ws = wb["summary"]
        headers = [cell.value for cell in ws[1] if cell.value is not None]
        logger.info(f"Leaderboard headers: {headers}")

        leaderboard_summary = []
        for row in ws.iter_rows(min_row=2, values_only=False):
            if any(cell.value is not None for cell in row):
                row_dict = {}
                for idx, cell in enumerate(row):
                    if idx < len(headers):
                        row_dict[headers[idx]] = cell.value
                if any(v is not None for v in row_dict.values()):
                    leaderboard_summary.append(row_dict)

        logger.info(f"Read {len(leaderboard_summary)} rows from leaderboard")
        return leaderboard_summary
    except Exception as e:
        logger.warning(f"Failed to read leaderboard xlsx: {e}")
        return None


def utc_now() -> str:
    """UTC in the text form SQLite writes for CURRENT_TIMESTAMP."""
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


KNOWLEDGE_BASE_CONFIG_KEY = "knowledge_base"
KNOWLEDGE_BASE_MAX_CHARS = 5000


def knowledge_base_text(config: Optional[Dict[str, Any]]) -> str:
    knowledge_base = (config or {}).get(KNOWLEDGE_BASE_CONFIG_KEY)
    if not isinstance(knowledge_base, dict):
        return ""
    text = knowledge_base.get("text")
    return text.strip() if isinstance(text, str) else ""


def agent_system_prompt(config: Optional[Dict[str, Any]]) -> Any:
    """The system prompt a built agent's model reads: its own prompt, followed by
    its knowledge base when it has one."""
    prompt = (config or {}).get("system_prompt", "")
    knowledge_base = knowledge_base_text(config)
    if not knowledge_base:
        return prompt
    section = (
        "# Knowledge base\n\n"
        "Use the information below to answer the user's questions.\n\n"
        f"{knowledge_base}"
    )
    return f"{prompt}\n\n{section}" if prompt else section


TRACES_CONFIG_KEY = "traces"
TRACE_SCORING_CONFIG_KEY = "scoring"


_UNSET = object()


def trace_scoring_setting(config: Optional[Dict[str, Any]]) -> Any:
    """What the agent's config says about scoring, or `_UNSET` when it says
    nothing.

    `traces.scoring` is meant to be an object carrying `enabled`, but a client
    writing `{"traces": {"scoring": false}}` plainly means off, and reading
    that as "nothing was said" would keep charging them for judges. So a value
    that is not an object is taken as the answer itself.
    """
    traces = (config or {}).get(TRACES_CONFIG_KEY, _UNSET)
    if traces is _UNSET:
        return _UNSET
    if not isinstance(traces, dict):
        return traces
    scoring = traces.get(TRACE_SCORING_CONFIG_KEY, _UNSET)
    if scoring is _UNSET or not isinstance(scoring, dict):
        return scoring
    return scoring.get("enabled", True)


def trace_scoring_settings(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The stored `traces.scoring` value when the config says anything about
    scoring, normalised to an object so a caller can carry it forward."""
    setting = trace_scoring_setting(config)
    if setting is _UNSET:
        return None
    return setting if isinstance(setting, dict) else {"enabled": setting}


def trace_scoring_enabled(agent: Dict[str, Any]) -> bool:
    """Whether new traces for this agent are scored. On unless turned off, so an
    agent whose config never mentions it still scores."""
    enabled = trace_scoring_setting(agent.get("config"))
    if enabled is _UNSET:
        return True
    # A client can put anything in config, and a value that reads as off must
    # turn scoring off rather than keep paying for judges.
    if isinstance(enabled, str):
        return enabled.strip().lower() not in ("false", "0", "no", "off", "")
    return bool(enabled)
