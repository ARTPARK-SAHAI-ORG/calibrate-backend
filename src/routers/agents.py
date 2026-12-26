import copy
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Annotated, Optional, List, Dict, Any, Literal
from fastapi import APIRouter, HTTPException, Depends, Path, Body
from pagination import (
    OptionalPaginationParams,
    PaginatedResponse,
    count_and_page,
    make_search_params,
    page_envelope,
)

_AgentSearch = make_search_params(searchable=["name"])
_AgentEvaluatorSearch = make_search_params(searchable=["name"])
from pydantic import AfterValidator, BaseModel, Field
from calibrate_agent.connections import TextAgentConnection

from utils import (
    default_agent_llm_model,
    compute_share_token_toggle,
    public_url_error,
    env_bool,
    with_calibrate_eval_header,
    env_int,
    env_str,
    AGENT_TYPE_DESCRIPTION,
    AGENT_INTERACTION_TYPE_DESCRIPTION,
    EvaluatorUuid,
    TRACES_CONFIG_KEY,
    TRACE_SCORING_CONFIG_KEY,
    KNOWLEDGE_BASE_CONFIG_KEY,
    KNOWLEDGE_BASE_MAX_CHARS,
    trace_scoring_enabled,
    trace_scoring_settings,
)
from shared_enums import AgentInteractionType, DEFAULT_AGENT_INTERACTION_TYPE

from db import (
    TALK_TO_AGENT_KEY,
    create_agent,
    ensure_name_unique,
    get_agent,
    get_all_agents,
    update_agent,
    delete_agent,
    bulk_delete_agents,
    get_tools_for_agent,
    add_tool_to_agent,
    get_evaluators_for_agent,
    add_evaluator_to_agent,
    remove_evaluator_from_agent,
    bulk_remove_evaluators_from_agent,
    resolve_live_evaluators,
    set_agent_chat_link,
    count_chat_replies_today,
    set_agent_evaluator_trace_variables,
    get_trace,
)
from trace_scoring import (
    IneligibleReason,
    fixed_value_problem,
    is_trace_variable_source,
    resolve_trace_scoring,
    trace_variable_value,
)
from auth_utils import get_current_org, get_org_jwt_or_api_key, OrgContext
from org_scope import ensure_owned_agent, ensure_owned_evaluator

# Evaluators router imports no routers, so this edge (agents -> evaluators) is
# acyclic and safe at module load — needed because the list endpoint's
# `response_model` references `AgentEvaluatorResponse` and it shares that router's
# page-shaping helper.
from routers.evaluators import AgentEvaluatorResponse, build_evaluator_page
# Traces imports only org_limits and tests, neither of which imports a router.
from routers.traces import (
    _last_user_content,
    _preview,
    agent_evaluator_sources,
    unfillable_evaluator_problem,
    traces_or_404,
)
from routers.org_limits import (
    daily_message_limit,
    effective_max_chat_replies_per_day,
    ensure_daily_message_limit_allowed,
)

logger = logging.getLogger(__name__)

# An `llm` judge scores a reply inside a conversation and a `conversation` judge
# the whole exchange, so neither has anything to read on a `general` agent. An
# `llm-general` judge scores a standalone input/output pair, which a
# `conversation` agent never produces. A `tool-call` judge suits both.
_EVALUATOR_AGENT_INTERACTION_TYPE = {
    "llm": "conversation",
    "conversation": "conversation",
    "llm-general": "general",
}

BLOCKED_HEADERS = frozenset(
    {
        "host",
        "transfer-encoding",
        "content-length",
        "connection",
        "upgrade",
        "te",
        "trailer",
        "keep-alive",
        "proxy-authorization",
        "proxy-authenticate",
        "proxy-connection",
    }
)


def _validate_agent_url(url: str) -> None:
    """Raise HTTPException if url is not a valid public HTTP(S) endpoint."""
    error = public_url_error(url)
    if error:
        raise HTTPException(status_code=400, detail=f"agent_url {error}")


def _sanitize_headers(headers: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """Remove hop-by-hop and security-sensitive headers."""
    if not headers:
        return headers
    return {k: v for k, v in headers.items() if k.lower() not in BLOCKED_HEADERS}


async def _verify_agent_connection(
    agent_url: str,
    agent_headers: Optional[Dict[str, str]] = None,
    model: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    default_inputs: Optional[Dict[str, Any]] = None,
    inputs: Optional[Dict[str, Any]] = None,
    interaction_type: str = DEFAULT_AGENT_INTERACTION_TYPE,
) -> Dict[str, Any]:
    """Verify agent connection using calibrate's TextAgentConnection.

    `interaction_type` picks the request body the probe sends, so verification
    exercises the same shape a run will: the exchange so far as `messages`, or
    only the latest user text as `input` for a `general` agent.
    """
    _validate_agent_url(agent_url)
    safe_headers = _sanitize_headers(with_calibrate_eval_header(agent_headers))
    agent = TextAgentConnection(
        url=agent_url,
        headers=safe_headers,
        default_inputs=default_inputs,
        type=interaction_type,
    )

    try:
        kwargs = {}
        if model:
            kwargs["model"] = model
        if messages:
            kwargs["messages"] = messages
        if inputs:
            kwargs["inputs"] = inputs
        result = await agent.verify(**kwargs)
    except Exception as e:
        logger.exception(
            "Agent connection verification failed unexpectedly: %s", str(e)
        )
        return {
            "success": False,
            "error": f"Unexpected error: {str(e)}",
            "sample_response": None,
        }

    sample_output = result.get("sample_output")

    if result["ok"]:
        return {
            "success": True,
            "error": None,
            "sample_response": sample_output,
        }

    return {
        "success": False,
        "error": result.get("error", "Verification failed"),
        "sample_response": sample_output,
    }


router = APIRouter(prefix="/agents", tags=["agents"])


def _default_agent_config() -> Dict[str, Any]:
    """Build the default config block for a freshly-created `type=agent`.

    Each field is overridable via env var so tenants can pin different
    defaults without a code change. The env helpers in utils.py treat
    empty strings as unset, so compose's `${VAR:-}` passthrough and the
    `VAR=` placeholders in .env.example both fall through to the
    hardcoded values below.
    """
    return {
        "system_prompt": env_str(
            "DEFAULT_AGENT_SYSTEM_PROMPT", "You are a helpful assistant."
        ),
        "llm": {
            "model": default_agent_llm_model(),
        },
        "stt": {
            "provider": env_str("DEFAULT_AGENT_STT_PROVIDER", "google"),
        },
        "tts": {
            "provider": env_str("DEFAULT_AGENT_TTS_PROVIDER", "google"),
        },
        "settings": {
            # Match the simulation runtime fallback (True) so a freshly-created
            # agent and a legacy agent missing this key behave identically when
            # the env var is unset. Override via DEFAULT_AGENT_SPEAKS_FIRST.
            "agent_speaks_first": env_bool("DEFAULT_AGENT_SPEAKS_FIRST", True),
            "max_assistant_turns": env_int("DEFAULT_AGENT_MAX_TURNS", 50),
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a copy of `base`. Caller wins per key.

    Dict-vs-dict at the same key recurses. Anything else (scalar, list, None)
    in `override` replaces the corresponding `base` value entirely.
    """
    result = copy.deepcopy(base)
    for key, ov_value in override.items():
        base_value = result.get(key)
        if isinstance(base_value, dict) and isinstance(ov_value, dict):
            result[key] = _deep_merge(base_value, ov_value)
        else:
            result[key] = copy.deepcopy(ov_value)
    return result


_VERIFICATION_CONFIG_KEYS = (
    "connection_verified",
    "connection_verified_at",
    "connection_verified_error",
    "benchmark_models_verified",
)


def _strip_verification_fields(
    config: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Remove server-owned verification flags from a caller-supplied config dict.

    Only `POST /agents/{uuid}/verify-connection` may set these — it's the sole
    place that runs `_validate_agent_url`'s SSRF guard before contacting
    `agent_url`. An API-key client self-attesting `connection_verified=true`
    would skip that check entirely and let the job runner hit an arbitrary
    URL, so API-key writes always have these keys stripped regardless of
    whether they arrive via the dedicated fields or smuggled inside `config`.
    """
    if not config:
        return config
    for key in _VERIFICATION_CONFIG_KEYS:
        config.pop(key, None)
    return config


# Full agent-config schema, shared by create + update so it renders identically.
# Free-form on purpose (see the type-decision note): the shape is a discriminated
# union by `type` plus open extension keys, so it's documented, not enforced.
_AGENT_CONFIG_DESCRIPTION = """Agent behavioral config. The keys depend on `type`.

**`type=agent`**, built inside Calibrate:
- `system_prompt`: the agent's instructions
- `llm.model`: `provider/model`, e.g. `openai/gpt-4.1` or `google/gemini-3.5-flash-lite`
- `stt.provider`: `deepgram`, `openai`, `cartesia`, `elevenlabs`, `google`, `sarvam`, or `smallest`
- `tts.provider`: `cartesia`, `openai`, `google`, `elevenlabs`, `sarvam`, or `smallest`
- `settings.agent_speaks_first`, `settings.max_assistant_turns`
- `system_tools.end_call`: let the agent end the call
- `data_extraction_fields`: `[{name, type, description, required}]`
- `knowledge_base.text`: information the agent reads before every reply, added after `system_prompt`. At most {knowledge_base_max_chars} characters

```json
{
  "system_prompt": "You are a helpful support agent.",
  "llm": {"model": "openai/gpt-4.1"},
  "stt": {"provider": "deepgram"},
  "tts": {"provider": "elevenlabs"},
  "settings": {"agent_speaks_first": true, "max_assistant_turns": 50}
}
```

**`type=connection`**, your own HTTP endpoint:
- `agent_url`: public HTTP(S) endpoint your agent is called at
- `agent_headers`: headers sent on each request, e.g. auth
- `benchmark_provider`: `openrouter` by default. Other values: `openai`, `google`, `anthropic`, `meta-llama`, `mistralai`, `deepseek`, `x-ai`, `cohere`, `qwen`, or `ai21`

```json
{
  "agent_url": "https://api.example.com/agent",
  "agent_headers": {"Authorization": "Bearer <token>"},
  "benchmark_provider": "openrouter"
}
```

**Either type**:
- `traces.scoring.enabled`: whether the traces you send for this agent are scored by its linked evaluators. On unless you set it to `false`. Turning it back on needs at least one linked evaluator that can score traces

```json
{"traces": {"scoring": {"enabled": false}}}
```

- `talk_to_agent.messages_per_day`: how many replies the agent's chat link may give in a day, counted from midnight UTC. From 1 up to `max_chat_replies_per_day` from `GET /org-limits/me`. Omit to use the workspace's `talk_to_agent.default_messages_per_day`

```json
{"talk_to_agent": {"messages_per_day": 50}}
```

Every request Calibrate makes to your endpoint carries the header
`X-Calibrate-Eval: 1`. Read it to tell a test run from a real user, for example
to tag the trace you send back or to skip sending one.""".replace(
    "{knowledge_base_max_chars}", f"{KNOWLEDGE_BASE_MAX_CHARS:,}"
)


class AgentCreate(BaseModel):
    name: str = Field(description="Agent name, unique within the workspace")
    type: Literal["agent", "connection"] = Field(
        "agent",
        description=AGENT_TYPE_DESCRIPTION,
    )
    interaction_type: AgentInteractionType = Field(
        "conversation", description=AGENT_INTERACTION_TYPE_DESCRIPTION
    )
    config: Optional[Dict[str, Any]] = Field(
        None,
        description=_AGENT_CONFIG_DESCRIPTION
        + "\n\nFor `type=agent`, omitted keys inherit managed defaults. Omit `config` entirely to use all defaults. For `type=connection`, `config` is stored as-is and must contain `agent_url`",
    )


# Named request-body examples for `POST /agents`. Rendered as a switchable
# dropdown in the API reference (and as per-variant snippets in the generated
# SDK/CLI docs) so a reader can toggle between building an agent inside Calibrate
# and connecting their own HTTP endpoint. The Calibrate example's config is built
# from `_default_agent_config()` itself, so it always shows the exact managed
# defaults a caller gets — it can't drift out of sync.
_CREATE_AGENT_EXAMPLES = {
    "agent_within_calibrate": {
        "summary": "Agent within Calibrate",
        "description": (
            "Build a voice/chat agent inside Calibrate. This config is the managed "
            "defaults spelled out. Override only the keys you want to change; "
            "omitted keys still inherit the defaults."
        ),
        "value": {
            "name": "Support Agent",
            "type": "agent",
            "config": _default_agent_config(),
        },
    },
    "openai_compatible_connection": {
        "summary": "Connect OpenAI-compatible agent",
        "description": (
            "Connect your own agent over an OpenAI-compatible HTTP endpoint. "
            "`config.agent_url` is required; `agent_headers` carries the auth "
            "token the endpoint expects."
        ),
        "value": {
            "name": "My Hosted Agent",
            "type": "connection",
            "config": {
                "agent_url": "https://api.example.com/v1/chat/completions",
                "agent_headers": {"Authorization": "Bearer <token>"},
                "benchmark_provider": "openrouter",
            },
        },
    },
}


def _curl_code_samples(examples: Dict[str, Any], path: str) -> List[Dict[str, str]]:
    """Render each named request example as a copy-ready cURL snippet.

    Mintlify's code-sample panel is otherwise schema-generated and collapses to
    the required fields only (just `name` here, since `type` defaults and
    `config` is optional), so the copyable body never shows the real `config`
    shape. `x-codeSamples` overrides that panel with these verbatim snippets.
    Built FROM `examples` so the sample bodies can't drift from the request-body
    dropdown — one source of truth.
    """
    base_url = env_str("PUBLIC_API_BASE_URL", "http://localhost:8000").rstrip("/")
    return [
        {
            "lang": "curl",
            "label": ex["summary"],
            "source": (
                "curl --request POST \\\n"
                f"  --url {base_url}{path} \\\n"
                "  --header 'Content-Type: application/json' \\\n"
                "  --header 'X-API-Key: <api-key>' \\\n"
                f"  --data '{json.dumps(ex['value'], indent=2)}'"
            ),
        }
        for ex in examples.values()
    ]


class AgentUpdate(BaseModel):
    name: Optional[str] = Field(
        None, description="New agent name. Omit to leave the name unchanged"
    )
    config: Optional[Dict[str, Any]] = Field(
        None,
        description=_AGENT_CONFIG_DESCRIPTION
        + "\n\nReplaces the stored config. Omit to leave unchanged"
        + "\n\nFor `type=connection`, changing `agent_url` or `agent_headers` resets the connection and benchmark verification flags",
    )
    connection_verified: Optional[bool] = Field(
        None,
        description="Set the connection verification flag for a `type=connection` agent. Omit to leave it untouched",
    )
    benchmark_models_verified: Optional[Dict[str, Any]] = Field(
        None,
        description="Set the benchmark verification map, keyed by model, for a `type=connection` agent. Omit to leave it untouched",
        examples=[{"openai/gpt-4.1": {"verified": True, "verified_at": "2026-01-01T00:00:00Z", "error": None}}],
    )


class AgentResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the agent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    name: str = Field(description="Name of the agent")
    type: Literal["agent", "connection"] = Field(description=AGENT_TYPE_DESCRIPTION)
    interaction_type: AgentInteractionType = Field(
        description=AGENT_INTERACTION_TYPE_DESCRIPTION
    )
    config: Optional[Dict[str, Any]] = Field(None, description="Agent configuration")
    created_at: str = Field(description="When the agent was created (ISO 8601 UTC)")
    updated_at: str = Field(
        description="When the agent was last updated (ISO 8601 UTC)"
    )


class AgentSummary(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the agent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    name: str = Field(description="Name of the agent")
    type: Literal["agent", "connection"] = Field(description=AGENT_TYPE_DESCRIPTION)
    interaction_type: AgentInteractionType = Field(
        description=AGENT_INTERACTION_TYPE_DESCRIPTION
    )
    created_at: str = Field(description="When the agent was created (ISO 8601 UTC)")
    updated_at: str = Field(
        description="When the agent was last updated (ISO 8601 UTC)"
    )
    connection_verified: Optional[bool] = Field(
        None,
        description="Whether the agent's connection has been verified, for a `type=connection` agent",
    )
    has_default_inputs: bool = Field(
        description="Whether the agent has custom request fields configured",
    )


def to_agent_summary(agent: Dict[str, Any]) -> AgentSummary:
    """Project an agent row to the trimmed list shape, lifting
    `config.connection_verified` and a `config.default_inputs` presence flag to
    top-level fields.

    Every list endpoint that returns agents goes through this — the full row's
    `config` carries `agent_headers`, the caller's auth token for their own
    agent, which belongs on the detail route only.
    """
    config = agent.get("config") or {}
    verified = config.get("connection_verified")
    return AgentSummary(
        uuid=agent["uuid"],
        name=agent["name"],
        type=agent["type"],
        interaction_type=agent.get("interaction_type") or DEFAULT_AGENT_INTERACTION_TYPE,
        created_at=agent["created_at"],
        updated_at=agent["updated_at"],
        connection_verified=None if verified is None else bool(verified),
        has_default_inputs=bool(config.get("default_inputs")),
    )


class AgentCreateResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the newly created agent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    message: str = Field(description="Confirmation message")


class AgentDuplicateRequest(BaseModel):
    name: str = Field(
        description="Name for the duplicated agent, unique within the workspace"
    )
    interaction_type: Optional[Literal["conversation", "general"]] = Field(
        None,
        description=AGENT_INTERACTION_TYPE_DESCRIPTION
        + "\n\nOmit to keep what the original agent expects",
    )


class AgentDuplicateResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the newly created duplicate agent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    message: str = Field(description="Confirmation message")


class TraceScoringEligibleEvaluator(BaseModel):
    evaluator_uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the evaluator",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    evaluator_version_id: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the live version that would score traces",
        examples=["6ba7b811-9dad-11d1-80b4-00c04fd430c8"],
    )
    name: str = Field(description="Name of the evaluator")


class TraceScoringIneligibleEvaluator(BaseModel):
    evaluator_uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the evaluator",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    name: str = Field(description="Name of the evaluator")
    reason: IneligibleReason = Field(
        description=(
            "Why this evaluator cannot score traces for this agent:\n\n"
            f"- `{IneligibleReason.WRONG_TYPE.value}`: its type does not match the agent's interaction type\n"
            f"- `{IneligibleReason.NO_LIVE_VERSION.value}`: it has no live version to run\n"
            f"- `{IneligibleReason.DECLARES_VARIABLES.value}`: it has a variable in its live version with no trace value chosen"
        )
    )


class TraceScoringEligibilityResponse(BaseModel):
    eligible: List[TraceScoringEligibleEvaluator] = Field(
        description="Linked evaluators that can score this agent's traces"
    )
    ineligible: List[TraceScoringIneligibleEvaluator] = Field(
        description="Linked evaluators that cannot score this agent's traces, each with the reason"
    )


def _resolve_agent_scoring(agent: Dict[str, Any]):
    return resolve_trace_scoring(
        agent.get("interaction_type"),
        resolve_live_evaluators(agent["uuid"]),
    )


def _eligibility_response(resolution) -> TraceScoringEligibilityResponse:
    return TraceScoringEligibilityResponse(
        eligible=[
            TraceScoringEligibleEvaluator(
                evaluator_uuid=item.evaluator_uuid,
                evaluator_version_id=item.evaluator_version_id,
                name=item.name,
            )
            for item in resolution.eligible
        ],
        ineligible=[
            TraceScoringIneligibleEvaluator(
                evaluator_uuid=item.evaluator_uuid,
                name=item.name,
                reason=item.reason,
            )
            for item in resolution.ineligible
        ],
    )


def _enable_trace_scoring_rejected(resolution) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "error": "There are no eligible evaluators configured for this agent",
            "ineligible": [asdict(item) for item in resolution.ineligible],
        },
    )


class EvaluatorLinkRequest(BaseModel):
    evaluator_ids: List[EvaluatorUuid] = Field(
        description="The evaluators to link to the agent. Ones that are already linked are skipped. Each must be one you created or a built-in default",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )


class EvaluatorLinkResponse(BaseModel):
    message: str = Field(
        description="Confirmation that the evaluators were linked",
        examples=["Evaluators linked to agent"],
    )
    linked: List[str] = Field(
        description="Evaluator IDs newly linked by this request"
    )
    already_linked: List[str] = Field(
        description="Evaluator IDs skipped because they were already linked"
    )


class EvaluatorBulkUnlinkRequest(BaseModel):
    evaluator_ids: List[EvaluatorUuid] = Field(
        description="The evaluators to unlink from the agent. Ones that are not linked are skipped",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )


class EvaluatorBulkUnlinkResponse(BaseModel):
    removed_count: int = Field(
        description="Number of evaluators unlinked. Ones that were not linked are excluded"
    )
    message: str = Field(
        description="Confirmation that the evaluators were unlinked",
        examples=["Removed 2 evaluator(s) from agent"],
    )


def _sources_are_trace_parts(value: Dict[str, str]) -> Dict[str, str]:
    for name, source in value.items():
        if problem := fixed_value_problem(source):
            raise ValueError(f"The fixed value for {name} {problem}")
    bad = [source for source in value.values() if not is_trace_variable_source(source)]
    if bad:
        raise ValueError(f"Not a part of a trace: {', '.join(bad)}")
    return value


TraceVariableMap = Annotated[Dict[str, str], AfterValidator(_sources_are_trace_parts)]

_TRACE_VARIABLES_DESCRIPTION = (
    "Which part of a trace fills each variable, keyed by variable name. Each value is one of:\n\n"
    "- `input`: the trace's input\n"
    "- `output.response`: the agent's reply\n"
    "- `output.tool_calls`: the tool calls the agent issued\n"
    "- `labels`: the trace's labels\n"
    "- `conversation_id`: the conversation ID sent with the trace\n"
    "- `message_id`: the message ID sent with the trace\n"
    "- `feedback.comment`: the comment given by the user along with the feedback for the trace\n"
    "- `metadata.<key>`: the metadata entry with that key\n"
    "- `fixed:<value>`: the text after `fixed:`, used unchanged for every trace"
)
_TRACE_VARIABLES_EXAMPLE = {"nurse_reply": "metadata.expert_answer", "ai_reply": "output.response"}


class TraceVariablesRequest(BaseModel):
    trace_variables: TraceVariableMap = Field(
        description=(
            f"{_TRACE_VARIABLES_DESCRIPTION}\n\n"
            "Every variable needs a value. Replaces the stored choices, and an empty object clears them"
        ),
        examples=[_TRACE_VARIABLES_EXAMPLE],
    )


class TraceVariablesResponse(BaseModel):
    trace_variables: Dict[str, str] = Field(
        description="Which part of a trace fills each variable"
    )


class TraceVariablesPreviewRequest(BaseModel):
    trace_id: str = Field(
        description="The trace to read the values from",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    trace_variables: TraceVariableMap = Field(
        description=_TRACE_VARIABLES_DESCRIPTION,
        examples=[_TRACE_VARIABLES_EXAMPLE],
    )


class TraceVariablePreview(BaseModel):
    variable: str = Field(description="Name of the variable")
    source: str = Field(description="The part of the trace chosen to fill the variable")
    value: Optional[str] = Field(
        None, description="The text the trace holds for this variable"
    )


class TraceVariablesPreviewResponse(BaseModel):
    values: List[TraceVariablePreview] = Field(
        description="What the trace holds for each variable, in the order you sent them"
    )


class TraceVariableValuesRequest(BaseModel):
    trace_ids: List[str] = Field(
        min_length=1,
        max_length=500,
        description="The traces to read the values from",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )
    evaluator_ids: List[str] = Field(
        min_length=1,
        max_length=20,
        description="The evaluators whose variables to fill, each linked to the agent",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )


class TraceVariableValues(BaseModel):
    trace_id: str = Field(description="The trace the values were read from")
    input_preview: Optional[str] = Field(
        None,
        description="The standalone prompt or the last user message of the trace, truncated for display",
    )
    evaluator_id: str = Field(description="The evaluator whose variables they fill")
    values: List[TraceVariablePreview] = Field(
        description="What the trace holds for each variable of the evaluator"
    )


class TraceVariableValuesResponse(BaseModel):
    items: List[TraceVariableValues] = Field(
        description="One entry per trace and evaluator, by trace in the order you sent them, then by evaluator"
    )


class BulkAgentDelete(BaseModel):
    agent_uuids: List[str] = Field(
        description="IDs of the agents to delete",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )


class BulkAgentDeleteResponse(BaseModel):
    deleted_count: int = Field(description="Number of agents deleted")
    message: str = Field(description="Confirmation message")


class ResolveAgentNamesRequest(BaseModel):
    names: List[str] = Field(
        description="Agent names to resolve to IDs",
        examples=[["my-agent", "support-bot"]],
    )


class ResolveAgentNamesResponse(BaseModel):
    resolved: Dict[str, str] = Field(
        description="Map of name to agent ID for each name that matched"
    )
    not_found: List[str] = Field(
        description="Names with no matching agent in your workspace"
    )


class AgentVerifyRequest(BaseModel):
    """Body for verifying an existing agent by ID. The endpoint (`agent_url`,
    `agent_headers`) comes from the agent's stored config, so only the probe
    inputs are accepted here."""

    model: Optional[str] = Field(
        None,
        description="Model to verify. Omit for a basic connection check. Provide it for a model-specific check before benchmarking that model",
        examples=["openai/gpt-4.1"],
    )
    messages: Optional[List[Dict[str, str]]] = Field(
        None,
        description="Sample chat messages to send during verification. Omit to use the default probe",
        examples=[[{"role": "user", "content": "Hello"}]],
    )
    inputs: Optional[Dict[str, Any]] = Field(
        None,
        description="Extra request fields for this probe, overriding the agent's stored `default_inputs` per key",
        examples=[{"condition_area": "cardiology"}],
    )


class VerifyConnectionRequest(AgentVerifyRequest):
    agent_url: Optional[str] = Field(
        None,
        description="Public HTTP(S) agent endpoint to verify",
        examples=["https://api.example.com/agent"],
    )
    agent_headers: Optional[Dict[str, str]] = Field(
        None,
        description="Extra request headers to send to your agent, e.g. an auth token. Omit if none are needed",
        examples=[{"Authorization": "Bearer <token>"}],
    )
    default_inputs: Optional[Dict[str, Any]] = Field(
        None,
        description="Extra fields merged into every request to the agent, since no agent is stored yet",
        examples=[{"condition_area": "cardiology"}],
    )
    interaction_type: AgentInteractionType = Field(
        DEFAULT_AGENT_INTERACTION_TYPE,
        description=AGENT_INTERACTION_TYPE_DESCRIPTION
        + "\n\nOmit for a back-and-forth agent",
    )


class VerifyConnectionResponse(BaseModel):
    success: bool = Field(
        description="True if the agent responded successfully to the verification probe"
    )
    error: Optional[str] = Field(None, description="Reason the verification failed")
    sample_response: Optional[Dict[str, Any]] = Field(
        None,
        description="Sample output returned by the agent during verification",
    )


@router.post(
    "/verify-connection",
    response_model=VerifyConnectionResponse,
    summary="Verify an agent connection",
)
async def verify_agent_connection_presave(
    request: VerifyConnectionRequest,
    ctx: OrgContext = Depends(get_current_org),
):
    """Verify an agent connection without creating an agent. Nothing is persisted"""
    if not request.agent_url:
        raise HTTPException(status_code=400, detail="agent_url is required")

    result = await _verify_agent_connection(
        agent_url=request.agent_url,
        agent_headers=request.agent_headers,
        model=request.model,
        messages=request.messages,
        default_inputs=request.default_inputs,
        inputs=request.inputs,
        interaction_type=request.interaction_type,
    )
    return VerifyConnectionResponse(**result)


@router.post(
    "/{agent_uuid}/verify-connection",
    response_model=VerifyConnectionResponse,
    summary="Verify agent connection",
    tags=["Public API"],
)
async def verify_agent_connection(
    agent_uuid: str = Path(
        description="The agent whose connection to verify",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    request: AgentVerifyRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Verify an agent's connection and persist the result when successful"""
    agent = get_agent(agent_uuid)
    if not agent or agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent_config = agent.get("config") or {}
    agent_url = agent_config.get("agent_url")
    if not agent_url:
        raise HTTPException(
            status_code=400,
            detail="This agent does not have an agent_url configured. Add agent_url to use connection mode.",
        )

    agent_headers = agent_config.get("agent_headers")
    model = request.model

    # Strip provider/ prefix for non-openrouter providers so the agent
    # receives just the model name (e.g. "gpt-4.1" not "openai/gpt-4.1").
    verify_model = model
    if model and "/" in model:
        benchmark_provider = agent_config.get("benchmark_provider", "openrouter")
        if benchmark_provider != "openrouter":
            verify_model = model.split("/", 1)[-1]

    result = await _verify_agent_connection(
        agent_url=agent_url,
        agent_headers=agent_headers,
        model=verify_model,
        messages=request.messages,
        default_inputs=agent_config.get("default_inputs"),
        inputs=request.inputs,
        interaction_type=(
            agent.get("interaction_type") or DEFAULT_AGENT_INTERACTION_TYPE
        ),
    )

    # Only persist successful verification results into agent config.
    # Re-read the agent to get the latest config, avoiding a race condition
    # where two concurrent verify calls (different models) would each snapshot
    # the config before the await, then the second write would overwrite the first.
    if result["success"]:
        now = datetime.now(timezone.utc).isoformat()
        fresh_agent = get_agent(agent_uuid)
        new_config = copy.deepcopy(fresh_agent.get("config") or {})

        if model:
            benchmark_verified = new_config.get("benchmark_models_verified") or {}
            benchmark_verified[model] = {
                "verified": True,
                "verified_at": now,
                "error": None,
            }
            new_config["benchmark_models_verified"] = benchmark_verified
        else:
            new_config["connection_verified"] = True
            new_config["connection_verified_at"] = now
            new_config["connection_verified_error"] = None

        update_agent(agent_uuid=agent_uuid, config=new_config)

    return VerifyConnectionResponse(**result)


@router.post(
    "/resolve",
    response_model=ResolveAgentNamesResponse,
    tags=["Public API"],
    summary="Resolve agent names to IDs",
)
def resolve_agent_names(
    request: ResolveAgentNamesRequest,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Get the IDs for your agents by their names"""
    # Public API. Auth via get_org_jwt_or_api_key (JWT for the web app, API key
    # for CI). Maps human-friendly names to the UUIDs the run/poll endpoints expect.
    agents = get_all_agents(org_uuid=ctx.org_uuid)
    name_to_uuid = {agent["name"]: agent["uuid"] for agent in agents}

    resolved: Dict[str, str] = {}
    not_found: List[str] = []
    for name in request.names:
        if name in name_to_uuid:
            resolved[name] = name_to_uuid[name]
        elif name not in not_found:
            not_found.append(name)

    return ResolveAgentNamesResponse(resolved=resolved, not_found=not_found)


def _check_knowledge_base(config: Optional[Dict[str, Any]]) -> None:
    knowledge_base = (config or {}).get(KNOWLEDGE_BASE_CONFIG_KEY)
    if knowledge_base is None:
        return
    text = knowledge_base.get("text", "") if isinstance(knowledge_base, dict) else None
    if not isinstance(text, str):
        raise HTTPException(
            status_code=422,
            detail="knowledge_base must be an object with a text string",
        )
    over = len(text) - KNOWLEDGE_BASE_MAX_CHARS
    if over > 0:
        characters = "character" if over == 1 else "characters"
        raise HTTPException(
            status_code=422,
            detail=f"The knowledge base is {over:,} {characters} over the limit of {KNOWLEDGE_BASE_MAX_CHARS:,}. Shorten it to save.",
        )


def _check_daily_message_limit(config: Optional[Dict[str, Any]], org_uuid: str) -> None:
    section = (config or {}).get(TALK_TO_AGENT_KEY)
    if section is None:
        return
    if not isinstance(section, dict):
        raise HTTPException(status_code=422, detail="talk_to_agent must be an object")
    if section.get("messages_per_day") is not None:
        ensure_daily_message_limit_allowed(section["messages_per_day"], org_uuid)


@router.post(
    "",
    response_model=AgentCreateResponse,
    tags=["Public API"],
    summary="Create agent",
    openapi_extra={"x-codeSamples": _curl_code_samples(_CREATE_AGENT_EXAMPLES, "/agents")},
)
def create_agent_endpoint(
    agent: AgentCreate = Body(openapi_examples=_CREATE_AGENT_EXAMPLES),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Create an agent to test inside Calibrate or connect your existing agent to Calibrate"""
    _check_daily_message_limit(agent.config, ctx.org_uuid)
    _check_knowledge_base(agent.config)
    if agent.type == "agent":
        merged_config = _deep_merge(_default_agent_config(), agent.config or {})
    else:
        merged_config = agent.config

    if ctx.auth_method == "api_key":
        merged_config = _strip_verification_fields(merged_config)

    with ensure_name_unique("agents", agent.name, ctx.org_uuid, entity="Agent"):
        agent_uuid = create_agent(
            name=agent.name,
            agent_type=agent.type,
            config=merged_config,
            org_uuid=ctx.org_uuid,
            user_id=ctx.user_id,
            interaction_type=agent.interaction_type,
        )
    return AgentCreateResponse(uuid=agent_uuid, message="Agent created successfully")


@router.get(
    "",
    response_model=PaginatedResponse[AgentSummary],
    tags=["Public API"],
    summary="List agents",
)
def list_agents(
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
    search: _AgentSearch = Depends(),
    pagination: OptionalPaginationParams = Depends(),
):
    """Get the list of all your agents"""
    # Public API. Auth via get_org_jwt_or_api_key (JWT for the web app, API key
    # for CI); the run/poll and /resolve endpoints accept the same key, so CI can
    # enumerate agent UUIDs without knowing names up front.
    # Optional `?q=` name search + `?limit=&offset=` paging. Returns the
    # `{items, total, limit, offset}` envelope. Each item is a trimmed summary
    # (no full `config`) so the bulk list never ships agent auth credentials
    # (`config.agent_headers`) — the detail endpoint (`GET /agents/{uuid}`)
    # refetches the full config; the summary transform runs only on the page.
    agents = get_all_agents(org_uuid=ctx.org_uuid)
    agents = search.apply(agents)
    page, total = count_and_page(agents, pagination)
    return page_envelope([to_agent_summary(a) for a in page], total, pagination)


@router.get(
    "/{agent_uuid}",
    response_model=AgentResponse,
    tags=["Public API"],
    summary="Get agent",
)
def get_agent_endpoint(
    agent_uuid: str = Path(
        description="The agent to retrieve",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Get one agent by its ID"""
    agent = get_agent(agent_uuid)
    if not agent or agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


@router.get(
    "/{agent_uuid}/trace-scoring-eligibility",
    response_model=TraceScoringEligibilityResponse,
    summary="Get trace scoring eligibility",
)
def get_trace_scoring_eligibility(
    agent_uuid: str = Path(
        description="The agent to inspect",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Show which linked evaluators can score this agent's traces and why the rest cannot."""
    agent = get_agent(agent_uuid)
    if not agent or agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")
    return _eligibility_response(_resolve_agent_scoring(agent))


class ChatLinkResponse(BaseModel):
    is_public: bool = Field(description="Whether anyone with the link can chat with the agent")
    share_token: str = Field(
        description="Token for building the chat link. While the link is private, only members of your workspace who are logged in can open it",
    )


class ChatLinkStatusResponse(ChatLinkResponse):
    connection_verified: bool = Field(
        description="Whether the agent's connection has passed its check. Always true for an agent built in Calibrate"
    )
    messages_today: int = Field(
        description="How many messages the agent has replied to on its chat link since midnight UTC, including ones whose traces were deleted or never stored"
    )
    daily_message_limit: int = Field(
        description="How many messages the agent may reply to on its chat link in a day: its own `talk_to_agent.messages_per_day`, else the workspace's `talk_to_agent.default_messages_per_day`, never above `max_chat_replies_per_day`"
    )


def _chat_connection_unverified(agent: Dict[str, Any]) -> bool:
    """A connection agent whose connection has not passed its check, including
    one with no address yet. Stricter than the test-run rule, which lets an
    agent with no address through."""
    return agent.get("type") == "connection" and not (agent.get("config") or {}).get(
        "connection_verified"
    )


class ChatLinkVisibilityRequest(BaseModel):
    is_public: bool = Field(
        description="True to turn the chat link on. False to turn it off, keeping the same link for when it is turned back on"
    )


@router.get(
    "/{agent_uuid}/chat-link",
    response_model=ChatLinkStatusResponse,
    summary="Get chat link",
)
def get_chat_link(
    agent_uuid: str = Path(
        description="The agent whose chat link to read",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Get the link anyone can use to chat with an agent, and whether it can be turned on"""
    agent = ensure_owned_agent(agent_uuid, ctx.org_uuid)
    is_public = bool(agent.get("chat_link_public"))
    token = agent.get("chat_token")
    if not token:
        token, _ = compute_share_token_toggle(agent, True, token_field="chat_token")
        set_agent_chat_link(agent_uuid, is_public, token)
    return ChatLinkStatusResponse(
        is_public=is_public,
        share_token=token,
        connection_verified=not _chat_connection_unverified(agent),
        messages_today=count_chat_replies_today(agent_uuid),
        daily_message_limit=daily_message_limit(
            agent, effective_max_chat_replies_per_day(ctx.org_uuid)
        ),
    )


@router.patch(
    "/{agent_uuid}/chat-link/visibility",
    response_model=ChatLinkResponse,
    summary="Update chat link visibility",
)
def update_chat_link_visibility(
    agent_uuid: str = Path(
        description="The agent whose chat link to turn on or off",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    body: ChatLinkVisibilityRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Turn on or off the link anyone can use to chat with an agent"""
    agent = ensure_owned_agent(agent_uuid, ctx.org_uuid)
    if body.is_public and _chat_connection_unverified(agent):
        raise HTTPException(status_code=400, detail={"error": "connection_unverified"})
    token, _ = compute_share_token_toggle(agent, body.is_public, token_field="chat_token")
    set_agent_chat_link(agent_uuid, body.is_public, token)
    return ChatLinkResponse(is_public=body.is_public, share_token=token)


@router.put(
    "/{agent_uuid}",
    response_model=AgentResponse,
    tags=["Public API"],
    summary="Update agent",
)
def update_agent_endpoint(
    agent_uuid: str = Path(
        description="The agent to update",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    agent: AgentUpdate = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Update an agent's configuration"""
    existing_agent = get_agent(agent_uuid)
    if not existing_agent or existing_agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")

    # If agent_url or agent_headers changed, reset all verification flags
    if agent.config is not None:
        existing_config = existing_agent.get("config") or {}
        if agent.config.get("agent_url") != existing_config.get(
            "agent_url"
        ) or agent.config.get("agent_headers") != existing_config.get("agent_headers"):
            agent.config["connection_verified"] = False
            agent.config["connection_verified_at"] = None
            agent.config["connection_verified_error"] = None
            agent.config["benchmark_models_verified"] = {}

    if ctx.auth_method == "api_key":
        # API-key clients can't self-attest verification — see
        # `_strip_verification_fields`. They must call the JWT-only
        # `/agents/{uuid}/verify-connection` to actually flip these flags.
        agent.config = _strip_verification_fields(agent.config)
    elif (
        agent.connection_verified is not None
        or agent.benchmark_models_verified is not None
    ):
        if agent.config is None:
            agent.config = copy.deepcopy(existing_agent.get("config") or {})
        if agent.connection_verified is not None:
            agent.config["connection_verified"] = agent.connection_verified
        if agent.benchmark_models_verified is not None:
            agent.config["benchmark_models_verified"] = agent.benchmark_models_verified

    if agent.config is not None:
        if TALK_TO_AGENT_KEY in agent.config:
            _check_daily_message_limit(agent.config, ctx.org_uuid)
        elif TALK_TO_AGENT_KEY in (existing_agent.get("config") or {}):
            # A config body replaces the stored one; keep the chat limit.
            agent.config[TALK_TO_AGENT_KEY] = existing_agent["config"][TALK_TO_AGENT_KEY]
        if KNOWLEDGE_BASE_CONFIG_KEY in agent.config:
            _check_knowledge_base(agent.config)
        elif KNOWLEDGE_BASE_CONFIG_KEY in (existing_agent.get("config") or {}):
            agent.config[KNOWLEDGE_BASE_CONFIG_KEY] = existing_agent["config"][KNOWLEDGE_BASE_CONFIG_KEY]

    was_scoring = trace_scoring_enabled(existing_agent)
    now_scoring = was_scoring
    if agent.config is not None:
        if trace_scoring_settings(agent.config) is not None:
            now_scoring = trace_scoring_enabled({"config": agent.config})
        else:
            # A config body replaces the stored one, so a client editing the URL
            # would otherwise reset this setting to its default.
            stored = trace_scoring_settings(existing_agent.get("config"))
            if stored is not None:
                traces = agent.config.get(TRACES_CONFIG_KEY)
                if not isinstance(traces, dict):
                    traces = {}
                    agent.config[TRACES_CONFIG_KEY] = traces
                traces[TRACE_SCORING_CONFIG_KEY] = stored

    # Only the off→on flip is blocked. An already-on agent whose evaluators
    # later all become ineligible stays on; ingest skips those runs.
    if now_scoring and not was_scoring:
        resolution = _resolve_agent_scoring(existing_agent)
        if not resolution.eligible:
            raise _enable_trace_scoring_rejected(resolution)

    with ensure_name_unique(
        "agents", agent.name, ctx.org_uuid, entity="Agent", exclude_uuid=agent_uuid
    ):
        updated = update_agent(
            agent_uuid=agent_uuid,
            name=agent.name,
            config=agent.config,
            delete_pending_trace_runs=was_scoring and not now_scoring,
            org_uuid=ctx.org_uuid,
        )

    if not updated:
        raise HTTPException(status_code=400, detail="No fields to update")

    return get_agent(agent_uuid)


@router.post(
    "/bulk-delete",
    response_model=BulkAgentDeleteResponse,
    summary="Bulk delete agents",
)
def bulk_delete_agents_endpoint(
    payload: BulkAgentDelete, ctx: OrgContext = Depends(get_current_org)
):
    """Soft-delete multiple agents by ID, along with their linked tools, tests, and evaluators. Pre-existing job runs are kept"""
    if not payload.agent_uuids:
        raise HTTPException(status_code=400, detail="agent_uuids must not be empty")

    result = bulk_delete_agents(
        agent_uuids=payload.agent_uuids, org_uuid=ctx.org_uuid
    )
    if result["not_found"]:
        raise HTTPException(
            status_code=404,
            detail={
                "message": "One or more agents were not found in your workspace",
                "not_found": result["not_found"],
            },
        )

    deleted_count = result["deleted_count"]
    return BulkAgentDeleteResponse(
        deleted_count=deleted_count,
        message=f"Successfully deleted {deleted_count} agent(s)",
    )


@router.delete("/{agent_uuid}", summary="Delete agent")
def delete_agent_endpoint(
    agent_uuid: str = Path(
        description="The agent to delete",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete an agent"""
    existing_agent = get_agent(agent_uuid)
    if not existing_agent or existing_agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")

    deleted = delete_agent(agent_uuid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Agent not found")
    return {"message": "Agent deleted successfully"}


@router.post(
    "/{agent_uuid}/duplicate",
    response_model=AgentDuplicateResponse,
    summary="Duplicate agent",
)
def duplicate_agent_endpoint(
    agent_uuid: str = Path(
        description="The agent to duplicate",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    request: AgentDuplicateRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Duplicate an agent along with its linked tools and evaluators. Verification flags are not copied"""
    original_agent = get_agent(agent_uuid)
    if not original_agent or original_agent.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Agent not found")

    new_name = request.name
    original_interaction_type = (
        original_agent.get("interaction_type") or DEFAULT_AGENT_INTERACTION_TYPE
    )
    new_interaction_type = request.interaction_type or original_interaction_type

    new_config = original_agent.get("config")
    if new_config:
        new_config = copy.deepcopy(new_config)
        # Strip verification flags — the duplicated agent's connection is unverified
        new_config = _strip_verification_fields(new_config)

    with ensure_name_unique("agents", new_name, ctx.org_uuid, entity="Agent"):
        new_agent_uuid = create_agent(
            name=new_name,
            agent_type=original_agent.get("type", "agent"),
            config=new_config,
            org_uuid=ctx.org_uuid,
            user_id=ctx.user_id,
            link_default_evaluator=False,  # copied below from the original instead
            interaction_type=new_interaction_type,
        )

    # Copy all linked tools
    linked_tools = get_tools_for_agent(agent_uuid)
    for tool in linked_tools:
        try:
            add_tool_to_agent(new_agent_uuid, tool["uuid"])
        except Exception as e:
            # Log but continue - don't fail the entire duplication
            logger.warning(
                f"Failed to link tool {tool['uuid']} to duplicated agent: {e}"
            )

    # Copy the linked evaluators that suit what the duplicate expects
    linked_evaluators = get_evaluators_for_agent(agent_uuid)
    for evaluator in linked_evaluators:
        suits = _EVALUATOR_AGENT_INTERACTION_TYPE.get(evaluator.get("evaluator_type"))
        if (
            new_interaction_type != original_interaction_type
            and suits is not None
            and suits != new_interaction_type
        ):
            continue
        try:
            add_evaluator_to_agent(new_agent_uuid, evaluator["uuid"])
            if evaluator["trace_variables"]:
                set_agent_evaluator_trace_variables(
                    new_agent_uuid, evaluator["uuid"], evaluator["trace_variables"]
                )
        except Exception as e:
            # Log but continue - don't fail the entire duplication
            logger.warning(
                f"Failed to link evaluator {evaluator['uuid']} to duplicated agent: {e}"
            )

    return AgentDuplicateResponse(
        uuid=new_agent_uuid,
        message="Agent duplicated successfully with its linked tools and evaluators",
    )


# ============ Evaluator linking ============


@router.get(
    "/{agent_uuid}/evaluators",
    response_model=PaginatedResponse[AgentEvaluatorResponse],
    summary="List agent evaluators",
    tags=["Public API"],
)
def list_agent_evaluators(
    agent_uuid: str = Path(
        description="The agent whose evaluators to list",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
    search: _AgentEvaluatorSearch = Depends(),
    pagination: OptionalPaginationParams = Depends(),
):
    """List evaluators linked to an agent"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    evaluators = get_evaluators_for_agent(agent_uuid)
    evaluators = search.apply(evaluators)
    page, total = count_and_page(evaluators, pagination)
    body = build_evaluator_page(page, total, pagination)
    body["items"] = [
        AgentEvaluatorResponse(**resp.model_dump(), trace_variables=row["trace_variables"])
        for resp, row in zip(body["items"], page)
    ]
    return body


@router.post(
    "/{agent_uuid}/evaluators",
    response_model=EvaluatorLinkResponse,
    summary="Link evaluators to agent",
    tags=["Public API"],
)
def link_evaluators_to_agent(
    agent_uuid: str = Path(
        description="The agent to link the evaluators to",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: EvaluatorLinkRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Link one or more existing evaluators to an agent, skipping any already linked"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    # Validate every id up front so a bad one links nothing.
    for evaluator_id in payload.evaluator_ids:
        ensure_owned_evaluator(evaluator_id, ctx.org_uuid)
    current = {e["uuid"] for e in get_evaluators_for_agent(agent_uuid)}
    linked: List[str] = []
    already_linked: List[str] = []
    seen: set = set()
    for evaluator_id in payload.evaluator_ids:
        if evaluator_id in seen:
            continue
        seen.add(evaluator_id)
        if evaluator_id in current:
            already_linked.append(evaluator_id)
        else:
            add_evaluator_to_agent(agent_uuid, evaluator_id)
            linked.append(evaluator_id)
    return EvaluatorLinkResponse(
        message="Evaluators linked to agent",
        linked=linked,
        already_linked=already_linked,
    )


@router.delete(
    "/{agent_uuid}/evaluators/{evaluator_uuid}",
    summary="Unlink evaluator from agent",
)
def unlink_evaluator_from_agent(
    agent_uuid: str = Path(
        description="The agent to unlink the evaluator from",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    evaluator_uuid: str = Path(
        description="The evaluator to unlink from the agent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Unlink an evaluator from an agent"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    removed = remove_evaluator_from_agent(agent_uuid, evaluator_uuid)
    if not removed:
        raise HTTPException(
            status_code=404, detail="Evaluator is not linked to this agent"
        )
    return {"message": "Evaluator unlinked from agent"}


@router.post(
    "/{agent_uuid}/evaluators/bulk-unlink",
    response_model=EvaluatorBulkUnlinkResponse,
    summary="Bulk unlink evaluators from agent",
)
def bulk_unlink_evaluators_from_agent(
    agent_uuid: str = Path(
        description="The agent to unlink the evaluators from",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: EvaluatorBulkUnlinkRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Unlink one or more evaluators from an agent, skipping any not linked"""
    if not payload.evaluator_ids:
        raise HTTPException(status_code=400, detail="evaluator_ids must not be empty")
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    removed_count = bulk_remove_evaluators_from_agent(agent_uuid, payload.evaluator_ids)
    return EvaluatorBulkUnlinkResponse(
        removed_count=removed_count,
        message=f"Removed {removed_count} evaluator(s) from agent",
    )


@router.put(
    "/{agent_uuid}/evaluators/{evaluator_uuid}/trace-variables",
    response_model=TraceVariablesResponse,
    summary="Update evaluator trace variables",
    tags=["Public API"],
)
def update_evaluator_trace_variables(
    agent_uuid: str = Path(
        description="The agent the evaluator is linked to",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    evaluator_uuid: str = Path(
        description="The evaluator whose variables to fill",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: TraceVariablesRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Choose which part of a trace fills each variable of an evaluator"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    live_versions = {
        evaluator["uuid"]: version
        for evaluator, version in resolve_live_evaluators(agent_uuid)
    }
    if evaluator_uuid not in live_versions:
        raise HTTPException(
            status_code=404, detail="Evaluator is not linked to this agent"
        )
    live_version = live_versions[evaluator_uuid] or {}
    declared = {variable.get("name") for variable in live_version.get("variables") or []}
    undeclared = sorted(set(payload.trace_variables) - declared)
    if undeclared:
        raise HTTPException(
            status_code=400,
            detail=f"The evaluator's live version has no variable named: {', '.join(undeclared)}",
        )
    unset = sorted(declared - set(payload.trace_variables))
    if payload.trace_variables and unset:
        raise HTTPException(
            status_code=400,
            detail=f"Choose a part of the trace or a fixed value for every variable. Missing: {', '.join(unset)}",
        )
    set_agent_evaluator_trace_variables(
        agent_uuid, evaluator_uuid, payload.trace_variables
    )
    return TraceVariablesResponse(trace_variables=payload.trace_variables)


@router.post(
    "/{agent_uuid}/trace-variables/preview",
    response_model=TraceVariablesPreviewResponse,
    summary="Preview trace variables",
)
def preview_trace_variables(
    agent_uuid: str = Path(
        description="The agent the trace belongs to",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: TraceVariablesPreviewRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Read what one trace holds for each variable, without scoring the trace or storing anything"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    trace = get_trace(ctx.org_uuid, payload.trace_id)
    if trace is None or trace["agent_id"] != agent_uuid:
        raise HTTPException(status_code=404, detail="Trace not found")
    return TraceVariablesPreviewResponse(
        values=[
            TraceVariablePreview(
                variable=variable,
                source=source,
                value=trace_variable_value(trace, source),
            )
            for variable, source in payload.trace_variables.items()
        ]
    )


@router.post(
    "/{agent_uuid}/trace-variables/values",
    response_model=TraceVariableValuesResponse,
    summary="Read trace variable values",
)
def read_trace_variable_values(
    agent_uuid: str = Path(
        description="The agent the traces belong to",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: TraceVariableValuesRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Read what each trace holds for each variable of the evaluators, using the parts of a trace chosen on the agent"""
    ensure_owned_agent(agent_uuid, ctx.org_uuid)
    evaluator_ids = list(dict.fromkeys(payload.evaluator_ids))
    sources, unfillable = agent_evaluator_sources(agent_uuid, evaluator_ids)
    if unfillable:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Some evaluators cannot be filled from this agent's traces",
                "evaluators": [
                    unfillable_evaluator_problem(
                        evaluator_id if ev is None
                        else f'"{ev.get("name") or evaluator_id}"',
                        "this agent",
                        ev,
                        unset,
                    )
                    for evaluator_id, ev, unset in unfillable
                ],
            },
        )
    traces = traces_or_404(ctx.org_uuid, payload.trace_ids, agent_uuid)
    return TraceVariableValuesResponse(
        items=[
            TraceVariableValues(
                trace_id=trace["uuid"],
                input_preview=_preview(_last_user_content(trace["input"])),
                evaluator_id=evaluator_id,
                values=[
                    TraceVariablePreview(
                        variable=variable,
                        source=source,
                        value=trace_variable_value(trace, source),
                    )
                    for variable, source in sources[evaluator_id].items()
                ],
            )
            for trace in traces
            for evaluator_id in evaluator_ids
        ]
    )
