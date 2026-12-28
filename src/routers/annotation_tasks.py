from datetime import datetime
from typing import Optional, List, Dict, Any, Set, Tuple, Union
from fastapi import APIRouter, File, HTTPException, Depends, Path, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from typing import Literal

import base64
import binascii
import json
import logging
import mimetypes
import os
import secrets
import tempfile
import uuid

logger = logging.getLogger(__name__)

from db import (
    LABELLING_JOBS_KEY,
    get_organization,
    create_annotation_task,
    ensure_name_unique,
    get_annotation_task,
    get_all_annotation_tasks,
    update_annotation_task,
    delete_annotation_task,
    bulk_delete_annotation_tasks,
    add_evaluator_to_annotation_task,
    remove_evaluator_from_annotation_task,
    reorder_evaluators_for_annotation_task,
    set_evaluators_for_annotation_task,
    get_evaluators_for_annotation_task,
    get_evaluators_for_annotation_tasks,
    get_evaluators_for_job,
    ensure_tool_call_evaluator_on_tasks,
    get_evaluator,
    get_evaluator_version,
    get_annotations_for_task,
    get_annotations_for_slots,
    create_annotation_items,
    bulk_update_annotation_items,
    soft_delete_annotation_items,
    soft_delete_annotation_job,
    bulk_soft_delete_annotation_jobs,
    get_annotation_items_for_task,
    get_annotation_item,
    create_annotation_job,
    get_annotation_job,
    get_jobs_for_task,
    get_finished_items_by_job,
    get_jobs_for_task_detailed,
    get_job_items,
    get_evaluator_ids_for_job,
    update_annotation_job_status,
    update_annotation_job_visibility,
    upsert_annotation,
    get_annotations_for_item,
    get_annotated_item_ids,
    get_annotator,
    get_annotators_by_uuids,
    create_job,
    get_job,
    snapshot_eval_job_items,
    get_eval_job_items,
    get_generic_jobs_for_task,
    soft_delete_job,
    update_job,
    update_job_visibility,
    get_evaluator_runs_for_job,
    get_evaluator_runs_for_item,
    get_evaluator_runs_for_task,
    get_evaluator_runs_for_tasks,
    get_annotations_for_tasks,
    clear_evaluator_runs_for_job,
    create_evaluator_runs,
    get_evaluator_versions,
    get_evaluator_versions_by_uuids,
)
from annotation_eval_runner import (
    ANNOTATION_EVAL_JOB_TYPE,
    EVAL_JOB_TYPES,
    SUPPORTED_EVAL_TASK_TYPES,
    EvaluatorResolutionError,
    DatasetBuildError,
    _resolve_evaluator_dicts,
    build_dataset_for_task_type,
    start_annotation_eval_job,
)
from annotation_metrics import KappaFields
from utils import (
    ReasoningMode,
    utc_now,
    evaluators_fitting_row,
    is_tool_call_evaluator,
    is_tool_call_row,
    job_slot,
    TaskStatus,
    AnnotationTaskTypeLiteral,
    InitialTaskStatus,
    can_start_job,
    compute_share_token_toggle,
    ANNOTATION_AUDIO_URL_EXPIRY_SECONDS,
    claim_item_files,
    generate_presigned_download_url,
    messages_with_file,
    get_s3_client,
    get_s3_output_config,
    item_file_prefix,
    presign_annotation_items_audio,
    sign_item_files,
    upload_file_to_s3,
    why_evaluators_cannot_run,
    try_start_queued_job,
)

# The status an evaluator-run job reports on read. The internal run-family
# `done` is normalized to `completed` (see `_shape_eval_job_for_response`), so
# a poll returns one of these.
AnnotationEvalStatus = Literal["queued", "in_progress", "completed", "failed"]

_EXAMPLE_ID = "f47ac10b-58cc-4372-a567-0e02b2c3d479"


_JOB_SETTING_KEYS = ("comments_enabled", "show_rating_scores", "reasoning_mode")


def _labelling_job_defaults(org_uuid: str) -> Dict[str, Any]:
    """What this workspace's new labelling jobs use for each setting not given,
    as `create_annotation_job` arguments."""
    section = get_organization(org_uuid)["settings"][LABELLING_JOBS_KEY]
    return {key: section[key] for key in _JOB_SETTING_KEYS}


# Task type gloss, shared by the create and response models so both render identically.
_TASK_TYPE_DESCRIPTION = (
    "Task type. Determines the shape of each item's payload.\n"
    "- `stt`: judge a transcript on its own\n"
    "- `llm`: judge one response with its conversation history\n"
    "- `llm-general`: judge a standalone `input -> output` pair\n"
    "- `conversation`: judge a full conversation"
)

# (required, optional) payload fields for each task type. `name` and
# `description` are accepted by every type.
_ITEM_FIELDS_BY_TASK_TYPE = {
    "stt": ({"reference_transcript", "predicted_transcript"}, set()),
    "tts": ({"text", "audio_path"}, set()),
    "llm": (
        {"chat_history", "agent_response"},
        {"tool_calls", "expected_tool_calls", "actual_tool_calls", "evaluator_variables"},
    ),
    "llm-general": (
        {"input", "output"},
        {"tool_calls", "expected_tool_calls", "actual_tool_calls", "evaluator_variables"},
    ),
    "conversation": ({"transcript"}, {"evaluator_variables"}),
}


def _field_list(keys) -> str:
    return ", ".join(f"`{k}`" for k in sorted(keys))


_ITEM_PAYLOAD_FIELDS = (
    "`name` is unique within the task for every type, "
    "and `description` is accepted by every type. The other fields depend on the task `type`:\n\n"
    + "\n".join(
        f"- `{t}`: {_field_list(req)}" + (f", optional {_field_list(opt)}" if opt else "")
        for t, (req, opt) in _ITEM_FIELDS_BY_TASK_TYPE.items()
    )
)
_ITEM_PAYLOAD_DESCRIPTION = "The item's payload. " + _ITEM_PAYLOAD_FIELDS


def _check_item_payloads(
    task_type: str, payloads: List[Dict[str, Any]], org_uuid: str
) -> None:
    required, optional = _ITEM_FIELDS_BY_TASK_TYPE[task_type]
    allowed = required | optional | {"name", "description"}
    missing_on = [p["name"] for p in payloads if not required <= p.keys()]
    extra_on = [p["name"] for p in payloads if p.keys() - allowed]
    extra_keys = set().union(*(p.keys() - allowed for p in payloads))
    if missing_on:
        raise HTTPException(
            status_code=400,
            detail=f"{task_type} items need {_field_list(required)}. Missing on: {', '.join(missing_on)}",
        )
    if extra_on:
        raise HTTPException(
            status_code=400,
            detail=f"{task_type} items do not take {_field_list(extra_keys)}. Found on: {', '.join(extra_on)}",
        )
    _store_sent_files(payloads, org_uuid)
    for p in payloads:
        try:
            claim_item_files(p, org_uuid)
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"`{e}` is not a file uploaded to this workspace. Found on: {p['name']}",
            )


def _store_sent_files(payloads: List[Dict[str, Any]], org_uuid: str) -> None:
    """Store each file sent as `data`, and put its `type` and `path` in its place.

    Every file is read before any is stored, so a bad one stores nothing."""
    sent = []
    for p in payloads:
        for message in messages_with_file(p):
            data = message["file"].get("data")
            if data is None:
                continue
            try:
                body = base64.b64decode(data.partition(",")[2], validate=True)
            except binascii.Error:
                raise HTTPException(
                    status_code=400,
                    detail=f"A file's `data` is not valid base64. Found on: {p['name']}",
                )
            if not body or len(body) > MAX_ITEM_FILE_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"A file must hold 1 byte to 25 MB. Found on: {p['name']}",
                )
            sent.append((message, body))
    for message, body in sent:
        kind, ext = _file_data_type(message["file"]["data"])
        message["file"] = {"type": kind, "path": _store_item_file(body, ext, org_uuid)}


def _store_item_file(data: bytes, extension: str, org_uuid: str) -> str:
    path = f"{item_file_prefix(org_uuid)}{uuid.uuid4()}{extension}"
    with tempfile.NamedTemporaryFile(suffix=extension) as temp:
        temp.write(data)
        temp.flush()
        upload_file_to_s3(get_s3_client(), temp.name, get_s3_output_config(), path)
    return path


# Representative payloads, one per task type, surfaced as request examples in the docs.
_ITEM_PAYLOAD_EXAMPLES = [
    {
        "name": "clip-001",
        "reference_transcript": "the quick brown fox",
        "predicted_transcript": "the quick brown fax",
    },
    {
        "name": "clip-001",
        "text": "the quick brown fox",
        "audio_path": "tts/media/f47ac10b-58cc-4372-a567-0e02b2c3d479.wav",
    },
    {
        "name": "case-001",
        "chat_history": [
            {"role": "user", "content": "What is my account balance?"},
        ],
        "agent_response": "Your balance is $42.00.",
    },
    {
        "name": "case-002",
        "chat_history": [
            {"role": "user", "content": "My child has had a fever since last night."},
            {
                "role": "assistant",
                "content": "How old is your child, and what is the temperature now?",
                "label": "AI draft",
                "versions": {
                    "AI draft (Translated)": "आपका बच्चा कितने साल का है, और अभी तापमान कितना है?",
                    "Nurse": "How old is she? Please check her temperature now and tell me.",
                },
            },
            {"role": "user", "content": "She is two. It is 102 now."},
        ],
        "agent_response": {
            "content": "Keep her hydrated and check again in four hours. If it goes above 104, go to the nearest hospital.",
            "label": "AI draft",
            "versions": {
                "AI draft (Translated)": "उसे पानी पिलाते रहें और चार घंटे बाद फिर जांचें। 104 से ऊपर जाए तो नज़दीकी अस्पताल जाएं।",
                "Nurse (Translated)": "उसे तरल पदार्थ देते रहें। अगर बुखार 104 से ऊपर जाए या दौरा पड़े, तो तुरंत अस्पताल ले जाएं।",
            },
        },
    },
    {
        "name": "photo-001",
        "transcript": [
            {
                "role": "user",
                "content": "She has had this since yesterday",
                "file": {"data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."},
            },
            {"role": "assistant", "content": "Please take her to a doctor today."},
        ],
    },
    {
        "name": "pair-001",
        "input": "Summarize: the meeting is moved to 3pm.",
        "output": "The meeting is now at 3pm.",
    },
    {
        "name": "convo-001",
        "transcript": [
            {"role": "assistant", "content": "Hi, how can I help?"},
            {"role": "user", "content": "I lost my card."},
            {"role": "assistant", "content": "I can block it now. Can you confirm the last 4 digits?"},
        ],
    },
]


class BulkCreateItemsResponse(BaseModel):
    item_ids: List[str] = Field(
        description="IDs of every item the request resolved to, in request order",
        examples=[[_EXAMPLE_ID]],
    )
    count: int = Field(description="How many items the request resolved to")
    new_item_ids: Optional[List[str]] = Field(
        None, description="IDs of the items that were newly created"
    )
    existing_item_ids: Optional[List[str]] = Field(
        None,
        description="IDs of items that already existed by name and were reused",
    )
    annotation_job_id: Optional[str] = Field(
        None,
        description="ID of the labelling job that holds the annotations you provided, present only when you send annotations with the items",
    )
    evaluator_result_count: Optional[int] = Field(
        None,
        description="How many evaluator scores were stored, present only when you send `evaluator_results` with the items",
    )
    evaluator_run_job_id: Optional[str] = Field(
        None,
        description="ID of the evaluator-run job that holds the scores you provided, present only when you send `evaluator_results` with the items",
    )
    skipped_trace_ids: Optional[List[str]] = Field(
        None,
        description="IDs of the traces left out because they hold nothing to label, present only when you send `trace_ids`",
    )


class BulkUpdateItemsResponse(BaseModel):
    updated_count: int = Field(description="How many items were updated")


class EvaluatorRunLaunchResponse(BaseModel):
    job_uuid: str = Field(
        description="ID of the evaluator-run job. Poll it for status and results",
        examples=[_EXAMPLE_ID],
    )
    status: InitialTaskStatus = Field(
        description="Status of the job right after you launch it"
    )
    evaluator_count: int = Field(description="How many evaluators the job will run")
    item_count: int = Field(description="How many items the job will run on")


class PaginationMeta(BaseModel):
    total: int = Field(description="Total number of items that match, across all pages")
    limit: int = Field(description="Maximum number of items returned in this page")
    offset: int = Field(description="Number of items skipped before this page")


class HumanAgreementBlock(BaseModel):
    model_config = ConfigDict(extra="allow")
    current: Optional[float] = Field(
        description="Current mean pairwise agreement among annotators"
    )
    pair_count: int = Field(
        description="How many annotator pairs the current value averages over"
    )


class EvaluatorsWithHumansBlock(BaseModel):
    current: Optional[float] = Field(
        description="Current mean agreement between the evaluators and the annotators, weighted by how many pairs each evaluator compared"
    )
    pair_count: int = Field(
        description="How many evaluator and annotator pairs the current value averages over"
    )


class InterAnnotatorAgreement(KappaFields):
    current: Optional[float] = Field(
        description="Current mean pairwise agreement among annotators on this evaluator"
    )
    pair_count: int = Field(
        description="How many annotator pairs the current value averages over"
    )


class AnswerSummary(BaseModel):
    count: int = Field(description="How many answers there are")
    true_count: Optional[int] = Field(description="How many pass/fail answers are a pass")
    mean: Optional[float] = Field(description="Mean of the rating answers")


class EvaluatorAgreement(KappaFields):
    evaluator_id: str = Field(description="ID of the evaluator", examples=[_EXAMPLE_ID])
    name: Optional[str] = Field(description="Name of the evaluator")
    current: Optional[float] = Field(
        description="Current mean agreement between this evaluator's judge and the annotators"
    )
    pair_count: int = Field(
        description="How many judge and annotator pairs the current value averages over"
    )
    inter_annotator: InterAnnotatorAgreement = Field(
        description="Agreement between annotators on this evaluator"
    )
    result: AnswerSummary = Field(description="The evaluator's own scores on the task")
    human_result: Optional[AnswerSummary] = Field(
        description="The annotators' answers for this evaluator"
    )


class TaskAgreementResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str = Field(description="ID of the task", examples=[_EXAMPLE_ID])
    human_human: HumanAgreementBlock = Field(
        description="Agreement between annotators who labelled the same items"
    )
    evaluators_with_humans: EvaluatorsWithHumansBlock = Field(
        description="Agreement between the evaluators and the annotators, across every evaluator in `evaluators`"
    )
    evaluators: List[EvaluatorAgreement] = Field(
        description="Agreement between each evaluator and the annotators, plus that evaluator's own results and the human results, one entry per linked evaluator"
    )


class TaskSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str = Field(description="ID of the task", examples=[_EXAMPLE_ID])
    task_type: AnnotationTaskTypeLiteral = Field(description="Type of the task")
    evaluators: List[Dict[str, Any]] = Field(
        description="The task's evaluators, stable across pages, each with its live rubric"
    )
    annotators: List[Dict[str, Any]] = Field(
        description="The annotators who labelled or commented on items in the task, stable across pages"
    )
    rows: List[Dict[str, Any]] = Field(
        description="One row per item, evaluator, and version on this page, with the evaluator's value and each annotator's label. A row with `evaluator_reasoning` and no `evaluator_value` is one the evaluator could not run on, and the reasoning says why. `item_added_at` is when the row was added (ISO 8601 UTC). Each label's `answered_at` is when the annotator first gave it in their latest labelling job, and editing does not change it"
    )
    item_comments: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Annotator comments, keyed by item ID",
    )
    cannot_rate_items: Optional[Dict[str, Dict[str, str]]] = Field(
        default=None,
        description="Items an annotator marked as ones they cannot rate, keyed by item ID, then annotator ID, with the reason they gave. That annotator's labels on the item are left out of `rows` and of every agreement number",
    )
    pagination: PaginationMeta = Field(
        description="Where this page sits in the full item list"
    )


class EvaluatorRunResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    uuid: str = Field(description="ID of the evaluator-run job", examples=[_EXAMPLE_ID])
    task_id: Optional[str] = Field(description="ID of the task the job ran on")
    status: AnnotationEvalStatus = Field(description="Current status of the job")
    error: Optional[str] = Field(description="Failure reason, present when the job failed")
    completed_at: Optional[str] = Field(
        description="When the job finished (ISO 8601 UTC)"
    )
    evaluators: List[Dict[str, Any]] = Field(
        description="The evaluators the job ran, each pinned to the version it used, with that version's rubric"
    )
    runs: List[Dict[str, Any]] = Field(
        description="One result per item and evaluator. Each keys back to `evaluators` by its evaluator and version IDs"
    )
    human_agreement: Dict[str, Any] = Field(
        description="How each evaluator's judgements line up with the human annotations on the same items"
    )
    items: List[Dict[str, Any]] = Field(
        description="The exact item set the job ran on, frozen when the job started"
    )
    is_public: bool = Field(description="Whether the run is shared publicly")
    share_token: Optional[str] = Field(
        description="Token for building the public share URL"
    )
from auth_utils import get_current_org, get_org_jwt_or_api_key, OrgContext
from org_scope import ensure_owned_evaluator
from routers.api_keys import _to_utc_iso
from routers.org_limits import enforce_max_rows_per_eval
from routers.organizations import (
    MAX_WELCOME_DESCRIPTION_CHARS,
    MAX_WELCOME_HEADING_CHARS,
    SHOW_EXAMPLE_IMAGE_DESCRIPTION,
    WELCOME_DESCRIPTION_DESCRIPTION,
    WELCOME_HEADING_DESCRIPTION,
)
from routers.traces import (
    MAX_CONVERT_TRACES,
    MAX_METADATA_ENTRIES,
    TraceMetadataEntry,
    TraceToolCall,
    TraceTurn,
    _stored_time,
    agent_evaluator_sources,
    traces_or_404,
)
from trace_scoring import is_tool_call_trace, trace_variable_value
from pagination import (
    OptionalPaginationParams,
    PaginatedResponse,
    PaginationParams,
    count_and_page,
    make_projection_params,
    make_search_params,
    make_sort_params,
    page_envelope,
)

_AnnotationTaskSearch = make_search_params(searchable=["name"])

# Per-endpoint sort/search allowlists for the summary view. Built at module
# load time so FastAPI's dependency-graph introspection sees stable types.
_SummarySort = make_sort_params(
    sortable=["created_at", "updated_at"],
    default="created_at",
    default_order="desc",
)
_SummarySearch = make_search_params(searchable=["payload.name"])

# `?compact` drops the heavy fields, keeping values/agreement/ids so the table
# pages cheaply.
_SummaryProjection = make_projection_params(
    heavy_fields=[
        "rows[].payload",
        "rows[].evaluator_reasoning",
        "rows[].annotations.*.reasoning",
        "evaluators[].versions[].system_prompt",
        "evaluators[].versions[].output_config",
        "evaluators[].versions[].variables",
        "item_comments",
        "cannot_rate_items",
    ]
)
from annotation_metrics import (
    cannot_rate_reason,
    agreement_and_kappa_between_judge_and_annotators,
    agreement_response,
    judge_and_annotators_agreement_on_item,
    judge_answer_summary,
    annotator_answer_summary,
    agreement_on_item,
    has_answers_to_compare,
    kappa_of_one_kind,
    keep_runs_from_live_versions_of,
    rating_scales_for,
    _mean_agreement_between_answers,
    _extract_answer,
    _round_agreement,
)


class _DateWindow:
    """The `date_field`/`start`/`end` filter shared by the task exports."""

    def __init__(
        self,
        date_field: Literal["row_added", "annotator_answered"] = Query(
            "row_added",
            description="Which date `start` and `end` apply to:\n\n- `row_added`: when the row was added to the task\n- `annotator_answered`: when the annotator first gave the answer in their latest labelling job. Editing does not change this date\n\nOmit to use `row_added`",
        ),
        start: Optional[datetime] = Query(
            None,
            description="Return only rows or answers dated at or after this time (ISO 8601). A time with no timezone is read as UTC. Omit for no earliest date",
        ),
        end: Optional[datetime] = Query(
            None,
            description="Return only rows or answers dated before this time (ISO 8601). A time with no timezone is read as UTC. Omit for no latest date",
        ),
    ):
        self.date_field = date_field
        self.start = _stored_time(start)
        self.end = _stored_time(end)
        if self.start and self.end and self.end <= self.start:
            raise HTTPException(status_code=422, detail="end must be after start")
        self.active = bool(self.start or self.end)

    def _contains(self, stored_time: str) -> bool:
        return (not self.start or stored_time >= self.start) and (
            not self.end or stored_time < self.end
        )

    def scope(
        self, items: List[Dict[str, Any]], annotations: List[Dict[str, Any]]
    ) -> Tuple[Set[str], List[Dict[str, Any]]]:
        """The item ids in the window and the answers to report for them.
        `annotator_answered` takes each annotator's latest answer before testing
        its date, so an answer replaced in a newer job counts in no earlier
        week and weekly answer counts add up to the all-time count."""
        if self.date_field == "row_added":
            item_ids = {
                item["uuid"] for item in items if self._contains(item["created_at"])
            }
            return item_ids, [a for a in annotations if a["item_id"] in item_ids]
        latest_answers: Dict[tuple, Dict[str, Any]] = {}
        for annotation in annotations:
            if (
                annotation.get("evaluator_id") is not None
                and _extract_answer(annotation.get("value")) is not None
            ):
                latest_answers[
                    (
                        annotation["item_id"],
                        annotation["evaluator_id"],
                        annotation["annotator_id"],
                    )
                ] = annotation
        answers = [a for a in latest_answers.values() if self._contains(a["created_at"])]
        return {a["item_id"] for a in answers}, answers


# Re-exported for tests; canonical home is llm_judge so agent-tests/STT/TTS can
# share the same scalar→label mapping.
from llm_judge import evaluator_value_name as _evaluator_value_name  # noqa: E402


def _enrich_evaluators_with_live_version(
    evaluators: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Mutate `evaluators` in place to add live-version fields the FE
    needs to render the labelling form / display values against the
    correct rubric: `output_config`, `scale_min`, `scale_max`,
    `variables`. Mirrors the public-form enrichment in `routers/public.py`
    so the owner-side and annotator-side responses match. Versions are
    fetched via a tiny cache for each call so a task with N evaluators that
    happen to share a live version (rare) doesn't issue N reads."""
    from llm_judge import _scale_bounds  # local to avoid module-load cycle

    version_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    for ev in evaluators:
        live_version_id = ev.get("live_version_id")
        if live_version_id and live_version_id not in version_cache:
            version_cache[live_version_id] = get_evaluator_version(live_version_id)
        version = version_cache.get(live_version_id) if live_version_id else None
        output_config = version.get("output_config") if version else None
        scale_min, scale_max = _scale_bounds(output_config)
        ev["output_config"] = output_config
        ev["scale_min"] = scale_min
        ev["scale_max"] = scale_max
        ev["variables"] = version.get("variables") if version else None
    return evaluators


router = APIRouter(prefix="/annotation-tasks", tags=["annotation-tasks"])


class AnnotationTaskCreate(BaseModel):
    name: str = Field(description="Task name, unique within your workspace")
    type: AnnotationTaskTypeLiteral = Field(description=_TASK_TYPE_DESCRIPTION)
    description: Optional[str] = Field(
        None, description="A description for the task. Omit for none"
    )
    evaluator_ids: Optional[List[str]] = Field(
        None,
        description="IDs of evaluators to link when the task is created, in order. Each must be one you created or a built-in default. Omit to create with no linked evaluators",
        examples=[[_EXAMPLE_ID]],
    )


_FOLLOW_WORKSPACE = "`null` follows the workspace's `labelling_jobs` setting"


class AnnotationTaskSettings(BaseModel):
    welcome_heading: Optional[str] = Field(
        description=f"{WELCOME_HEADING_DESCRIPTION}. {_FOLLOW_WORKSPACE}"
    )
    welcome_description: Optional[str] = Field(
        description=f"{WELCOME_DESCRIPTION_DESCRIPTION}. {_FOLLOW_WORKSPACE}"
    )
    show_example_image: Optional[bool] = Field(
        description=f"{SHOW_EXAMPLE_IMAGE_DESCRIPTION}. {_FOLLOW_WORKSPACE}"
    )


class AnnotationTaskSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    welcome_heading: Optional[str] = Field(
        None,
        max_length=MAX_WELCOME_HEADING_CHARS,
        description=f"{WELCOME_HEADING_DESCRIPTION}. Send `null` to follow the workspace. Omit to leave it as it is",
    )
    welcome_description: Optional[str] = Field(
        None,
        max_length=MAX_WELCOME_DESCRIPTION_CHARS,
        description=f"{WELCOME_DESCRIPTION_DESCRIPTION}. Send `null` to follow the workspace. Omit to leave it as it is",
    )
    show_example_image: Optional[bool] = Field(
        None,
        description=f"{SHOW_EXAMPLE_IMAGE_DESCRIPTION}. Send `null` to follow the workspace. Omit to leave it as it is",
    )


class AnnotationTaskUpdate(BaseModel):
    name: Optional[str] = Field(
        None, description="New task name, unique within your workspace. Omit to leave unchanged"
    )
    description: Optional[str] = Field(
        None, description="New task description. Omit to leave unchanged"
    )
    settings: Optional[AnnotationTaskSettingsUpdate] = Field(
        None,
        description="How this task's labelling job pages differ from the workspace's. Omit to leave every setting as it is",
    )


class AnnotationTaskResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="Unique ID for the task",
        examples=[_EXAMPLE_ID],
    )
    name: str = Field(description="Name of the task")
    type: AnnotationTaskTypeLiteral = Field(description=_TASK_TYPE_DESCRIPTION)
    description: Optional[str] = Field(None, description="The task's description")
    settings: AnnotationTaskSettings = Field(
        description="How this task's labelling job pages differ from the workspace's"
    )
    created_at: str = Field(description="When the task was created (ISO 8601 UTC)")
    updated_at: str = Field(description="When the task was last updated (ISO 8601 UTC)")
    evaluators: List[Dict[str, Any]] = Field(
        default=[],
        description="The evaluators linked to this task, in display order. Fetching one task by ID enriches each with its live version's rubric. Listing tasks returns lightweight metadata (uuid, name, type, position) only",
    )
    item_count: Optional[int] = Field(
        None, description="Number of items in the task"
    )
    has_agreement: bool = Field(
        default=False,
        description="Whether the task has at least one comparable human-vs-human or human-vs-evaluator pair, computed over all time",
    )
    # Inlined on the single-task fetch only; the list endpoint leaves these
    # empty (use the dedicated /items and /jobs endpoints for those views).
    items: List[Dict[str, Any]] = Field(
        default=[],
        description="The task's items, each with its agreement stats and an `is_tool_call` flag that says whether the item is judged on tool calls rather than a text reply. You get these when you fetch one task by ID, not when you list tasks",
    )
    jobs: List[Dict[str, Any]] = Field(
        default=[],
        description="The task's labelling jobs. You get these when you fetch one task by ID, not when you list tasks",
    )


class AnnotationTaskCreateResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the newly created task",
        examples=[_EXAMPLE_ID],
    )
    message: str = Field(description="Confirmation that the task was created")


class EvaluatorOrderRequest(BaseModel):
    evaluator_ids: List[str] = Field(
        description="Full ordered list of the evaluator IDs currently linked to the task. **Must match the active linked set exactly.** This endpoint reorders, it does not link/unlink. Send `[]` only when the task has no linked evaluators"
    )


class EvaluatorSetRequest(BaseModel):
    evaluator_ids: List[str] = Field(
        description="The full ordered set of evaluators the task should end up linked to, in display order. Missing ones are unlinked, new ones are linked, and the order sets their position. Send an empty list to unlink all. A task holding tool-call items always keeps one tool-call evaluator, so Tool call correctness is linked back if none is left. Each must be one you created or a built-in default",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )
    optional_evaluator_ids: Optional[List[str]] = Field(
        None,
        description="Which of `evaluator_ids` annotators may leave blank. Applied as a whole set, so an ID left out becomes required again. Optional evaluators do not hold a labelling job back from completing. Omit to leave every evaluator as it is",
        examples=[["f47ac10b-58cc-4372-a567-0e02b2c3d479"]],
    )


class EvaluatorSetResponse(BaseModel):
    message: str = Field(
        description="Confirmation that the task's evaluators were updated",
        examples=["Task evaluators updated"],
    )
    evaluator_ids: List[str] = Field(
        description="The task's evaluator IDs after the update, in display order"
    )
    linked: List[str] = Field(
        description="Evaluator IDs newly linked by this request"
    )
    unlinked: List[str] = Field(
        description="Evaluator IDs unlinked by this request"
    )


def _ensure_owned_task(task_uuid: str, org_uuid: str) -> Dict[str, Any]:
    task = get_annotation_task(task_uuid)
    if not task or task.get("org_uuid") != org_uuid:
        # 404 (not 403) — avoid leaking existence
        raise HTTPException(status_code=404, detail="Annotation task not found")
    return task


@router.post("", response_model=AnnotationTaskCreateResponse, summary="Create annotation task", tags=["Public API"])
def create_annotation_task_endpoint(
    payload: AnnotationTaskCreate,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Create an annotation task for annotators to label items against evaluators"""
    if payload.evaluator_ids:
        for evaluator_id in payload.evaluator_ids:
            ensure_owned_evaluator(evaluator_id, ctx.org_uuid)

    with ensure_name_unique(
        "annotation_tasks", payload.name, ctx.org_uuid, entity="Annotation task"
    ):
        task_uuid = create_annotation_task(
            name=payload.name,
            description=payload.description,
            type=payload.type,
            org_uuid=ctx.org_uuid,
            user_id=ctx.user_id,
        )

    if payload.evaluator_ids:
        for evaluator_id in payload.evaluator_ids:
            add_evaluator_to_annotation_task(task_uuid, evaluator_id)

    return AnnotationTaskCreateResponse(
        uuid=task_uuid, message="Annotation task created successfully"
    )


@router.get("", response_model=PaginatedResponse[AnnotationTaskResponse], summary="List annotation tasks", tags=["Public API"])
def list_annotation_tasks(
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
    search: _AnnotationTaskSearch = Depends(),
    pagination: OptionalPaginationParams = Depends(),
):
    """List annotation tasks with linked evaluators"""
    # Optional `?q=` name search + `?limit=&offset=` paging. Returns the
    # `{items, total, limit, offset}` envelope.
    tasks = get_all_annotation_tasks(org_uuid=ctx.org_uuid)
    tasks = search.apply(tasks)
    page, total = count_and_page(tasks, pagination)
    # Fetch all linked evaluators for the PAGE in ONE query, then bucket by task
    # uuid — avoids a per-task N+1 (mirrors the pre-fetch/bucket pattern used in
    # `get_annotation_task_endpoint`), and only over the rows actually returned.
    page_task_ids = [task["uuid"] for task in page]
    evaluators_by_task = get_evaluators_for_annotation_tasks(page_task_ids)
    # All-time `has_agreement` flag, computed for the page in two reads scoped
    # to the page's tasks (no per-task N+1, no whole-org scan).
    annotations_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for ann in get_annotations_for_tasks(page_task_ids):
        annotations_by_task.setdefault(ann.get("task_id"), []).append(ann)
    runs_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for run in get_evaluator_runs_for_tasks(page_task_ids):
        runs_by_task.setdefault(run.get("task_id"), []).append(run)
    for task in page:
        linked = evaluators_by_task.get(task["uuid"], [])
        task["evaluators"] = linked
        runs = keep_runs_from_live_versions_of(runs_by_task.get(task["uuid"], []), linked)
        task["has_agreement"] = has_answers_to_compare(
            annotations_by_task.get(task["uuid"], []),
            runs,
            [e["uuid"] for e in linked],
        )
    return page_envelope(page, total, pagination)


@router.get("/{task_uuid}", response_model=AnnotationTaskResponse, summary="Get annotation task", tags=["Public API"])
def get_annotation_task_endpoint(
    task_uuid: str = Path(
        description="Task to retrieve",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Get one annotation task with linked evaluators, items, and labelling jobs"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    evaluators = _enrich_evaluators_with_live_version(
        get_evaluators_for_annotation_task(task_uuid)
    )
    task["evaluators"] = evaluators
    task["jobs"] = get_jobs_for_task_detailed(task_uuid)

    items = get_annotation_items_for_task(task_uuid)
    # Pre-fetch annotations + evaluator_runs once and bucket by item to avoid
    # an N+1 query pattern on the per-item agreement computation. Per-item
    # agreement uses whichever evaluator version actually ran on each slot —
    # the live-version filter is reserved for AGGREGATED agreement (task-level
    # `/agreement` and account-level `/annotation-agreement`).
    all_annotations = get_annotations_for_task(task_uuid)
    all_evaluator_runs = get_evaluator_runs_for_task(task_uuid)
    item_id_to_annotations: Dict[str, List[Dict[str, Any]]] = {}
    for annotation in all_annotations:
        item_id_to_annotations.setdefault(annotation["item_id"], []).append(annotation)
    item_id_to_evaluator_runs: Dict[str, List[Dict[str, Any]]] = {}
    for run in all_evaluator_runs:
        item_id_to_evaluator_runs.setdefault(run["item_id"], []).append(run)
    evaluator_ids = [evaluator["uuid"] for evaluator in evaluators]
    rating_scales = rating_scales_for(all_annotations, all_evaluator_runs)
    for item in items:
        item["agreement"] = agreement_on_item(
            item_id_to_annotations.get(item["uuid"], []),
            item_id_to_evaluator_runs.get(item["uuid"], []),
            evaluator_ids,
            rating_scales,
        )
    # Same all-time flag the list endpoint sets, so the detail view agrees.
    # Aggregated agreement filters runs to each evaluator's live version.
    task["has_agreement"] = has_answers_to_compare(
        all_annotations,
        keep_runs_from_live_versions_of(all_evaluator_runs, evaluators),
        evaluator_ids,
    )
    # TTS items store audio as an S3 key; sign it so the Items tab can play it.
    presign_annotation_items_audio(items, task.get("type"))
    task["items"] = items
    return task


@router.put("/{task_uuid}", response_model=AnnotationTaskResponse, summary="Update annotation task")
def update_annotation_task_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: AnnotationTaskUpdate = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Update an annotation task, a labelling task for annotators"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    with ensure_name_unique(
        "annotation_tasks",
        payload.name,
        ctx.org_uuid,
        entity="Annotation task",
        exclude_uuid=task_uuid,
    ):
        updated = update_annotation_task(
            task_uuid=task_uuid,
            name=payload.name,
            description=payload.description,
            settings=None
            if payload.settings is None
            else payload.settings.model_dump(exclude_unset=True),
        )
    if not updated:
        raise HTTPException(status_code=400, detail="No fields to update")
    task = get_annotation_task(task_uuid)
    task["evaluators"] = get_evaluators_for_annotation_task(task_uuid)
    return task


@router.delete("/{task_uuid}", summary="Delete annotation task")
def delete_annotation_task_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete an annotation task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    deleted = delete_annotation_task(task_uuid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Annotation task not found")
    return {"message": "Annotation task deleted successfully"}


class BulkAnnotationTaskDelete(BaseModel):
    task_uuids: List[str] = Field(
        min_length=1,
        description="IDs of the annotation tasks to delete",
        examples=[[_EXAMPLE_ID]],
    )


class BulkAnnotationTaskDeleteResponse(BaseModel):
    deleted_count: int = Field(
        description="Number deleted, excluding IDs not found in your workspace"
    )


@router.post("/bulk-delete", response_model=BulkAnnotationTaskDeleteResponse, summary="Bulk delete annotation tasks")
def bulk_delete_annotation_tasks_endpoint(
    payload: BulkAnnotationTaskDelete, ctx: OrgContext = Depends(get_current_org)
):
    """Soft-delete several annotation tasks with their items, jobs and evaluator runs"""
    return BulkAnnotationTaskDeleteResponse(
        deleted_count=bulk_delete_annotation_tasks(payload.task_uuids, ctx.org_uuid)
    )


# ============ Evaluator linking ============


@router.get("/{task_uuid}/evaluators", summary="List task evaluators")
def list_task_evaluators(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List evaluators linked to this task in full detail, ordered by display position"""
    # Lazy import to avoid a circular module-load between the two router
    # files (annotation_tasks ↔ evaluators).
    from routers.evaluators import (
        EvaluatorDetailResponse,
        EvaluatorVersionResponse,
        _evaluator_response,
        _live_version_index,
        _version_dict,
    )
    from db import (
        get_evaluators_by_uuids,
        get_evaluator_versions_by_uuids,
        get_evaluator_versions_for_evaluators,
    )

    _ensure_owned_task(task_uuid, ctx.org_uuid)
    # `get_evaluators_for_annotation_task` projects a slim column set with a
    # `linked_at` alias on the pivot — it omits the evaluator row's own
    # `created_at`/`updated_at`. Refetch the canonical evaluator rows so
    # `_evaluator_response` has every field it expects — but do it in THREE
    # batched queries for the whole linked set (evaluators, their live versions,
    # their full version histories) instead of ~3 queries per evaluator (N+1).
    linked = get_evaluators_for_annotation_task(task_uuid)
    evaluators_by_id = get_evaluators_by_uuids([stub["uuid"] for stub in linked])
    versions_by_evaluator = get_evaluator_versions_for_evaluators(
        [stub["uuid"] for stub in linked]
    )
    live_version_by_id = get_evaluator_versions_by_uuids(
        [
            ev["live_version_id"]
            for ev in evaluators_by_id.values()
            if ev.get("live_version_id")
        ]
    )
    out: List[EvaluatorDetailResponse] = []
    for stub in linked:
        ev = evaluators_by_id.get(stub["uuid"])
        if not ev:
            continue
        base = _evaluator_response(ev, version_by_id=live_version_by_id)
        ev_output_type = ev.get("output_type", "binary")
        versions = [
            EvaluatorVersionResponse(**_version_dict(v, ev_output_type))
            for v in versions_by_evaluator.get(ev["uuid"], [])
        ]
        out.append(
            EvaluatorDetailResponse(
                **base.model_dump(exclude={"live_version"}),
                versions=versions,
                live_version_index=_live_version_index(
                    versions, base.live_version_id
                ),
            )
        )
    return out


@router.put("/{task_uuid}/evaluators/order", summary="Reorder task evaluators")
def reorder_task_evaluators(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: EvaluatorOrderRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Reorder evaluators linked to a task.

 The request must list every currently linked evaluator ID in the desired order. This endpoint reorders only and does not link or unlink evaluators"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    try:
        reorder_evaluators_for_annotation_task(task_uuid, payload.evaluator_ids)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "message": "Evaluator order updated",
        "evaluators": get_evaluators_for_annotation_task(task_uuid),
    }


@router.put(
    "/{task_uuid}/evaluators",
    response_model=EvaluatorSetResponse,
    summary="Update task evaluators",
    tags=["Public API"],
)
def set_task_evaluators(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: EvaluatorSetRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Replace a task's linked evaluators with the given ordered set, linking, unlinking, and reordering as needed"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    if len(set(payload.evaluator_ids)) != len(payload.evaluator_ids):
        raise HTTPException(
            status_code=400, detail="evaluator_ids contains duplicates"
        )
    if payload.optional_evaluator_ids:
        unknown = sorted(
            set(payload.optional_evaluator_ids) - set(payload.evaluator_ids)
        )
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"optional_evaluator_ids must be a subset of evaluator_ids: {unknown}",
            )
    # Validate the whole set up front so a bad id links/unlinks nothing.
    for evaluator_id in payload.evaluator_ids:
        ensure_owned_evaluator(evaluator_id, ctx.org_uuid)
    before_ids = [e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)]
    set_evaluators_for_annotation_task(
        task_uuid, payload.evaluator_ids, payload.optional_evaluator_ids
    )
    ensure_tool_call_evaluator_on_tasks(ctx.org_uuid, [task_uuid])
    current_ids = [e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)]
    return EvaluatorSetResponse(
        message="Task evaluators updated",
        evaluator_ids=current_ids,
        linked=[i for i in current_ids if i not in before_ids],
        unlinked=[i for i in before_ids if i not in current_ids],
    )


# ============ Items ============



_LABEL_DESCRIPTION = "Display name for the text in `content`, shown to annotators"
_VERSIONS_DESCRIPTION = (
    "Other forms of the same text, such as a translation or a human rewrite, keyed by the name "
    "annotators see for each. Shown to annotators only. Requires text in `content`"
)


def _require_text_with_versions(content: Optional[str], versions: Optional[Dict[str, str]]) -> None:
    # Screens skip a text with nothing in `content`, versions included, so
    # versions without a default text would never reach an annotator.
    if versions and not (content or "").strip():
        raise ValueError("`versions` needs text in `content` beside it")


# The types browsers draw or play. SVG is left out because it can hold a script.
_FILE_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp", ".gif"},
    "video": {".mp4", ".webm", ".mov"},
    "audio": {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".oga", ".opus", ".weba"},
}
# Python does not know these on every system, and a file stored with no type
# is downloaded by the browser instead of shown.
for _ext, _mime in (
    (".webp", "image/webp"),
    (".m4a", "audio/mp4"),
    (".ogg", "audio/ogg"),
    (".oga", "audio/ogg"),
    (".opus", "audio/ogg"),
    (".weba", "audio/webm"),
):
    mimetypes.add_type(_mime, _ext)
MAX_ITEM_FILE_BYTES = 25 * 1024 * 1024
# Each kind of file a message takes, by the type a `data:` address names, with
# the file ending it is stored under. Several names are in use for WAV, M4A,
# AAC and JPEG. The Python library sends the first name of each.
_FILE_TYPES = {
    "image/jpeg": ("image", ".jpg"),
    "image/jpg": ("image", ".jpg"),
    "image/png": ("image", ".png"),
    "image/webp": ("image", ".webp"),
    "image/gif": ("image", ".gif"),
    "video/mp4": ("video", ".mp4"),
    "video/webm": ("video", ".webm"),
    "video/quicktime": ("video", ".mov"),
    "audio/mpeg": ("audio", ".mp3"),
    "audio/mp4": ("audio", ".m4a"),
    "audio/x-m4a": ("audio", ".m4a"),
    "audio/m4a": ("audio", ".m4a"),
    "audio/aac": ("audio", ".aac"),
    "audio/x-aac": ("audio", ".aac"),
    "audio/wav": ("audio", ".wav"),
    "audio/x-wav": ("audio", ".wav"),
    "audio/wave": ("audio", ".wav"),
    "audio/ogg": ("audio", ".ogg"),
    "audio/webm": ("audio", ".weba"),
}


def _file_data_type(data: str) -> Tuple[str, str]:
    """The kind and file ending of a file sent as a `data:` address. Raises ValueError."""
    header, comma, body = data.partition(",")
    mime = header[5:].split(";")[0].strip().lower()
    if not (header.startswith("data:") and header.endswith(";base64") and comma):
        raise ValueError("`data` must look like `data:image/jpeg;base64,` followed by the file in base64")
    if mime not in _FILE_TYPES:
        raise ValueError(f"`data` cannot hold `{mime}`. Send one of: {', '.join(sorted(_FILE_TYPES))}")
    # Every 4 base64 characters hold 3 bytes.
    if len(body) * 3 // 4 > MAX_ITEM_FILE_BYTES + 2:
        raise ValueError("A file must be at most 25 MB")
    return _FILE_TYPES[mime]


class ItemFile(BaseModel):
    """An image, video or voice note shown inside a message"""

    model_config = ConfigDict(extra="forbid")

    data: Optional[str] = Field(
        None,
        description="The file itself, as a data URL: `data:image/jpeg;base64,` followed by the file in base64. "
        "Calibrate stores it and reads back `type` and `path` in its place. At most 25 MB, as JPG, PNG, WebP, GIF, "
        "MP4, WebM, MOV, MP3, M4A, AAC, WAV, OGG or OPUS. With the Python library, `item_file(\"rash.jpg\")` from "
        "`calibrate.item_files` builds this from a file on your computer. Send `data`, or `path` and `type` from an earlier read",
        examples=["data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."],
    )
    type: Optional[Literal["image", "video", "audio"]] = Field(
        None, description="Kind of file. Worked out from `data` when you send that"
    )
    path: Optional[str] = Field(None, description="Where the file is stored, as returned on read")
    url: Optional[str] = Field(
        None,
        description="Temporary address to open the file at. Set on every read and ignored when sent",
    )

    @model_validator(mode="after")
    def _data_or_path(self):
        if self.data is not None:
            if self.path is not None:
                raise ValueError("Send `data` or `path`, not both")
            kind, _ = _file_data_type(self.data)
            if self.type not in (None, kind):
                raise ValueError(f"`type` is `{self.type}` but `data` holds a {kind} file")
            self.type = kind
        elif self.path is None or self.type is None:
            raise ValueError("A file needs `data`, or `path` and `type`")
        return self


_FILE_DESCRIPTION = (
    "File shown to annotators inside this message. For a voice note, put its transcript in `content`. "
    "Evaluators cannot run on an item with an image, a video, or a voice note without a transcript"
)


class ChatTurn(TraceTurn):
    """One message in a conversation, in OpenAI chat format"""

    label: Optional[str] = Field(None, description=_LABEL_DESCRIPTION)
    versions: Optional[Dict[str, str]] = Field(None, description=_VERSIONS_DESCRIPTION)
    file: Optional[ItemFile] = Field(None, description=_FILE_DESCRIPTION)

    @model_validator(mode="after")
    def _versions_need_text(self):
        # Screens show a file on these messages only, and none with no `content`.
        if self.file:
            if self.role not in ("user", "assistant") or (self.model_extra or {}).get("tool_calls"):
                raise ValueError("`file` goes on a `user` or `assistant` message without `tool_calls`")
            self.content = self.content or ""
        _require_text_with_versions(self.content, self.versions)
        return self


class TurnText(BaseModel):
    """Text with a display name and other forms of it, sent in place of a plain string"""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="The text the LLM judge reads and annotators see by default")
    label: Optional[str] = Field(None, description=_LABEL_DESCRIPTION)
    versions: Optional[Dict[str, str]] = Field(None, description=_VERSIONS_DESCRIPTION)
    file: Optional[ItemFile] = Field(None, description=_FILE_DESCRIPTION)

    @model_validator(mode="after")
    def _versions_need_text(self):
        _require_text_with_versions(self.content, self.versions)
        return self


class ToolCall(TraceToolCall):
    """One call to a tool"""

    accept_any_arguments: Optional[bool] = Field(
        None,
        description="When `true`, only the tool name had to match and `arguments` was ignored. Carried over from a tool-call test's expected calls",
    )


class ItemMetadataEntry(TraceMetadataEntry):
    """One key-value pair stored with an item and shown beside it on the labelling form"""


class ItemPayload(BaseModel):
    """What an annotation item holds. Which fields apply depends on the task type"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Name of the item, unique within the task. For every task type")
    description: Optional[str] = Field(None, description="A description of the item. For every task type")
    reference_transcript: Optional[str] = Field(None, description="The correct transcript. For `stt` tasks")
    predicted_transcript: Optional[str] = Field(None, description="The transcript to judge. For `stt` tasks")
    text: Optional[str] = Field(None, description="The text that was spoken. For `tts` tasks")
    audio_path: Optional[str] = Field(
        None,
        description="Storage key or `s3://` URI of the audio clip. For `tts` tasks",
    )
    chat_history: Optional[List[ChatTurn]] = Field(
        None, description="The conversation up to the reply being judged, ending at the user turn. For `llm` tasks"
    )
    agent_response: Optional[Union[str, TurnText]] = Field(
        None, description="The reply to judge. An empty string when the reply was a tool call. For `llm` tasks"
    )
    input: Optional[Union[str, TurnText]] = Field(None, description="The standalone input the agent was given. For `llm-general` tasks")
    output: Optional[Union[str, TurnText]] = Field(None, description="The output to judge. For `llm-general` tasks")
    transcript: Optional[List[ChatTurn]] = Field(None, description="The full conversation to judge. For `conversation` tasks")
    tool_calls: Optional[List[ToolCall]] = Field(
        None, description="Tool calls the agent made. With no text reply, sending at least one marks the item as a tool call, which only a tool-call evaluator scores. Omit when the agent made no tool calls. For `llm` and `llm-general` tasks"
    )
    expected_tool_calls: Optional[List[ToolCall]] = Field(
        None,
        description="Tool calls the agent should have made, shown to the judge beside the calls the agent made. Omit to judge without expected calls. Sending this marks the item as a tool call, which only a tool-call evaluator scores. For `llm` and `llm-general` tasks",
    )
    actual_tool_calls: Optional[List[ToolCall]] = Field(
        None,
        description="Tool calls the agent made. Sending this marks the item as a tool call, which only a tool-call evaluator scores. Omit for an item judged on its text reply. For `llm` and `llm-general` tasks",
    )
    evaluator_variables: Optional[Dict[str, Dict[str, Any]]] = Field(
        None,
        description="Values for each evaluator's `{{variable}}` placeholders, keyed by evaluator ID. For `llm`, `llm-general` and `conversation` tasks",
    )


class AnnotationItemPayload(BaseModel):
    payload: ItemPayload = Field(
        description=_ITEM_PAYLOAD_DESCRIPTION,
        examples=_ITEM_PAYLOAD_EXAMPLES,
    )
    metadata: Optional[List[ItemMetadataEntry]] = Field(
        None,
        max_length=MAX_METADATA_ENTRIES,
        description="Key-value pairs stored with the item and shown beside it on the labelling form. Omit if you have none",
    )
    annotations: Optional[Dict[str, Any]] = Field(
        None,
        description="Human annotations to seed, keyed by evaluator ID. Each evaluator ID must be linked to the task. Put the judgement in `value`, a bool for binary or one of the scale's numbers for rating, with optional `reasoning`. Requires `annotator_id`",
        examples=[{_EXAMPLE_ID: {"value": True, "reasoning": "meets the bar"}}],
    )
    evaluator_results: Optional[Dict[str, Any]] = Field(
        None,
        description="Evaluator scores to record, keyed by evaluator ID. Each evaluator ID must be linked to the task. Put the score in `value`, a bool for binary or a number within the scale for rating, with optional `reasoning` and `version_number`. Omit `version_number` to record against the evaluator's live version. An item recording a tool call takes only tool-call evaluators, and every other item takes any evaluator that is not a tool-call evaluator",
        examples=[{_EXAMPLE_ID: {"value": True, "reasoning": "meets the bar", "version_number": 2}}],
    )


class BulkItemsRequest(BaseModel):
    items: Optional[List[AnnotationItemPayload]] = Field(
        None,
        description="Items to insert. Insertion order is preserved. Send this or `trace_ids`, not both",
    )
    trace_ids: Optional[List[str]] = Field(
        None,
        min_length=1,
        max_length=MAX_CONVERT_TRACES,
        description="IDs of the traces to add, one item per trace. An `llm` task takes traces from conversation agents and an `llm-general` task takes traces from basic agents. Send this or `items`, not both",
        examples=[[_EXAMPLE_ID]],
    )
    annotator_id: Optional[str] = Field(
        None,
        min_length=36,
        max_length=36,
        description="Annotator these initial annotations belong to. Required when any item carries annotations. Not allowed with `trace_ids`",
        examples=[_EXAMPLE_ID],
    )

    @model_validator(mode="after")
    def _items_or_trace_ids(self):
        if (self.items is None) == (self.trace_ids is None):
            raise ValueError("Send either `items` or `trace_ids`")
        if self.trace_ids is not None and self.annotator_id is not None:
            raise ValueError("`annotator_id` cannot be sent with `trace_ids`")
        return self




@router.post(
    "/{task_uuid}/files",
    response_model=ItemFile,
    response_model_exclude_none=True,
    status_code=201,
    summary="Upload item file",
)
def upload_item_file(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=[_EXAMPLE_ID],
    ),
    file: UploadFile = File(
        description="Image (JPG, PNG, WebP, GIF), video (MP4, WebM, MOV) or voice note (MP3, M4A, AAC, WAV, OGG, OPUS), at most 25 MB. The file name must end in its type, such as `rash.jpg`"
    ),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Upload an image, video or voice note to show inside a message of an item"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    extension = os.path.splitext(file.filename or "")[1].lower()
    kind = next((k for k, exts in _FILE_EXTENSIONS.items() if extension in exts), None)
    if not kind:
        allowed = ", ".join(sorted(e for exts in _FILE_EXTENSIONS.values() for e in exts))
        raise HTTPException(
            status_code=400, detail=f"The file name must end in one of: {allowed}"
        )
    data = file.file.read(MAX_ITEM_FILE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty")
    if len(data) > MAX_ITEM_FILE_BYTES:
        raise HTTPException(status_code=413, detail="The file must be at most 25 MB")

    path = _store_item_file(data, extension, ctx.org_uuid)
    # The address lets the page show the file before the item is saved.
    return ItemFile(
        type=kind,
        path=path,
        url=generate_presigned_download_url(
            path, expiration=ANNOTATION_AUDIO_URL_EXPIRY_SECONDS
        ),
    )


@router.get("/{task_uuid}/items", summary="List task items")
def list_task_items(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List non-deleted items in a task, each flagged as a tool-call row or not"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    return sign_item_files(get_annotation_items_for_task(task_uuid))


class AnnotatedItemsCheckRequest(BaseModel):
    annotator_id: str = Field(
        min_length=36,
        max_length=36,
        description="Annotator ID to check against",
        examples=[_EXAMPLE_ID],
    )
    names: List[str] = Field(
        description="Item names (`payload.name`) in row order. The response reports back by row index",
        examples=[["item-1", "item-2"]],
    )


@router.post("/{task_uuid}/items/annotated-check", summary="Check annotated items")
def check_annotated_items(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: AnnotatedItemsCheckRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Check which proposed item names already exist and whether the annotator has labelled them"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    if not payload.names:
        raise HTTPException(status_code=400, detail="names must be non-empty")
    annotator = get_annotator(payload.annotator_id)
    if not annotator or annotator.get("org_uuid") != ctx.org_uuid:
        raise HTTPException(status_code=404, detail="Annotator not found")

    existing_items = get_annotation_items_for_task(task_uuid)
    name_to_uuid = {
        it["payload"]["name"]: it["uuid"]
        for it in existing_items
        if isinstance(it.get("payload"), dict) and it["payload"].get("name")
    }

    matched = {
        i: name_to_uuid[name]
        for i, name in enumerate(payload.names)
        if name in name_to_uuid
    }

    annotated_ids = set(
        get_annotated_item_ids(payload.annotator_id, list(matched.values()))
    ) if matched else set()

    existing_with_annotations = [
        {"index": i, "name": payload.names[i]}
        for i, item_id in matched.items()
        if item_id in annotated_ids
    ]
    existing_without_annotations = [
        {"index": i, "name": payload.names[i]}
        for i, item_id in matched.items()
        if item_id not in annotated_ids
    ]

    return {
        "all_new": not matched,
        "existing_with_annotations": existing_with_annotations,
        "existing_without_annotations": existing_without_annotations,
    }


def _resolve_evaluator_results(
    task_uuid: str, items: List["AnnotationItemPayload"], payloads: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Validate every item's `evaluator_results` and resolve each score to the
    evaluator version it was produced against.

    Returns one entry per (item index, evaluator) as
    `{index, evaluator_id, evaluator_version_id, name, value}`, where `value`
    is the `{"value": ..., "reasoning"?: ...}` shape `evaluator_runs` stores.
    Raises HTTPException so nothing is written when any entry is bad.
    """
    from llm_judge import _scale_bounds  # local to avoid module-load cycle

    linked_evaluator_ids = {
        e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)
    }
    resolved: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        if it.evaluator_results is None:
            continue
        if not isinstance(it.evaluator_results, dict):
            raise HTTPException(
                status_code=400,
                detail=f"items[{idx}].evaluator_results must be an object keyed by evaluator UUID",
            )
        unknown = [
            ev_id
            for ev_id in it.evaluator_results.keys()
            if ev_id not in linked_evaluator_ids
        ]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Evaluator(s) not linked to this task: {unknown}. "
                    f"Link them via PUT /annotation-tasks/{task_uuid}/evaluators "
                    f"before seeding evaluator results."
                ),
            )
        for ev_id, raw in it.evaluator_results.items():
            if not isinstance(raw, dict):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"items[{idx}].evaluator_results[{ev_id!r}] must be an object "
                        f"like {{\"value\": <bool|number>, \"reasoning\"?: str, "
                        f"\"version_number\"?: int}}; got {type(raw).__name__}"
                    ),
                )
            if "value" not in raw:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"items[{idx}].evaluator_results[{ev_id!r}] is missing required "
                        f"key `value`. Binary uses a bool in `value`, rating uses a number."
                    ),
                )
            evaluator = get_evaluator(ev_id)
            if not evaluator:
                raise HTTPException(
                    status_code=400, detail=f"Evaluator {ev_id} not found"
                )
            row_is_tool_call = is_tool_call_row({"payload": payloads[idx]})
            if is_tool_call_evaluator(evaluator) != row_is_tool_call:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"items[{idx}] records a tool call, which only a "
                        f"tool-call evaluator scores. Evaluator {ev_id} is not a "
                        f"tool-call evaluator."
                        if row_is_tool_call
                        else f"Evaluator {ev_id} scores tool calls, and items[{idx}] "
                        f"records a reply rather than a tool call."
                    ),
                )
            version_number = raw.get("version_number")
            if version_number is None:
                version_uuid = evaluator.get("live_version_id")
                if not version_uuid:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Evaluator {ev_id} has no live version; pass "
                            f"`version_number` on items[{idx}].evaluator_results[{ev_id!r}]"
                        ),
                    )
                version = get_evaluator_version(version_uuid)
            else:
                version = next(
                    (
                        v
                        for v in get_evaluator_versions(ev_id, include_deleted=True)
                        if v["version_number"] == version_number
                    ),
                    None,
                )
                if not version:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Evaluator {ev_id} has no version {version_number} "
                            f"(items[{idx}].evaluator_results)"
                        ),
                    )
            if not version:
                raise HTTPException(
                    status_code=400,
                    detail=f"Evaluator {ev_id} live version not found",
                )

            value = raw["value"]
            output_type = evaluator.get("output_type")
            if output_type == "binary":
                if not isinstance(value, bool):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].evaluator_results[{ev_id!r}].value must be a "
                            f"bool for a binary evaluator; got {type(value).__name__}"
                        ),
                    )
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].evaluator_results[{ev_id!r}].value must be a "
                            f"number for a rating evaluator; got {type(value).__name__}"
                        ),
                    )
                scale_min, scale_max = _scale_bounds(version.get("output_config"))
                if scale_min is not None and not (scale_min <= value <= scale_max):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].evaluator_results[{ev_id!r}].value {value} is "
                            f"outside this evaluator's scale of {scale_min} to {scale_max}"
                        ),
                    )

            stored: Dict[str, Any] = {"value": value}
            reasoning = raw.get("reasoning")
            if reasoning:
                stored["reasoning"] = reasoning
            resolved.append(
                {
                    "index": idx,
                    "evaluator_id": ev_id,
                    "evaluator_version_id": version["uuid"],
                    "name": evaluator["name"],
                    "value": stored,
                }
            )
    return resolved


def _store_evaluator_results(
    task_uuid: str,
    ctx: OrgContext,
    resolved_results: List[Dict[str, Any]],
    item_uuid_by_index: Dict[int, str],
    payloads: List[Dict[str, Any]],
    metadatas: List[Optional[List[Dict[str, str]]]],
) -> Dict[str, Any]:
    """Store resolved scores as one evaluator-run job that is already finished.

    Call this only once the request can no longer roll itself back, or a
    failure later on leaves the job and its rows behind on a task whose items
    were removed. Returns the response fields, empty when there is nothing to
    store.
    """
    if not resolved_results:
        return {}
    scored_indexes = sorted({r["index"] for r in resolved_results})
    scored_item_ids = [item_uuid_by_index[i] for i in scored_indexes]
    # The scores arrived with the request, so there is no queue slot and no
    # runner. The `details` match what `start_evaluator_run` writes so every
    # reader of an evaluator-run job works on it unchanged.
    job_evaluators = list(
        {
            (r["evaluator_id"], r["evaluator_version_id"]): {
                "evaluator_id": r["evaluator_id"],
                "evaluator_version_id": r["evaluator_version_id"],
                "name": r["name"],
            }
            for r in resolved_results
        }.values()
    )
    eval_job_uuid = create_job(
        job_type=ANNOTATION_EVAL_JOB_TYPE,
        org_uuid=ctx.org_uuid,
        user_id=ctx.user_id,
        status=TaskStatus.DONE.value,
        details={
            "task_id": task_uuid,
            "evaluators": job_evaluators,
            "item_count": len(scored_item_ids),
            "item_ids": scored_item_ids,
            "completed_at": utc_now(),
        },
    )
    # Same frozen item snapshot every evaluator run carries, so the run still
    # reports the payloads that were scored after a later edit. A scored item
    # is always newly created (an existing name is refused), so the payload
    # sent is the payload stored.
    snapshot_eval_job_items(
        eval_job_uuid,
        [
            {"uuid": item_uuid_by_index[i], "payload": payloads[i], "metadata": metadatas[i]}
            for i in scored_indexes
        ],
    )
    create_evaluator_runs(
        [
            {
                "job_id": eval_job_uuid,
                "item_id": item_uuid_by_index[r["index"]],
                "evaluator_id": r["evaluator_id"],
                "evaluator_version_id": r["evaluator_version_id"],
                "value": r["value"],
                "status": "completed",
            }
            for r in resolved_results
        ]
    )
    return {
        "evaluator_result_count": len(resolved_results),
        "evaluator_run_job_id": eval_job_uuid,
    }


def _tool_calls_as_turns(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Output tool calls as OpenAI-format assistant and tool turns, so a reply
    item keeps the calls made before it in its conversation."""
    turns: List[Dict[str, Any]] = []
    for i, call in enumerate(tool_calls):
        call_id = f"output-tool-call-{i}"
        turns.append({
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": call["tool"],
                    "arguments": json.dumps(call.get("arguments") or {}, separators=(",", ":"), ensure_ascii=False),
                },
            }],
        })
        output = call.get("output")
        if output is not None:
            turns.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": output if isinstance(output, str) else json.dumps(output, separators=(",", ":"), ensure_ascii=False),
            })
    return turns


def _items_from_traces(
    task: Dict[str, Any], org_uuid: str, trace_ids: List[str]
) -> Tuple[List[AnnotationItemPayload], List[str]]:
    """One item per trace that has a reply or tool calls, and the IDs of the
    traces that have neither."""
    general = task["type"] == "llm-general"
    if task["type"] not in ("llm", "llm-general"):
        raise HTTPException(
            status_code=400,
            detail="Traces can only be added to llm and llm-general tasks",
        )
    traces = traces_or_404(org_uuid, trace_ids)
    wrong_kind = [
        t["uuid"] for t in traces if isinstance(t["input"], str) != general
    ]
    if wrong_kind:
        agent_kind = "basic agents" if general else "conversation agents"
        raise HTTPException(
            status_code=400,
            detail=f"This task takes traces from {agent_kind} only. These traces do not fit: {', '.join(wrong_kind)}",
        )

    evaluators = get_evaluators_for_annotation_task(task["uuid"])
    versions = get_evaluator_versions_by_uuids(
        [e["live_version_id"] for e in evaluators if e.get("live_version_id")]
    )
    declared = {
        e["uuid"]: names
        for e in evaluators
        if (names := [
            v["name"]
            for v in (versions.get(e.get("live_version_id") or "") or {}).get("variables") or []
        ])
    }
    sources_by_agent = {
        agent_id: agent_evaluator_sources(agent_id, list(declared))[0]
        for agent_id in dict.fromkeys(t["agent_id"] for t in traces)
    } if declared else {}

    items: List[AnnotationItemPayload] = []
    skipped: List[str] = []
    unfit: List[str] = []
    for t in traces:
        output = t["output"] or {}
        response = output.get("response")
        tool_calls = output.get("tool_calls") or []
        tool_only = is_tool_call_trace(t)
        # The same blank characters is_tool_call_trace ignores.
        if (not tool_only and not (response or "").strip(" \t\n\r")) or (general and not t["input"].strip()):
            skipped.append(t["uuid"])
            continue
        # A trace turn stores any extra key, so its `file` is not one of ours.
        given = t["input"] if general else [
            {k: v for k, v in turn.items() if k != "file"}
            for turn in t["input"]
            if turn.get("role") != "system"
        ]
        given_key, reply_key = ("input", "output") if general else ("chat_history", "agent_response")
        if tool_only:
            item: Dict[str, Any] = {
                given_key: given,
                reply_key: "",
                "expected_tool_calls": [],
                "actual_tool_calls": tool_calls,
            }
        else:
            sources = sources_by_agent.get(t["agent_id"], {})
            item = {
                given_key: given if general else given + _tool_calls_as_turns(tool_calls),
                reply_key: response,
                "evaluator_variables": {
                    ev_id: {
                        name: (
                            trace_variable_value(t, source)
                            if (source := sources.get(ev_id, {}).get(name))
                            else None
                        ) or ""
                        for name in names
                    }
                    for ev_id, names in declared.items()
                },
            }
        metadata = list(t["metadata"] or [])
        metadata += [
            {"key": key, "value": t[key]}
            for key in ("conversation_id", "message_id")
            if t[key]
        ]
        if t["labels"]:
            metadata.append({"key": "labels", "value": ", ".join(t["labels"])})
        try:
            items.append(AnnotationItemPayload.model_validate({
                "payload": {"name": t["uuid"], **item},
                "metadata": metadata[:MAX_METADATA_ENTRIES],
            }))
        except ValidationError as e:
            unfit.append(f'{t["uuid"]} ({e.errors()[0]["msg"]})')
    if unfit:
        raise HTTPException(
            status_code=400,
            detail=f"These traces cannot be turned into labelling items: {', '.join(unfit)}",
        )
    if not items:
        raise HTTPException(
            status_code=400,
            detail="None of these traces has anything to label",
        )
    return items, skipped


@router.post("/{task_uuid}/items", response_model=BulkCreateItemsResponse, response_model_exclude_none=True, summary="Bulk create items", tags=["Public API"])
def bulk_create_items(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: BulkItemsRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Bulk-create annotation items in a task, optionally seeding human annotations"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    skipped_trace_ids: Optional[List[str]] = None
    if payload.trace_ids is not None:
        payload.items, skipped_trace_ids = _items_from_traces(
            task, ctx.org_uuid, payload.trace_ids
        )
    if not payload.items:
        raise HTTPException(status_code=400, detail="items must be non-empty")

    payloads = [it.payload.model_dump(exclude_none=True) for it in payload.items]
    metadatas = [it.model_dump()["metadata"] for it in payload.items]
    _check_item_payloads(task["type"], payloads, ctx.org_uuid)
    names_in_batch = [p["name"] for p in payloads]
    if len(names_in_batch) != len(set(names_in_batch)):
        seen: set = set()
        dupes = sorted({n for n in names_in_batch if n in seen or seen.add(n)})  # type: ignore[func-returns-value]
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ITEM_NAME_DUPLICATE_IN_REQUEST",
                "message": f"Duplicate `payload.name` value(s) within request: {dupes}",
                "conflicting_names": dupes,
            },
        )
    existing_name_to_uuid: Dict[str, str] = {}
    if task.get("item_count", 0) > 0:
        existing_items = get_annotation_items_for_task(task_uuid)
        existing_name_to_uuid = {
            it["payload"]["name"]: it["uuid"]
            for it in existing_items
            if isinstance(it.get("payload"), dict) and it["payload"].get("name")
        }
    # matched_existing: request index → UUID of the pre-existing item with
    # the same payload.name.
    matched_existing: Dict[int, str] = {
        i: existing_name_to_uuid[p["name"]]
        for i, p in enumerate(payloads)
        if p["name"] in existing_name_to_uuid
    }

    # An existing item keeps its stored payload and ignores the one sent here,
    # so a score would end up describing text the item does not hold. Refuse
    # instead, which also keeps every scored item newly created.
    scored_conflicts = sorted(
        payloads[i]["name"]
        for i in matched_existing
        if payload.items[i].evaluator_results is not None
    )
    if scored_conflicts:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ITEM_NAME_CONFLICT_WITH_EVALUATOR_RESULTS",
                "message": (
                    f"`payload.name` already exists in this task, and an item "
                    f"that already exists cannot take `evaluator_results`: "
                    f"{scored_conflicts}. Send the scores under a new name, or "
                    f"drop `evaluator_results` from these items."
                ),
                "conflicting_names": scored_conflicts,
            },
        )

    items_with_annotations = [
        it for it in payload.items if it.annotations is not None
    ]
    if items_with_annotations and not payload.annotator_id:
        raise HTTPException(
            status_code=400,
            detail="annotator_id is required when any item carries `annotations`",
        )

    # Reject name conflicts only when no annotations are being supplied.
    # When annotations are present, existing items are folded into the new
    # job instead (see below).
    if matched_existing and not items_with_annotations:
        conflicts = sorted(payloads[i]["name"] for i in matched_existing)
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ITEM_NAME_CONFLICT",
                "message": f"`payload.name` already exists in this task: {conflicts}",
                "conflicting_names": conflicts,
            },
        )

    if any(is_tool_call_row({"payload": p}) for p in payloads):
        ensure_tool_call_evaluator_on_tasks(
            ctx.org_uuid, [task_uuid], has_tool_call_items=True
        )
    # After the link above, so a batch of tool calls is enough on its own.
    task_evaluators = get_evaluators_for_annotation_task(task_uuid)
    if not task_evaluators:
        raise HTTPException(
            status_code=400,
            detail="Link at least one evaluator to this task before adding items",
        )

    annotator: Optional[Dict[str, Any]] = None
    linked_evaluator_ids: set = set()
    if items_with_annotations:
        annotator = get_annotator(payload.annotator_id)
        if not annotator or annotator.get("org_uuid") != ctx.org_uuid:
            # 404 (not 403) — avoid leaking existence
            raise HTTPException(status_code=404, detail="Annotator not found")
        linked_evaluator_ids = {e["uuid"] for e in task_evaluators}
        # The labelling form draws a button only for the scores on a rating's
        # live scale, so any other stored score would look unanswered.
        rating_options = {
            e["uuid"]: sorted(
                point["value"]
                for point in (e["output_config"] or {}).get("scale") or []
                if isinstance(point.get("value"), (int, float))
            )
            for e in _enrich_evaluators_with_live_version(task_evaluators)
            if e.get("output_type") == "rating"
        }
        for idx, it in enumerate(items_with_annotations):
            if not isinstance(it.annotations, dict):
                raise HTTPException(
                    status_code=400,
                    detail=f"items[{idx}].annotations must be an object keyed by evaluator UUID",
                )
            unknown = [
                ev_id
                for ev_id in it.annotations.keys()
                if ev_id not in linked_evaluator_ids
            ]
            if unknown:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Evaluator(s) not linked to this task: {unknown}. "
                        f"Link them via PUT /annotation-tasks/{task_uuid}/evaluators "
                        f"before seeding annotations."
                    ),
                )
            # Validate the value shape on every entry so a malformed dict
            # can't slip through and silently zero out of the agreement
            # aggregates (`annotation_metrics._extract_answer` only recognises
            # the keys `value`, `score`, `rating`, `label`, `binary`).
            # Bulk uploads are the only ingress path that doesn't go
            # through the public form's typed widget, so the canonical
            # check lives here.
            for ev_id, raw in it.annotations.items():
                if not isinstance(raw, dict):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].annotations[{ev_id!r}] must be an object "
                            f"like {{\"value\": <bool|number|string>, \"reasoning\"?: str}}; "
                            f"got {type(raw).__name__}"
                        ),
                    )
                if "value" not in raw:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].annotations[{ev_id!r}] is missing required key "
                            f"`value`. Use {{\"value\": <bool|number|string>, "
                            f"\"reasoning\"?: str}} for every output_type — binary uses a "
                            f"bool in `value`, rating uses a number. (The keys `pass`, "
                            f"`score`, `rating`, `label`, `binary` will round-trip on "
                            f"reads but won't count toward agreement aggregates.)"
                        ),
                    )
                options = rating_options.get(ev_id)
                value = raw["value"]
                if options and (isinstance(value, bool) or value not in options):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"items[{idx}].annotations[{ev_id!r}].value {value!r} is not an "
                            f"option of this evaluator. Use one of {options}"
                        ),
                    )

    # Resolve before any write so a bad score creates nothing, the same way a
    # name conflict does.
    resolved_results = _resolve_evaluator_results(task_uuid, payload.items, payloads)

    # Create only the items that don't already exist by name.
    new_uuids = create_annotation_items(
        task_uuid,
        [
            {"payload": payloads[i], "metadata": metadatas[i]}
            for i in range(len(payloads))
            if i not in matched_existing
        ],
    )

    # Build a per-request-index UUID map: new items get a freshly created
    # UUID; name-matched items reuse their existing UUID.
    new_uuid_iter = iter(new_uuids)
    item_uuid_by_index: Dict[int, str] = {
        i: matched_existing[i] if i in matched_existing else next(new_uuid_iter)
        for i in range(len(payload.items))
    }
    all_item_uuids = list(item_uuid_by_index.values())

    if items_with_annotations:
        # One synthesised job covers every item (new + existing), so the
        # annotator shows up exactly once in agreement aggregates per
        # bulk upload (rather than fragmenting across N tiny jobs).
        # Items without `annotations` are still included in the job's
        # snapshot — leaving their slots blank, which the auto-complete
        # check at job-status-time treats the same as a partial form.
        public_token = secrets.token_urlsafe(24)
        job_uuid = create_annotation_job(
            task_id=task_uuid,
            annotator_id=payload.annotator_id,
            item_uuids=all_item_uuids,
            public_token=public_token,
            status="pending",
            **_labelling_job_defaults(ctx.org_uuid),
        )
        # Re-validate every requested evaluator_id against the job's own
        # snapshot, not the pre-creation linked set. Concurrent
        # link/unlink between the upstream check and `create_annotation_job`
        # can shift the snapshot under us; without this gate we'd persist
        # annotations on slots the job doesn't own, polluting downstream
        # `annotations`-by-task reads. Same contract enforced by the
        # public-form upsert endpoint in `routers/public.py`.
        job_evaluators = get_evaluators_for_job(job_uuid)
        snapshot_evaluator_ids = {ev["uuid"] for ev in job_evaluators}
        snapshot_mismatch: List[str] = []
        for it in payload.items:
            if not it.annotations:
                continue
            for evaluator_id in it.annotations.keys():
                if evaluator_id not in snapshot_evaluator_ids:
                    snapshot_mismatch.append(evaluator_id)
        if snapshot_mismatch:
            # Roll back only the newly-created items and the job. Existing
            # items that were matched by name must not be soft-deleted.
            if new_uuids:
                try:
                    soft_delete_annotation_items(task_uuid, new_uuids)
                except Exception as e:
                    logger.warning(
                        f"[bulk-create-items] rollback: failed to soft-delete "
                        f"items {new_uuids} after snapshot mismatch: {e}"
                    )
            try:
                soft_delete_annotation_job(job_uuid)
            except Exception as e:
                logger.warning(
                    f"[bulk-create-items] rollback: failed to soft-delete "
                    f"job {job_uuid} after snapshot mismatch: {e}"
                )
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Evaluator(s) were unlinked from this task between "
                    f"validation and job creation: {sorted(set(snapshot_mismatch))}. "
                    f"Re-link them and retry, or drop them from the request. "
                    f"(The created items and job have been rolled back; "
                    f"safe to retry as-is.)"
                ),
            )
        any_annotation_written = False
        for i, it in enumerate(payload.items):
            if not it.annotations:
                continue
            item_uuid = item_uuid_by_index[i]
            for evaluator_id, value in it.annotations.items():
                upsert_annotation(
                    job_id=job_uuid,
                    item_id=item_uuid,
                    value=value,
                    evaluator_id=evaluator_id,
                )
                any_annotation_written = True
        items_fully_annotated = all(
            get_finished_items_by_job([job_uuid])[job_uuid].values()
        )
        if any_annotation_written and items_fully_annotated:
            update_annotation_job_status(
                job_uuid, status="completed", set_completed_at=True
            )
        elif any_annotation_written:
            # Partial fill: some slots filled, others left for the
            # annotator to finish via the public form. Mirror the public
            # upsert endpoint's "first save flips pending -> in_progress"
            # transition so status-based consumers (jobs list, dashboards)
            # don't see a job with real annotation data still labelled
            # `pending`.
            update_annotation_job_status(job_uuid, status="in_progress")
        return {
            "item_ids": all_item_uuids,
            "new_item_ids": new_uuids,
            "existing_item_ids": list(matched_existing.values()),
            "count": len(all_item_uuids),
            "annotation_job_id": job_uuid,
            **_store_evaluator_results(
                task_uuid, ctx, resolved_results, item_uuid_by_index, payloads, metadatas
            ),
        }

    return {
        "item_ids": new_uuids,
        "count": len(new_uuids),
        "skipped_trace_ids": skipped_trace_ids,
        **_store_evaluator_results(
            task_uuid, ctx, resolved_results, item_uuid_by_index, payloads, metadatas
        ),
    }


class ItemUpdatePayload(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the item to update",
        examples=[_EXAMPLE_ID],
    )
    payload: ItemPayload = Field(
        description="The item's new payload. It replaces the stored one. " + _ITEM_PAYLOAD_FIELDS,
        examples=_ITEM_PAYLOAD_EXAMPLES,
    )
    metadata: Optional[List[ItemMetadataEntry]] = Field(
        None,
        max_length=MAX_METADATA_ENTRIES,
        description="Key-value pairs stored with the item and shown beside it on the labelling form. Omit to leave the stored pairs as they are. Send an empty list to clear them",
    )


class BulkUpdateItemsRequest(BaseModel):
    updates: List[ItemUpdatePayload] = Field(
        description="The new payload for each item you're updating. Entries not in this task, or referencing deleted items, are skipped"
    )


@router.put("/{task_uuid}/items", response_model=BulkUpdateItemsResponse, summary="Bulk update items", tags=["Public API"])
def bulk_update_items(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: BulkUpdateItemsRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Bulk-update item payloads in a task"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    if not payload.updates:
        raise HTTPException(status_code=400, detail="updates must be non-empty")

    payloads = [u.payload.model_dump(exclude_none=True) for u in payload.updates]
    _check_item_payloads(task["type"], payloads, ctx.org_uuid)
    incoming_names = [(u.uuid, p["name"]) for u, p in zip(payload.updates, payloads)]
    names_in_batch = [n for _, n in incoming_names]
    if len(names_in_batch) != len(set(names_in_batch)):
        seen: set = set()
        dupes = sorted({n for n in names_in_batch if n in seen or seen.add(n)})  # type: ignore[func-returns-value]
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ITEM_NAME_DUPLICATE_IN_REQUEST",
                "message": f"Duplicate `payload.name` value(s) within request: {dupes}",
                "conflicting_names": dupes,
            },
        )
    updating_uuids = {item_uuid for item_uuid, _ in incoming_names}
    existing_items = get_annotation_items_for_task(task_uuid)
    names_set = set(names_in_batch)
    conflicts = [
        n
        for it in existing_items
        if it["uuid"] not in updating_uuids
        and isinstance(it.get("payload"), dict)
        for n in [it["payload"].get("name")]
        if n in names_set
    ]
    if conflicts:
        deduped = sorted(set(conflicts))
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ITEM_NAME_CONFLICT",
                "message": f"`payload.name` already exists in this task: {deduped}",
                "conflicting_names": deduped,
            },
        )
    try:
        updated_count = bulk_update_annotation_items(
            task_uuid,
            [
                {
                    "uuid": u.uuid,
                    "payload": p,
                    "metadata": u.model_dump()["metadata"],
                }
                for u, p in zip(payload.updates, payloads)
            ],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ensure_tool_call_evaluator_on_tasks(ctx.org_uuid, [task_uuid])
    return {"updated_count": updated_count}


def _resolve_target_item_ids(
    task_uuid: str,
    *,
    select_all: bool,
    item_ids: List[str],
    q: Optional[str],
    items: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Resolve the target item set for a bulk action that supports a
    `select_all` toggle.

    - `select_all=True`: returns every non-deleted item UUID in the task,
      optionally filtered by case-insensitive substring on `payload.name`
      (same field/match rule as the summary endpoint's `?q=`). The explicit
      `item_ids` list is ignored — `select_all` is the source of truth so
      stale checkboxes can't sneak through.
    - `select_all=False`: returns `item_ids` verbatim. `q` is ignored.

    Pass `items` to reuse an already-loaded task item list (avoids a second
    `get_annotation_items_for_task` round-trip). Omitted ⇒ fetched lazily and
    only when `select_all=True`.

    Returns the raw resolved list (may be empty). Callers decide whether
    "empty" is a 400 or a no-op in their context.
    """
    if not select_all:
        return list(item_ids)
    if items is None:
        items = get_annotation_items_for_task(task_uuid)
    if q and q.strip():
        needle = q.strip().lower()
        items = [
            it
            for it in items
            if isinstance((it.get("payload") or {}).get("name"), str)
            and needle in it["payload"]["name"].lower()
        ]
    return [it["uuid"] for it in items]


class BulkDeleteItemsRequest(BaseModel):
    item_ids: List[str] = Field(
        default=[],
        description="Item IDs to delete. **Required when `select_all=false`**. Ignored when `select_all=true`",
    )
    select_all: bool = Field(
        False,
        description="When `true`, target every item in the task and ignore `item_ids`. Set `q` to target only items whose name matches it",
    )
    q: Optional[str] = Field(
        None,
        description="Case-insensitive substring filter on `payload.name`. Applies only when `select_all=true`",
    )


@router.delete("/{task_uuid}/items", summary="Bulk delete items")
def bulk_delete_items(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: BulkDeleteItemsRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete items in a task, using explicit IDs or a select-all filter"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    target_ids = _resolve_target_item_ids(
        task_uuid,
        select_all=payload.select_all,
        item_ids=payload.item_ids,
        q=payload.q,
    )
    if not target_ids:
        raise HTTPException(
            status_code=400,
            detail=(
                "no items selected (provide item_ids, or select_all=true with "
                "a filter that matches at least one item)"
            ),
        )
    deleted_count = soft_delete_annotation_items(task_uuid, target_ids)
    return {"deleted_count": deleted_count}


@router.get("/{task_uuid}/items/{item_uuid}", summary="Get item")
def get_item(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    item_uuid: str = Path(
        description="Item in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Get one item in a task, flagged as a tool-call row or not"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    item = get_annotation_item(item_uuid)
    if not item or item.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Item not found")
    return sign_item_files([item])[0]


@router.get("/{task_uuid}/items/{item_uuid}/annotations", summary="List item annotations")
def list_item_annotations(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    item_uuid: str = Path(
        description="Item in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List human annotations for one item across every labelling job"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    item = get_annotation_item(item_uuid)
    if not item or item.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Item not found")
    return get_annotations_for_item(item_uuid)


# ============ Jobs ============


class CreateJobsRequest(BaseModel):
    annotator_ids: List[str] = Field(
        description="Annotator IDs to assign, creating one labelling job for each annotator. Must be in your workspace",
        examples=[[_EXAMPLE_ID]],
    )
    item_ids: List[str] = Field(
        default=[],
        description="Item IDs to assign. **Required when `select_all=false`**. Ignored when `select_all=true`",
    )
    select_all: bool = Field(
        False,
        description="When `true`, assign every item in the task and ignore `item_ids`. Set `q` to assign only items whose name matches it",
    )
    q: Optional[str] = Field(
        None,
        description="Case-insensitive substring filter on `payload.name`. Applies only when `select_all=true`",
    )
    evaluator_ids: Optional[List[str]] = Field(
        None,
        description="Subset of the task's linked evaluators to show in these jobs. Must be a subset of the current links, an empty list gives a 400. Applies to every annotator's job. Omit (`None`) to snapshot every linked evaluator",
        examples=[[_EXAMPLE_ID]],
    )
    comments_enabled: Optional[bool] = Field(
        None,
        description="When `true`, the labelling form lets the annotator leave a comment on each item. Omit to use the workspace's default",
    )
    show_rating_scores: Optional[bool] = Field(
        None,
        description="When `true`, the labelling form shows the score beside the name of each option on rating evaluators. `false` shows the name only. Omit to use the workspace's default",
    )
    reasoning_mode: Optional[ReasoningMode] = Field(
        None,
        description="How the labelling form treats the reasoning box on each judgement. `optional` shows it, `required` shows it and asks the annotator to fill it in, `hidden` leaves it out. Omit to use the workspace's default",
    )
    evaluator_reasoning_modes: Optional[Dict[str, ReasoningMode]] = Field(
        None,
        description="Map of evaluator ID to how the labelling form treats the reasoning box for that evaluator, with the same values as `reasoning_mode`. Every ID must be an evaluator on these jobs, otherwise you get a 400. An evaluator left out uses `reasoning_mode`",
        examples=[{_EXAMPLE_ID: "required"}],
    )


@router.get("/{task_uuid}/jobs", summary="List labelling jobs")
def list_task_jobs(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List labelling jobs for a task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    return get_jobs_for_task(task_uuid)


class LabellingJobCreated(BaseModel):
    uuid: str = Field(
        description="ID of the labelling job",
        examples=[_EXAMPLE_ID],
    )
    public_token: str = Field(
        description="Token that opens the annotator's labelling page without signing in",
        examples=["kO3n1xPq7sVbYcT2mA9eR4wZ1jD5hL8f"],
    )
    annotator_id: str = Field(
        description="ID of the annotator the job is assigned to",
        examples=[_EXAMPLE_ID],
    )
    annotator_name: str = Field(description="Name of the annotator the job is assigned to")
    item_ids: List[str] = Field(
        description="IDs of the items assigned to the annotator",
        examples=[[_EXAMPLE_ID]],
    )
    item_count: int = Field(description="How many items the annotator has to label")
    evaluator_ids: List[str] = Field(
        description="IDs of the evaluators the annotator scores each item on, in the order they are shown",
        examples=[[_EXAMPLE_ID]],
    )
    status: Literal["pending"] = Field(
        description="Status of the job right after you create it"
    )


class CreateJobsResponse(BaseModel):
    jobs: List[LabellingJobCreated] = Field(description="The jobs created, one for each annotator")
    count: int = Field(description="How many jobs were created")


@router.post("/{task_uuid}/jobs", response_model=CreateJobsResponse, summary="Create labelling jobs", tags=["Public API"])
def create_jobs(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: CreateJobsRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Assign items to annotators, creating one labelling job per annotator"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    if not payload.annotator_ids:
        raise HTTPException(
            status_code=400, detail="annotator_ids must be non-empty"
        )

    # Resolve the evaluator subset (if any) up front against the task's live
    # linked set. `None` ⇒ snapshot all (handled by create_annotation_job).
    evaluator_ids: Optional[List[str]] = None
    if payload.evaluator_ids is not None:
        if not payload.evaluator_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    "evaluator_ids must be non-empty when provided "
                    "(omit it to include every linked evaluator)"
                ),
            )
        linked_ids = {
            e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)
        }
        # Dedup; the snapshot itself is ordered by the task's position.
        evaluator_ids = list(dict.fromkeys(payload.evaluator_ids))
        unknown = [eid for eid in evaluator_ids if eid not in linked_ids]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"evaluator_ids not linked to this task: {unknown}",
            )
    if payload.evaluator_reasoning_modes:
        on_job_ids = (
            set(evaluator_ids)
            if evaluator_ids is not None
            else {e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)}
        )
        not_on_job = [
            eid for eid in payload.evaluator_reasoning_modes if eid not in on_job_ids
        ]
        if not_on_job:
            raise HTTPException(
                status_code=400,
                detail=f"evaluator_reasoning_modes ids not on these jobs: {not_on_job}",
            )
    target_ids = _resolve_target_item_ids(
        task_uuid,
        select_all=payload.select_all,
        item_ids=payload.item_ids,
        q=payload.q,
    )
    if not target_ids:
        raise HTTPException(
            status_code=400,
            detail=(
                "no items selected (provide item_ids, or select_all=true with "
                "a filter that matches at least one item)"
            ),
        )
    if len(target_ids) != len(set(target_ids)):
        # Duplicate item_ids would violate UNIQUE(job_id, item_id) on
        # annotation_job_items and surface as a 500. Surface as a clean 400.
        # `select_all` expansion can't produce dupes (it scans DISTINCT rows),
        # so this only fires on caller-supplied lists.
        seen: set = set()
        duplicates: List[str] = []
        for i in target_ids:
            if i in seen:
                duplicates.append(i)
            else:
                seen.add(i)
        raise HTTPException(
            status_code=400,
            detail=f"Duplicate item_ids in request: {sorted(set(duplicates))}",
        )

    # Validate annotators (all up front, before any insert).
    annotators_by_id: Dict[str, Dict[str, Any]] = {}
    for annotator_id in payload.annotator_ids:
        annotator = get_annotator(annotator_id)
        if not annotator or annotator.get("org_uuid") != ctx.org_uuid:
            raise HTTPException(
                status_code=404,
                detail=f"Annotator not found: {annotator_id}",
            )
        annotators_by_id[annotator_id] = annotator

    # Validate items (all must belong to this task). `select_all` expansion
    # is already scoped to this task, so this only fires on caller-supplied
    # lists — but the check stays for both paths to keep one error shape.
    valid_item_ids = {
        it["uuid"] for it in get_annotation_items_for_task(task_uuid)
    }
    invalid = [i for i in target_ids if i not in valid_item_ids]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"item_ids not in this task: {invalid}",
        )

    form_settings = _labelling_job_defaults(ctx.org_uuid)
    form_settings.update(
        payload.model_dump(include=set(form_settings), exclude_none=True)
    )

    jobs_created = []
    for annotator_id in payload.annotator_ids:
        public_token = secrets.token_urlsafe(24)
        job_uuid = create_annotation_job(
            task_id=task_uuid,
            annotator_id=annotator_id,
            item_uuids=target_ids,
            public_token=public_token,
            evaluator_ids=evaluator_ids,
            evaluator_reasoning_modes=payload.evaluator_reasoning_modes,
            **form_settings,
        )
        jobs_created.append(
            {
                "uuid": job_uuid,
                "public_token": public_token,
                "annotator_id": annotator_id,
                "annotator_name": annotators_by_id[annotator_id]["name"],
                "item_ids": target_ids,
                "item_count": len(target_ids),
                "evaluator_ids": get_evaluator_ids_for_job(job_uuid),
                "status": "pending",
            }
        )
    return {"jobs": jobs_created, "count": len(jobs_created)}


@router.get("/{task_uuid}/jobs/{job_uuid}", summary="Get labelling job")
def get_annotation_job_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="Labelling job in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Get one labelling job with its frozen item snapshot"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_annotation_job(job_uuid)
    if not job or job.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Job not found")
    job["items"] = sign_item_files(get_job_items(job_uuid))
    return job


class BulkDeleteJobsRequest(BaseModel):
    job_uuids: List[str] = Field(
        description="Labelling job IDs to delete. IDs not in this task, or already deleted, are skipped",
        examples=[[_EXAMPLE_ID]],
    )


@router.delete("/{task_uuid}/jobs", summary="Bulk delete labelling jobs")
def bulk_delete_annotation_jobs_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: BulkDeleteJobsRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete labelling jobs in a task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    if not payload.job_uuids:
        raise HTTPException(status_code=400, detail="job_uuids must be non-empty")
    deleted_count = bulk_soft_delete_annotation_jobs(task_uuid, payload.job_uuids)
    return {"deleted_count": deleted_count}


@router.delete("/{task_uuid}/jobs/{job_uuid}", summary="Delete labelling job")
def delete_annotation_job_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="Labelling job in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete one labelling job in a task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_annotation_job(job_uuid)
    if not job or job.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Job not found")
    if not soft_delete_annotation_job(job_uuid):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"message": "Annotation job deleted successfully"}


class AnnotationJobVisibilityRequest(BaseModel):
    is_public: bool = Field(
        description="`true` opts the job into a read-only public viewer link. `false` disables it"
    )


class AnnotationJobVisibilityResponse(BaseModel):
    is_public: bool = Field(description="Current public-viewer state after the toggle")
    view_token: Optional[str] = Field(
        None,
        description="Read-only viewer token for the public labelling job viewer. Present when public",
    )


@router.patch(
    "/{task_uuid}/jobs/{job_uuid}/visibility",
    response_model=AnnotationJobVisibilityResponse,
    summary="Update labelling job visibility",
)
def update_annotation_job_visibility_endpoint(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="Labelling job in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    body: AnnotationJobVisibilityRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Toggle a read-only public viewer link for a completed labelling job"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_annotation_job(job_uuid)
    if not job or job.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Job not found")

    if body.is_public and job.get("status") != "completed":
        raise HTTPException(
            status_code=400,
            detail="Only completed labelling jobs can be shared publicly.",
        )

    token_to_persist, token_to_return = compute_share_token_toggle(
        job,
        body.is_public,
        token_field="view_token",
        token_factory=lambda: secrets.token_urlsafe(24),
    )
    update_annotation_job_visibility(job_uuid, body.is_public, token_to_persist)
    return AnnotationJobVisibilityResponse(
        is_public=body.is_public, view_token=token_to_return
    )


# ============ Evaluator runs (run linked evaluators on all items) ============


class EvaluatorRunRequestEntry(BaseModel):
    evaluator_id: str = Field(
        min_length=36,
        max_length=36,
        description="Evaluator ID to run. Must be linked to the task",
        examples=[_EXAMPLE_ID],
    )
    evaluator_version_id: Optional[str] = Field(
        None,
        min_length=36,
        max_length=36,
        description="Evaluator version ID to run. Omit to use the evaluator's live version",
        examples=[_EXAMPLE_ID],
    )


class EvaluatorRunStartRequest(BaseModel):
    evaluators: List[EvaluatorRunRequestEntry] = Field(
        description=(
            "The evaluators to run. Each must be linked to the task. "
            "Items that none of the chosen evaluators can judge are left out, and so are evaluators "
            "that can judge none of the chosen items, so `item_count` and `evaluator_count` can be lower than what you sent"
        )
    )
    item_ids: List[str] = Field(
        default=[],
        description="Item IDs to run on. **Required when `select_all=false`**. Ignored when `select_all=true`",
    )
    select_all: bool = Field(
        False,
        description="When `true`, run on every item in the task. Set `q` to run only items whose name matches it",
    )
    q: Optional[str] = Field(
        None,
        description="Case-insensitive substring filter on `payload.name`. Applies only when `select_all=true`",
    )


@router.post("/{task_uuid}/evaluator-runs", response_model=EvaluatorRunLaunchResponse, summary="Run evaluators on items", tags=["Public API"])
def start_evaluator_run(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    payload: EvaluatorRunStartRequest = ...,
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Run evaluators on task items as a background job"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    if task.get("type") not in SUPPORTED_EVAL_TASK_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Evaluator runs are not supported for task type "
                f"{task.get('type')!r}. Supported: "
                f"{list(SUPPORTED_EVAL_TASK_TYPES)}."
            ),
        )
    if not payload.evaluators:
        raise HTTPException(status_code=400, detail="evaluators must be non-empty")

    all_items = get_annotation_items_for_task(task_uuid)
    if not all_items:
        raise HTTPException(status_code=400, detail="task has no items")

    # Resolve the item subset.
    #
    # `select_all=True` snapshots the live (q-filtered) set at submission
    # time. Storing the resolved UUIDs (instead of leaving null) ensures
    # recovery after a crash re-runs the same items the user originally
    # submitted, even if items were added or deleted in the meantime.
    if payload.select_all:
        target_ids = _resolve_target_item_ids(
            task_uuid,
            select_all=True,
            item_ids=[],
            q=payload.q,
            items=all_items,  # reuse the list already fetched above
        )
        if not target_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    "no items selected (select_all=true matched no items — "
                    "check the q filter)"
                ),
            )
        items_by_id = {it["uuid"]: it for it in all_items}
        items = [items_by_id[i] for i in target_ids]
    else:
        if not payload.item_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    "item_ids must be non-empty when select_all=false "
                    "(or pass select_all=true to run on every matching item)"
                ),
            )
        valid_ids = {it["uuid"] for it in all_items}
        invalid = [i for i in payload.item_ids if i not in valid_ids]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"item_ids not in this task: {invalid}",
            )
        # Preserve request order; drop accidental dupes.
        seen: set = set()
        ordered_subset_ids: List[str] = []
        for i in payload.item_ids:
            if i not in seen:
                seen.add(i)
                ordered_subset_ids.append(i)
        items_by_id = {it["uuid"]: it for it in all_items}
        items = [items_by_id[i] for i in ordered_subset_ids]

    linked = {
        e["uuid"] for e in get_evaluators_for_annotation_task(task_uuid)
    }
    requested = [e.dict() for e in payload.evaluators]
    try:
        resolved = _resolve_evaluator_dicts(requested, linked)
    except EvaluatorResolutionError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Rows no chosen evaluator pairs with never enter the run, and evaluators
    # no chosen row pairs with are not recorded as having run.
    fits = {
        it["uuid"]: evaluators_fitting_row(resolved, is_tool_call_row(it))
        for it in items
    }
    items = [it for it in items if fits[it["uuid"]]]
    item_ids_persisted = [it["uuid"] for it in items]
    if not items:
        raise HTTPException(
            status_code=400,
            detail=(
                "None of the selected evaluators fit the chosen items. "
                "Tool-call items need a tool-call evaluator, and every other "
                "item needs an evaluator that is not a tool-call evaluator."
            ),
        )
    paired = {ev["uuid"] for it in items for ev in fits[it["uuid"]]}
    if len(paired) < len(resolved):
        # Resolved again so the stored names are deduped over the kept
        # evaluators only, matching what a queued job resolves later.
        try:
            resolved = _resolve_evaluator_dicts(
                [r for r in requested if r["evaluator_id"] in paired], linked
            )
        except EvaluatorResolutionError as e:
            raise HTTPException(status_code=400, detail=str(e))

    enforce_max_rows_per_eval(ctx.org_uuid, len(items), "labelling_evaluator_run")

    # Validate item payload shape early so we 400 instead of failing async.
    try:
        build_dataset_for_task_type(
            task["type"],
            [it for it in items if not why_evaluators_cannot_run(it)],
            resolved,
        )
    except DatasetBuildError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Decide queue vs immediate start (shared eval queue with stt-eval/tts-eval).
    with job_slot(
        lambda: can_start_job(EVAL_JOB_TYPES, ctx.org_uuid)
    ) as initial_status:
        job_uuid = create_job(
            job_type=ANNOTATION_EVAL_JOB_TYPE,
            org_uuid=ctx.org_uuid,
            user_id=ctx.user_id,
            status=initial_status,
            details={
                "task_id": task_uuid,
                "evaluators": [
                    {
                        "evaluator_id": ev["uuid"],
                        "evaluator_version_id": ev["_evaluator_version_id"],
                        "name": ev["name"],
                    }
                    for ev in resolved
                ],
                "item_count": len(items),
                "item_ids": item_ids_persisted,
            },
        )
    # Snapshot the resolved item set onto the job so the runner reads
    # frozen payloads regardless of any subsequent edit / soft-delete on
    # the source `annotation_items` row. Order matches submission order
    # (preserved via the loop above) so reproducibility extends to the
    # exact byte sequence calibrate sees.
    snapshot_eval_job_items(job_uuid, items)

    if initial_status == TaskStatus.IN_PROGRESS.value:
        start_annotation_eval_job(
            job_uuid=job_uuid,
            task_uuid=task_uuid,
            user_id=ctx.user_id,
            evaluators_resolved=resolved,
            item_ids=item_ids_persisted,
        )
    return {
        "job_uuid": job_uuid,
        "status": initial_status,
        "evaluator_count": len(resolved),
        "item_count": len(items),
    }


def _enrich_runs_with_live_evaluator(
    runs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join each `evaluator_runs` row with the **current** evaluator metadata
    (name, description, output_type) so renames / description edits show up
    in API reads. The persisted `evaluator_id` and `evaluator_version_id`
    stay as the source of truth — we just bolt on a fresh `evaluator` block.

    For rating evaluators, the version's `output_config` rubric is also
    surfaced (along with derived `scale_min` / `scale_max`) so the FE can
    render the value against the right scale without a second roundtrip."""
    if not runs:
        return runs
    from llm_judge import _scale_bounds  # local to avoid cycle on module load

    eval_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    version_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    out: List[Dict[str, Any]] = []
    for run in runs:
        ev_id = run.get("evaluator_id")
        if ev_id and ev_id not in eval_cache:
            eval_cache[ev_id] = get_evaluator(ev_id)
        ev = eval_cache.get(ev_id) if ev_id else None
        version_id = run.get("evaluator_version_id")
        if version_id and version_id not in version_cache:
            version_cache[version_id] = get_evaluator_version(version_id)
        version = version_cache.get(version_id) if version_id else None
        enriched = dict(run)
        enriched["evaluator"] = (
            {
                "uuid": ev["uuid"],
                "name": ev.get("name"),
                "description": ev.get("description"),
                "output_type": ev.get("output_type"),
                "evaluator_type": ev.get("evaluator_type"),
                "data_type": ev.get("data_type"),
            }
            if ev
            else None
        )
        if version:
            output_config = version.get("output_config")
            scale_min, scale_max = _scale_bounds(output_config)
            enriched["evaluator_version"] = {
                "uuid": version["uuid"],
                "version_number": version.get("version_number"),
                "judge_model": version.get("judge_model"),
                "output_config": output_config,
                "scale_min": scale_min,
                "scale_max": scale_max,
            }
        else:
            enriched["evaluator_version"] = None
        out.append(enriched)
    return out


def _build_evaluators_block_for_eval_job(
    job_details: Optional[Dict[str, Any]],
    evaluator_runs_in_this_job: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build the top-level `evaluators[]` block returned alongside an
    evaluator-run job detail response. Mirrors the shape used by the
    labelling-job viewer (`GET /public/annotation-jobs/view/{token}`) so the
    FE can read `output_config.scale` from one consistent place across both
    surfaces. Each entry pins the evaluator-VERSION the job actually ran
    against (from `details.evaluators` snapshot), not the live version —
    rubric edits after the run don't retroactively rewrite what the run
    was measured by.

    Also seeds entries from the runs themselves so jobs predating the
    snapshot (legacy `details.evaluators` absent) still get a populated
    block.
    """
    from llm_judge import _scale_bounds, default_output_config  # local to avoid module-load cycle

    snapshot = (job_details or {}).get("evaluators") or []
    # Dedupe (evaluator_id, evaluator_version_id) slots across snapshot
    # and runs so legacy/snapshot-less jobs still emit one entry per pinned
    # version actually used.
    slots: List[tuple] = []
    seen: set = set()
    run_versions_by_evaluator: Dict[str, List[Optional[str]]] = {}
    for r in evaluator_runs_in_this_job or []:
        versions = run_versions_by_evaluator.setdefault(r.get("evaluator_id"), [])
        if r.get("evaluator_version_id") not in versions:
            versions.append(r.get("evaluator_version_id"))
    for entry in snapshot:
        if not isinstance(entry, dict):
            continue
        slot = (entry.get("evaluator_id"), entry.get("evaluator_version_id"))
        # Runs moved onto a workspace's own copy of a default evaluator kept
        # the template's version in their snapshot; show the version scored.
        run_versions = run_versions_by_evaluator.get(slot[0])
        if run_versions and slot[1] not in run_versions:
            slot = (slot[0], run_versions[0])
        if slot[0] and slot not in seen:
            seen.add(slot)
            slots.append(slot)
    for r in evaluator_runs_in_this_job or []:
        slot = (r.get("evaluator_id"), r.get("evaluator_version_id"))
        if slot[0] and slot not in seen:
            seen.add(slot)
            slots.append(slot)

    # Look up the slim snapshot name as a final fallback for soft-deleted
    # evaluators (get_evaluator filters deleted_at IS NULL).
    snapshot_name_by_uuid: Dict[str, str] = {}
    for entry in snapshot:
        if isinstance(entry, dict) and entry.get("evaluator_id"):
            snapshot_name_by_uuid.setdefault(
                entry["evaluator_id"], entry.get("name") or ""
            )

    eval_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    version_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    out: List[Dict[str, Any]] = []
    for ev_id, version_id in slots:
        if ev_id not in eval_cache:
            eval_cache[ev_id] = get_evaluator(ev_id)
        ev = eval_cache.get(ev_id)
        # If the evaluator was soft-deleted we still want a stub entry so
        # rows[] consumers can resolve the slot — otherwise the FE sees
        # `evaluator_id` references with no matching block entry. Fields
        # we can't recover (description, output_type, rubric) stay null.
        if version_id and version_id not in version_cache:
            version_cache[version_id] = get_evaluator_version(version_id)
        version = version_cache.get(version_id) if version_id else None
        output_config = version.get("output_config") if version else None
        # Apply the Correct/Wrong fallback for binary evaluators whose
        # pinned version has a null rubric — consistent with the other
        # evaluator-returning endpoints in this PR (evaluator detail,
        # versions list, summary, agent-test block builder).
        ev_output_type = ev.get("output_type") if ev else None
        if output_config is None:
            output_config = default_output_config(ev_output_type)
        scale_min, scale_max = _scale_bounds(output_config)
        out.append(
            {
                "uuid": ev_id,
                "name": (ev.get("name") if ev else None)
                or snapshot_name_by_uuid.get(ev_id),
                "description": ev.get("description") if ev else None,
                "output_type": ev.get("output_type") if ev else None,
                "evaluator_type": ev.get("evaluator_type") if ev else None,
                "data_type": ev.get("data_type") if ev else None,
                "evaluator_version_id": version_id,
                "version_number": (
                    version.get("version_number") if version else None
                ),
                "judge_model": version.get("judge_model") if version else None,
                "output_config": output_config,
                "scale_min": scale_min,
                "scale_max": scale_max,
                "variables": version.get("variables") if version else None,
                "deleted": ev is None,
            }
        )
    return out


def _strip_run_evaluator_blocks(
    runs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return the runs without the `evaluator` / `evaluator_version`
    blobs for each row. Callers surface that metadata via the top-level `evaluators[]`
    block instead, keyed by `(evaluator_id, evaluator_version_id)` on each
    run row."""
    if not runs:
        return runs
    return [
        {k: v for k, v in r.items() if k not in ("evaluator", "evaluator_version")}
        for r in runs
    ]


def _strip_details_evaluators(shaped: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the slim `evaluators` snapshot from `details` — promoted to the
    response's top-level `evaluators[]` block (with rubric)."""
    details = shaped.get("details")
    if isinstance(details, dict) and "evaluators" in details:
        shaped["details"] = {k: v for k, v in details.items() if k != "evaluators"}
    return shaped


def _shape_eval_job_for_response(job: Dict[str, Any]) -> Dict[str, Any]:
    """Adapt a generic-jobs row into the annotation-eval job response shape.
    Lifts task_id from `details` and exposes `error`/`completed_at` at the
    top level. Translates the internal `"done"` status (shared across every
    eval flow in the codebase) to `"completed"` for this feature's API."""
    out = dict(job)
    details = out.get("details") or {}
    out["task_id"] = details.get("task_id")
    out["completed_at"] = details.get("completed_at")
    results = out.get("results") or {}
    out["error"] = results.get("error") if isinstance(results, dict) else None
    if out.get("status") == "done":
        out["status"] = "completed"
    out["is_public"] = bool(out.get("is_public"))
    out["share_token"] = out.get("share_token")
    return out


@router.get("/{task_uuid}/evaluator-runs", summary="List evaluator runs")
def list_evaluator_run_jobs(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List evaluator-run jobs for a task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    jobs = get_generic_jobs_for_task(task_uuid, ANNOTATION_EVAL_JOB_TYPE)

    # Aggregate the per-job snapshots into one combined block so the FE
    # only needs to fetch evaluator/version metadata once per unique
    # (evaluator_id, evaluator_version_id) pair across the list.
    combined_snapshot: List[Dict[str, Any]] = []
    seen_slots: set = set()
    for j in jobs:
        for entry in (j.get("details") or {}).get("evaluators") or []:
            if not isinstance(entry, dict):
                continue
            slot = (entry.get("evaluator_id"), entry.get("evaluator_version_id"))
            if slot[0] and slot not in seen_slots:
                seen_slots.add(slot)
                combined_snapshot.append(entry)
    evaluators_block = _build_evaluators_block_for_eval_job(
        {"evaluators": combined_snapshot}, []
    )

    runs: List[Dict[str, Any]] = []
    for j in jobs:
        details = j.get("details") or {}
        status = j.get("status")
        if status == "done":
            status = "completed"
        row_evals = [
            {
                "evaluator_id": e.get("evaluator_id"),
                "evaluator_version_id": e.get("evaluator_version_id"),
            }
            for e in (details.get("evaluators") or [])
            if isinstance(e, dict) and e.get("evaluator_id")
        ]
        runs.append(
            {
                "uuid": j["uuid"],
                "status": status,
                "item_count": details.get("item_count"),
                "updated_at": j.get("updated_at"),
                "evaluators": row_evals,
            }
        )

    return {"evaluators": evaluators_block, "runs": runs}


def _human_agreement_for_run(
    task_uuid: str, evaluator_runs_in_this_job: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Build the `human_agreement` block returned alongside an evaluator-run
    job. Restricted to the (item_id, evaluator_id) pairs actually scored by
    THIS job's runs — annotations on items/evaluators not in the run are
    ignored even if present elsewhere on the task.

    Shape:
        {
          "evaluators": [
            { "evaluator_id": str, "evaluator_version_id": str|None,
              "agreement": float|None, "pair_count": int,
              "kappa": float|None, "kappa_type": str|None,
              "kappa_blank_reason": str|None, "chance_agreement": float|None,
              "item_count": int }
          ],
          "items": [
            { "item_id": str, "annotator_count": int,
              "evaluators": [{evaluator_id, agreement, pair_count}] }
          ]
        }

    `evaluators[].agreement` reuses `agreement_and_kappa_between_judge_and_annotators` —
    so it agrees with the task-level alignment block by construction.
    `items[]` only includes items where at least one human annotation exists
    on an evaluator that this job ran (no humans → no row, by design)."""
    if not evaluator_runs_in_this_job:
        return {"evaluators": [], "items": []}

    item_ids_in_this_job = {run["item_id"] for run in evaluator_runs_in_this_job if run.get("item_id")}
    evaluator_ids_in_this_job = list(
        {run["evaluator_id"] for run in evaluator_runs_in_this_job if run.get("evaluator_id")}
    )
    if not item_ids_in_this_job or not evaluator_ids_in_this_job:
        return {"evaluators": [], "items": []}

    # Constrain the read to this run's items and evaluators at the DB layer rather than
    # pulling the task's entire annotation history and filtering in
    # Python — on a large task, the run is a tiny window and the filter
    # would dominate request latency. `include_deleted_items=True`
    # preserves annotations on items soft-deleted AFTER this run
    # completed (the run's `evaluator_runs` rows survive item delete; the
    # human side has to survive too or the agreement number on the
    # run-detail view silently shrinks).
    annotations_on_this_jobs_items = get_annotations_for_slots(
        task_uuid,
        item_ids=list(item_ids_in_this_job),
        evaluator_ids=evaluator_ids_in_this_job,
        include_deleted_items=True,
    )

    # Per-evaluator aggregate (across every item this job touched).
    agreement_per_evaluator: List[Dict[str, Any]] = []
    # Pre-compute version pin per evaluator from the run rows so the FE can
    # show "agreement on evaluator X version Y vs humans" without an extra
    # lookup. A job runs one version per evaluator by construction.
    evaluator_id_to_version_id: Dict[str, Optional[str]] = {}
    for run in evaluator_runs_in_this_job:
        evaluator_id = run.get("evaluator_id")
        if evaluator_id and evaluator_id not in evaluator_id_to_version_id:
            evaluator_id_to_version_id[evaluator_id] = run.get("evaluator_version_id")
    rating_scales = rating_scales_for(annotations_on_this_jobs_items, evaluator_runs_in_this_job)
    for evaluator_id in evaluator_ids_in_this_job:
        agreement, pair_count, kappa_by_kind = agreement_and_kappa_between_judge_and_annotators(
            annotations_on_this_jobs_items, evaluator_runs_in_this_job, evaluator_id, rating_scales
        )
        # Items with at least one human annotation on this evaluator.
        item_count = len(
            {
                annotation["item_id"]
                for annotation in annotations_on_this_jobs_items
                if annotation.get("evaluator_id") == evaluator_id
            }
        )
        agreement_per_evaluator.append(
            {
                "evaluator_id": evaluator_id,
                "evaluator_version_id": evaluator_id_to_version_id.get(evaluator_id),
                "agreement": agreement,
                "pair_count": pair_count,
                **kappa_of_one_kind(kappa_by_kind),
                "item_count": item_count,
            }
        )

    # Per-item agreement, restricted to items that have at least one human
    # annotation on an evaluator this job ran. The whole point of this view
    # is "where do machines and humans disagree on this run" — items with
    # zero human signal contribute nothing.
    item_id_to_annotations: Dict[str, List[Dict[str, Any]]] = {}
    for annotation in annotations_on_this_jobs_items:
        item_id_to_annotations.setdefault(annotation["item_id"], []).append(annotation)
    item_id_to_evaluator_runs: Dict[str, List[Dict[str, Any]]] = {}
    for run in evaluator_runs_in_this_job:
        if run.get("item_id"):
            item_id_to_evaluator_runs.setdefault(run["item_id"], []).append(run)

    # Resolve annotator names once for every annotator that contributed to
    # any of the relevant items, so per-item entries can label each value.
    annotator_ids = sorted(
        {
            annotation.get("annotator_id")
            for annotation in annotations_on_this_jobs_items
            if annotation.get("annotator_id")
        }
    )
    annotator_id_to_annotator = (
        get_annotators_by_uuids(annotator_ids) if annotator_ids else {}
    )

    agreement_per_item: List[Dict[str, Any]] = []
    for item_id, annotations_on_this_item in item_id_to_annotations.items():
        agreement_on_this_item = agreement_on_item(
            annotations_on_this_item,
            item_id_to_evaluator_runs.get(item_id, []),
            evaluator_ids_in_this_job,
            rating_scales,
        )
        # Drop evaluators no annotator answered on this item, so the FE only
        # renders cells that actually compare to a human.
        evaluators_compared_with_annotators = [
            evaluator_agreement
            for evaluator_agreement in agreement_on_this_item.get("evaluators", [])
            if evaluator_agreement.get("pair_count")
        ]
        if not evaluators_compared_with_annotators:
            continue
        # Bucket the raw human annotations on this item by evaluator so the
        # FE can show every annotator's exact value alongside the agreement
        # number. Annotations are already filtered to the run's items and
        # evaluators.
        #
        # **Latest-wins per (evaluator, annotator)** — matches the summary
        # endpoint's semantics ([`task_summary`](annotation_tasks.py)). If
        # the same annotator labeled the same item and evaluator across multiple
        # annotation jobs, only the most recent submission surfaces in
        # `human_annotations[]`. Input is sorted by `updated_at ASC`
        # (`get_annotations_for_slots`), so dict-overwrite per
        # `(evaluator_id, annotator_id)` gives latest-wins.
        evaluator_and_annotator_to_latest_annotation: Dict[tuple, Dict[str, Any]] = {}
        for annotation in annotations_on_this_item:
            evaluator_id = annotation.get("evaluator_id")
            annotator_id = annotation.get("annotator_id")
            if not evaluator_id or not annotator_id:
                continue
            evaluator_and_annotator_to_latest_annotation[(evaluator_id, annotator_id)] = annotation

        evaluator_id_to_annotations: Dict[str, List[Dict[str, Any]]] = {}
        for (evaluator_id, annotator_id), annotation in evaluator_and_annotator_to_latest_annotation.items():
            annotator = annotator_id_to_annotator.get(annotator_id) if annotator_id else None
            stored_value = annotation.get("value")
            reasoning = (
                stored_value.get("reasoning")
                if isinstance(stored_value, dict)
                else None
            )
            evaluator_id_to_annotations.setdefault(evaluator_id, []).append(
                {
                    "annotation_id": annotation.get("uuid"),
                    "annotator_id": annotator_id,
                    "annotator_name": (
                        annotator.get("name") if annotator else None
                    ),
                    "job_id": annotation.get("job_id"),
                    "value": stored_value,
                    "reasoning": reasoning,
                    "updated_at": annotation.get("updated_at"),
                }
            )
        # Sort each evaluator's annotations deterministically (oldest first)
        # so the FE can render them in a stable order.
        for annotations_for_evaluator in evaluator_id_to_annotations.values():
            annotations_for_evaluator.sort(
                key=lambda annotation_entry: (
                    annotation_entry.get("updated_at") or "",
                    annotation_entry.get("annotation_id") or "",
                )
            )
        # Inline the raw annotations onto each evaluator block keyed by
        # evaluator_id, so the agreement cell and the underlying values
        # render together without an extra join on the FE.
        for evaluator_agreement in evaluators_compared_with_annotators:
            evaluator_agreement["human_annotations"] = evaluator_id_to_annotations.get(
                evaluator_agreement["evaluator_id"], []
            )
        agreement_per_item.append(
            {
                "item_id": item_id,
                "annotator_count": len(
                    {
                        annotation.get("annotator_id")
                        for annotation in annotations_on_this_item
                        if annotation.get("annotator_id")
                    }
                ),
                "evaluators": evaluators_compared_with_annotators,
            }
        )
    # Stable order: items in run-row order so the FE can scroll predictably.
    item_ids_in_run_order = list(
        dict.fromkeys(
            run["item_id"] for run in evaluator_runs_in_this_job if run.get("item_id")
        )
    )
    item_id_to_position = {
        item_id: position for position, item_id in enumerate(item_ids_in_run_order)
    }
    agreement_per_item.sort(
        key=lambda item_agreement: item_id_to_position.get(
            item_agreement["item_id"], len(item_id_to_position)
        )
    )

    return {"evaluators": agreement_per_evaluator, "items": agreement_per_item}


@router.get("/{task_uuid}/evaluator-runs/{job_uuid}", response_model=EvaluatorRunResponse, summary="Get evaluator run", tags=["Public API"])
def get_evaluator_run_job(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="The evaluator run to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Get one evaluator-run job with results and human-agreement summary"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_job(job_uuid, org_uuid=ctx.org_uuid)
    if (
        not job
        or job.get("type") != ANNOTATION_EVAL_JOB_TYPE
        or (job.get("details") or {}).get("task_id") != task_uuid
    ):
        raise HTTPException(status_code=404, detail="Job not found")
    shaped = _shape_eval_job_for_response(job)
    evaluator_runs_in_this_job = get_evaluator_runs_for_job(job_uuid)
    # Top-level evaluators[] mirrors the labelling-job viewer shape so the
    # FE reads `output_config.scale` from one consistent place across the
    # two surfaces. Each entry pins the version the job ran against.
    shaped["evaluators"] = _build_evaluators_block_for_eval_job(
        job.get("details"), evaluator_runs_in_this_job
    )
    _strip_details_evaluators(shaped)
    # Per-run `evaluator` / `evaluator_version` are intentionally NOT
    # surfaced here — `(evaluator_id, evaluator_version_id)` on each run
    # row keys back into the top-level evaluators[] block.
    shaped["runs"] = _strip_run_evaluator_blocks(evaluator_runs_in_this_job)
    shaped["human_agreement"] = _human_agreement_for_run(task_uuid, evaluator_runs_in_this_job)
    # Frozen item snapshot — what calibrate actually saw, regardless of
    # any post-submit edits / soft-deletes on the source annotation_items.
    # Empty for legacy jobs created before snapshotting (those will be
    # backfilled on first run; see annotation_eval_runner._run_job).
    # Snapshots freeze the raw S3 key, so old runs stay replayable — sign it
    # on read like every other annotation-item path.
    shaped["items"] = presign_annotation_items_audio(
        get_eval_job_items(job_uuid), task.get("type")
    )
    return shaped


@router.delete("/{task_uuid}/evaluator-runs/{job_uuid}", summary="Delete evaluator run")
def delete_evaluator_run_job(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="The evaluator run to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Soft-delete an evaluator-run job and its run results"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_job(job_uuid, org_uuid=ctx.org_uuid)
    if (
        not job
        or job.get("type") != ANNOTATION_EVAL_JOB_TYPE
        or (job.get("details") or {}).get("task_id") != task_uuid
    ):
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") == TaskStatus.IN_PROGRESS.value:
        raise HTTPException(
            status_code=400,
            detail=(
                "Cannot delete an in-progress evaluator-run job; wait for it "
                "to finish or fail before deleting."
            ),
        )
    soft_delete_job(job_uuid)
    runs_deleted = clear_evaluator_runs_for_job(job_uuid)
    # If we just deleted a queued job, nothing changed for the running set,
    # but draining is cheap and harmless if there's already capacity.
    try:
        try_start_queued_job(EVAL_JOB_TYPES)
    except Exception:
        pass
    return {"deleted_runs": runs_deleted}


class EvaluatorRunVisibilityRequest(BaseModel):
    is_public: bool = Field(
        description="`true` enables a public share link for the completed run. `false` disables it"
    )


class EvaluatorRunVisibilityResponse(BaseModel):
    is_public: bool = Field(description="Current public-sharing state after the toggle")
    share_token: Optional[str] = Field(
        None,
        description="Public share token for the run. Present when public",
    )


@router.patch(
    "/{task_uuid}/evaluator-runs/{job_uuid}/visibility",
    response_model=EvaluatorRunVisibilityResponse,
    summary="Update evaluator run visibility",
)
def update_evaluator_run_visibility(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    job_uuid: str = Path(
        description="The evaluator run to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    body: EvaluatorRunVisibilityRequest = ...,
    ctx: OrgContext = Depends(get_current_org),
):
    """Toggle public sharing for a completed evaluator-run job"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    job = get_job(job_uuid, org_uuid=ctx.org_uuid)
    if (
        not job
        or job.get("type") != ANNOTATION_EVAL_JOB_TYPE
        or (job.get("details") or {}).get("task_id") != task_uuid
    ):
        raise HTTPException(status_code=404, detail="Job not found")

    if body.is_public and job.get("status") != TaskStatus.DONE.value:
        raise HTTPException(
            status_code=400,
            detail="Only completed evaluator-run jobs can be shared publicly.",
        )

    token_to_persist, token_to_return = compute_share_token_toggle(
        job, body.is_public
    )
    update_job_visibility(job_uuid, body.is_public, token_to_persist)
    return EvaluatorRunVisibilityResponse(
        is_public=body.is_public, share_token=token_to_return
    )


@router.get("/{task_uuid}/items/{item_uuid}/evaluator-runs", summary="List item evaluator runs")
def list_item_evaluator_runs(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    item_uuid: str = Path(
        description="Item in the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """List evaluator runs for one item"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    item = get_annotation_item(item_uuid)
    if not item or item.get("task_id") != task_uuid:
        raise HTTPException(status_code=404, detail="Item not found")
    return _enrich_runs_with_live_evaluator(get_evaluator_runs_for_item(item_uuid))


# ============ Agreement (human-vs-human) ============


@router.get("/{task_uuid}/agreement", response_model=TaskAgreementResponse, summary="Get task agreement", tags=["Public API"])
def task_agreement(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    window: _DateWindow = Depends(),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
):
    """Get human-vs-human and human-vs-evaluator agreement metrics for a task"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    annotations = get_annotations_for_task(task_uuid)
    linked_evaluators = get_evaluators_for_annotation_task(task_uuid)
    live_evaluator_version_runs = keep_runs_from_live_versions_of(
        get_evaluator_runs_for_task(task_uuid), linked_evaluators
    )
    if window.active:
        item_ids, annotations = window.scope(
            get_annotation_items_for_task(task_uuid) if window.date_field == "row_added" else [],
            annotations,
        )
        live_evaluator_version_runs = [
            run for run in live_evaluator_version_runs if run.get("item_id") in item_ids
        ]

    agreement = agreement_response(
        annotations,
        live_evaluator_version_runs,
        linked_evaluators,
        rating_scales_for(annotations, live_evaluator_version_runs),
    )
    for evaluator_agreement in agreement["evaluators"]:
        evaluator_id = evaluator_agreement["evaluator_id"]
        evaluator_agreement["result"] = judge_answer_summary(live_evaluator_version_runs, evaluator_id)
        evaluator_agreement["human_result"] = annotator_answer_summary(annotations, evaluator_id)
    return {"task_id": task_uuid, **agreement}


@router.get("/{task_uuid}/summary", response_model=TaskSummaryResponse, summary="Get task summary", tags=["Public API"])
def task_summary(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    item_id: Optional[str] = Query(
        None,
        description="Filter rows to a single item. The full task-wide annotator union is still returned in `annotators`",
    ),
    live_only: bool = Query(
        False,
        description="When true, emit only one row for each (item, evaluator) pair using the evaluator's live version. Versions other than the live one that have runs are excluded",
    ),
    disagreement_only: bool = Query(
        False,
        description="When true, keep only rows where the evaluator disagreed with at least one annotator",
    ),
    window: _DateWindow = Depends(),
    ctx: OrgContext = Depends(get_org_jwt_or_api_key),
    search: _SummarySearch = Depends(),
    sort: _SummarySort = Depends(),
    pagination: PaginationParams = Depends(),
    projection: _SummaryProjection = Depends(),
):
    """Get a paginated summary table of items, evaluator runs, and human annotations for a task"""
    task = _ensure_owned_task(task_uuid, ctx.org_uuid)
    items = get_annotation_items_for_task(task_uuid)
    evaluators = get_evaluators_for_annotation_task(task_uuid)
    # Per-row view: latest run wins regardless of version, and per-row
    # `evaluator_agreement` compares annotators against THAT run. Aggregated
    # agreement (task-level / account-level) is the only place we restrict to
    # live-version runs — see `/annotation-tasks/{uuid}/agreement` and
    # `/annotation-agreement`.
    runs = get_evaluator_runs_for_task(task_uuid)
    annotations = get_annotations_for_task(task_uuid)

    # Optional single-item filter. Validate it belongs to the task before
    # narrowing so a bad id 404s instead of silently returning empty rows.
    if item_id is not None:
        if not any(it["uuid"] == item_id for it in items):
            raise HTTPException(
                status_code=404, detail="Item not found in this task"
            )
        items = [it for it in items if it["uuid"] == item_id]

    if window.active:
        window_item_ids, window_answers = window.scope(items, annotations)
        items = [it for it in items if it["uuid"] in window_item_ids]

    # Substring search on `payload.name` (the only required string field on
    # items — enforced by the items POST validator). Applied AFTER `item_id`
    # so a single-item lookup that also passes `q` still narrows correctly.
    # Mechanics live in `pagination.make_search_params`.
    items = search.apply(items)

    # `items` is the full in-scope set (task-wide or filtered by item_id/q).
    # scoped_item_ids / the annotator union / run_count read from it so the
    # top-level evaluators[] and annotators[] column headers stay stable across
    # pages. `total_items` and the slice are taken after the disagreement filter
    # below, so paging covers only the matching items.

    # Sort the in-scope items before pagination so paging is stable across
    # requests. Mechanics live in `pagination.make_sort_params`.
    #
    # Tiebreaker is the autoincrement `id`, NOT the default `uuid`. Reason:
    # `POST /annotation-tasks/{uuid}/items` bulk-inserts whole batches in a
    # single second, so `created_at` collides across the entire batch (sqlite
    # CURRENT_TIMESTAMP is second-resolution). A `uuid` tiebreaker would
    # shuffle the batch into arbitrary order; `id` preserves insertion order,
    # which matches `get_annotation_items_for_task`'s historical
    # `ORDER BY id DESC` and is what users actually expect after a bulk add.
    items = sort.apply(items, secondary_key="id")

    # Latest evaluator_run per (item, evaluator, version). One row in the
    # response per distinct version that has run, so re-running on a new
    # version doesn't hide the previous version's results.
    latest_run: Dict[tuple, Dict[str, Any]] = {}
    latest_run_rank: Dict[tuple, Tuple[bool, str]] = {}
    versions_by_evaluator: Dict[str, set] = {}
    # Total runs per evaluator across ALL versions, restricted to the items
    # currently in scope (honors `item_id` and `q`; ignores pagination so the
    # count reflects the full filtered scope, not just the current page).
    # Surfaced on each entry in the top-level `evaluators` list so the FE
    # can show the count even when `live_only=true` hides non-live version
    # rows.
    scoped_item_ids = {it["uuid"] for it in items}
    run_count_by_evaluator: Dict[str, int] = {}
    for r in runs:
        ev_id = r.get("evaluator_id")
        r_item_id = r.get("item_id")
        v_id = r.get("evaluator_version_id")
        if not ev_id or not r_item_id:
            continue
        if v_id:
            versions_by_evaluator.setdefault(ev_id, set()).add(v_id)
        # Only count runs that actually produced a label. Failed runs and
        # items the evaluator could not run on have no answer and would
        # otherwise inflate the count beyond what an annotator/FE would think
        # of as a "label".
        if r_item_id in scoped_item_ids and _extract_answer(r.get("value")) is not None:
            run_count_by_evaluator[ev_id] = (
                run_count_by_evaluator.get(ev_id, 0) + 1
            )
        # A re-run with no score must not blank an earlier one, matching
        # /agreement. Why an evaluator could not run is kept when it never
        # scored the item; a failed run is not kept at all.
        value = r.get("value")
        scored = _extract_answer(value) is not None
        if not scored and not (isinstance(value, dict) and value.get("skipped")):
            continue
        rank = (scored, r.get("completed_at") or r.get("created_at") or "")
        slot = (r_item_id, ev_id, v_id)
        if slot not in latest_run_rank or rank > latest_run_rank[slot]:
            latest_run[slot] = r
            latest_run_rank[slot] = rank

    # Always include the live version of each linked evaluator, even if it
    # hasn't run yet — that keeps a baseline "current version" row in the
    # table.
    for ev in evaluators:
        live_version_id = ev.get("live_version_id")
        if live_version_id:
            versions_by_evaluator.setdefault(ev["uuid"], set()).add(live_version_id)
        else:
            versions_by_evaluator.setdefault(ev["uuid"], set())

    # Latest annotation per (item, evaluator, annotator). Input is sorted by
    # updated_at ASC so overwrite gives latest-wins.
    latest_ann: Dict[tuple, Dict[str, Any]] = {}
    # Row-level (evaluator_id IS NULL) annotations carry per-(item, annotator)
    # free-text comments. Same latest-wins-on-updated_at semantics as
    # `latest_ann`, but crucially: a newer cleared/invalid comment ERASES an
    # older valid one. This matters when the same annotator has multiple
    # jobs on the same task — the unique row key is (job_id, item_id,
    # evaluator_id), so each job keeps its own row and a "clear" in the
    # newer job must not let the older job's "looks bad" survive in the
    # response. We read the string out of `value["comment"]` and treat
    # anything that isn't a non-empty string as a clear; this also guards
    # against future shape changes that would otherwise crash the response.
    # Built task-wide so the annotator union stays consistent with the
    # per-evaluator path — the per-item filter is applied later, only to
    # the response block.
    all_item_comments: Dict[str, Dict[str, str]] = {}
    # (item, annotator) -> reason.
    cannot_rate: Dict[tuple, str] = {}
    for a in annotations:
        annotator_id = a.get("annotator_id")
        ev_id = a.get("evaluator_id")
        a_item_id = a.get("item_id")
        if not annotator_id or not a_item_id:
            continue
        if ev_id is None:
            reason = cannot_rate_reason(a)
            if reason is not None:
                cannot_rate[(a_item_id, annotator_id)] = reason
            value = a.get("value")
            comment: Optional[str] = None
            if isinstance(value, dict):
                raw = value.get("comment")
                if isinstance(raw, str) and raw:
                    comment = raw
            if comment is not None:
                all_item_comments.setdefault(a_item_id, {})[annotator_id] = comment
            else:
                # Newer cleared/invalid comment wipes any older one so the
                # response reflects the annotator's latest intent.
                cells = all_item_comments.get(a_item_id)
                if cells is not None:
                    cells.pop(annotator_id, None)
                    if not cells:
                        all_item_comments.pop(a_item_id, None)
            continue
        latest_ann[(a_item_id, ev_id, annotator_id)] = a

    # The reader only returns judgements saved after a mark, so one still here
    # means the annotator went on to rate the item in a later job.
    for a_item_id, _, annotator_id in latest_ann:
        cannot_rate.pop((a_item_id, annotator_id), None)

    # Annotator union — those with ≥1 (item, evaluator) annotation, free-text
    # comment or item they could not rate anywhere in this task. Stays task-wide even when
    # `item_id` is set, matching the docstring contract. Stable ordering by
    # name then uuid. Single bulk lookup replaces the per-annotator
    # `get_annotator(aid)` round-trips.
    annotator_ids = list(
        {key[2] for key in latest_ann.keys()}
        | {aid for cells in all_item_comments.values() for aid in cells.keys()}
        | {aid for _, aid in cannot_rate}
    )
    annotator_rows = get_annotators_by_uuids(annotator_ids)
    annotators: List[Dict[str, Any]] = [
        {"uuid": a["uuid"], "name": a.get("name")}
        for a in annotator_rows.values()
    ]
    annotators.sort(key=lambda x: ((x.get("name") or "").lower(), x["uuid"]))

    if window.active:
        latest_ann = {
            (a["item_id"], a["evaluator_id"], a["annotator_id"]): a for a in window_answers
        }

    version_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    from llm_judge import _scale_bounds  # local to avoid module-load cycle

    def _version_meta(version_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not version_id:
            return None
        if version_id in version_cache:
            return version_cache[version_id]
        v = get_evaluator_version(version_id)
        if v:
            scale_min, scale_max = _scale_bounds(v.get("output_config"))
            meta = {
                "uuid": v["uuid"],
                "version_number": v.get("version_number"),
                "scale_min": scale_min,
                "scale_max": scale_max,
                "output_config": v.get("output_config"),
            }
        else:
            meta = None
        version_cache[version_id] = meta
        return meta

    def _rating_scale_of_version(version_id: Optional[str]) -> tuple:
        version = _version_meta(version_id) or {}
        return (version.get("scale_min"), version.get("scale_max"))

    def _scalar_and_reasoning(value: Any) -> tuple:
        if isinstance(value, dict):
            return value.get("value"), value.get("reasoning")
        return value, None

    def _version_row_keys(ev_id: str, live_version_id: Optional[str]) -> List[Optional[str]]:
        if live_only:
            # Single row per (item, evaluator) using the live version. If the
            # evaluator has no live version, emit a null-version placeholder
            # row so the evaluator stays visible (consistent with the
            # non-filtered behavior below).
            return [live_version_id] if live_version_id else [None]
        versions = list(versions_by_evaluator.get(ev_id, set()))
        if not versions:
            # Evaluator linked but has no live version and no runs anywhere.
            # Emit a single null-version row so the evaluator stays visible.
            return [None]
        # Stable ordering: live version first, then remaining versions by
        # version_number ascending (None last).
        def _sort_key(v_id: str) -> tuple:
            meta = _version_meta(v_id) or {}
            num = meta.get("version_number")
            return (0 if v_id == live_version_id else 1, num if num is not None else 1 << 30)
        return sorted(versions, key=_sort_key)

    # Shared agreement math for the row builder and the `disagreement_only`
    # pre-filter, so the paging count and the visible rows can't diverge.

    def _annotator_answers_on(item_uuid: str, evaluator_id: str) -> List[Any]:
        """Every annotator's latest answer to one item for one evaluator,
        skipping annotators who gave none."""
        annotator_answers: List[Any] = []
        for annotator in annotators:
            latest_annotation = latest_ann.get(
                (item_uuid, evaluator_id, annotator["uuid"])
            )
            if latest_annotation is None:
                continue
            answer = _extract_answer(latest_annotation.get("value"))
            if answer is not None:
                annotator_answers.append(answer)
        return annotator_answers

    def _judge_and_annotators_agreement(
        judge_stored_value: Any,
        annotator_answers: List[Any],
        version_id: Optional[str],
    ) -> Optional[float]:
        """Agreement between the judge and the annotators on one row of the
        table (one item, evaluator and version), or None when the judge gave
        no answer or no annotator did. Uses
        `judge_and_annotators_agreement_on_item`, the same as the task-level
        number, so the two endpoints stay consistent."""
        judge_answer = (
            _extract_answer(judge_stored_value)
            if judge_stored_value is not None
            else None
        )
        if judge_answer is None or not annotator_answers:
            return None
        agreement_total, pair_count = judge_and_annotators_agreement_on_item(
            judge_answer, annotator_answers, _rating_scale_of_version(version_id)
        )
        return _round_agreement(agreement_total / pair_count) if pair_count > 0 else None

    def _is_disagreement(agreement: Optional[float]) -> bool:
        """A row disagrees when the judge scored below perfect agreement.
        None (no judge answer / no annotator answers) is NOT a disagreement."""
        return agreement is not None and agreement < 1.0

    def _item_disagrees(item: Dict[str, Any]) -> bool:
        """True if any (evaluator, version) row on this item disagrees."""
        item_uuid = item["uuid"]
        for ev in evaluators:
            ev_id = ev["uuid"]
            live_version_id = ev.get("live_version_id")
            annotator_answers = _annotator_answers_on(item_uuid, ev_id)
            if not annotator_answers:
                continue
            for version_id in _version_row_keys(ev_id, live_version_id):
                run = latest_run.get((item_uuid, ev_id, version_id))
                judge_stored_value = run.get("value") if run else None
                if _is_disagreement(
                    _judge_and_annotators_agreement(judge_stored_value, annotator_answers, version_id)
                ):
                    return True
        return False

    # Filter items before slicing so `total` and paging cover the whole
    # disagreeing set, not just matches on the current page. The row-level
    # filter below then drops the agreeing rows within each surviving item.
    if disagreement_only:
        items = [it for it in items if _item_disagrees(it)]
    total_items = len(items)
    paged_items = items[pagination.offset : pagination.offset + pagination.limit]
    # Sign TTS audio once per page item; rows below reuse the same payload dict.
    presign_annotation_items_audio(paged_items, task.get("type"))

    rows: List[Dict[str, Any]] = []
    for item in paged_items:
        # Annotations are not version-scoped (the table has no
        # `evaluator_version_id`), so the same per-evaluator annotation cells
        # are reused across every version row for that (item, evaluator).
        for ev in evaluators:
            ev_id = ev["uuid"]
            live_version_id = ev.get("live_version_id")

            ann_cells: Dict[str, Optional[Dict[str, Any]]] = {}
            for annotator in annotators:
                a = latest_ann.get((item["uuid"], ev_id, annotator["uuid"]))
                if a is None:
                    ann_cells[annotator["uuid"]] = None
                    continue
                val, reasoning = _scalar_and_reasoning(a.get("value"))
                ann_cells[annotator["uuid"]] = {
                    "value": val,
                    "reasoning": reasoning,
                    "answered_at": _to_utc_iso(a.get("created_at")),
                }
            annotator_answers = _annotator_answers_on(item["uuid"], ev_id)

            annotator_agreement_on_row, annotator_pair_count_on_row = _mean_agreement_between_answers(
                annotator_answers, _rating_scale_of_version(live_version_id)
            )
            human_agreement = (
                _round_agreement(annotator_agreement_on_row)
                if annotator_pair_count_on_row > 0
                else None
            )

            for version_id in _version_row_keys(ev_id, live_version_id):
                run = latest_run.get((item["uuid"], ev_id, version_id))
                judge_stored_value = run.get("value") if run else None
                ev_value, ev_reasoning = _scalar_and_reasoning(judge_stored_value)
                version_meta = _version_meta(version_id)

                evaluator_agreement = _judge_and_annotators_agreement(
                    judge_stored_value, annotator_answers, version_id
                )

                rows.append(
                    {
                        "item_id": item["uuid"],
                        "item_added_at": _to_utc_iso(item.get("created_at")),
                        "payload": item.get("payload"),
                        "metadata": item["metadata"],
                        # Reference into the top-level `evaluators[]` block
                        # — name/description/output_type and the version's
                        # rubric (output_config, scale_min/max, is_live)
                        # live there, not duplicated on every row.
                        "evaluator_id": ev_id,
                        "evaluator_version_id": version_id,
                        "evaluator_value": ev_value,
                        "evaluator_value_name": _evaluator_value_name(
                            ev_value,
                            ev.get("output_type"),
                            (version_meta or {}).get("output_config"),
                        ),
                        "evaluator_reasoning": ev_reasoning,
                        "annotations": ann_cells,
                        "human_agreement": human_agreement,
                        "evaluator_agreement": evaluator_agreement,
                    }
                )

    # Drop the agreeing rows within the (already item-filtered) page.
    # `pagination.total` stays the item count; each item keeps ≥1 row.
    if disagreement_only:
        rows = [r for r in rows if _is_disagreement(r.get("evaluator_agreement"))]

    # Build the enriched top-level `evaluators[]` block — one entry per
    # linked evaluator with the per-version rubric inlined so the FE has
    # everything to render row labels without joining per-row metadata.
    from llm_judge import default_output_config

    evaluators_block: List[Dict[str, Any]] = []
    for ev in evaluators:
        ev_id = ev["uuid"]
        live_version_id = ev.get("live_version_id")
        version_ids = _version_row_keys(ev_id, live_version_id)
        versions_payload: List[Dict[str, Any]] = []
        live_version_index: Optional[int] = None
        for v_id in version_ids:
            if v_id is None:
                # Placeholder for evaluators with no live version + no runs
                # — keep the slot so the table can still render an empty
                # evaluator column.
                versions_payload.append(
                    {
                        "uuid": None,
                        "version_number": None,
                        "output_config": default_output_config(
                            ev.get("output_type")
                        ),
                        "scale_min": None,
                        "scale_max": None,
                        "is_live": False,
                    }
                )
                continue
            meta = _version_meta(v_id) or {}
            output_config = meta.get("output_config")
            if output_config is None:
                output_config = default_output_config(ev.get("output_type"))
            is_live = v_id == live_version_id
            if is_live:
                live_version_index = len(versions_payload)
            versions_payload.append(
                {
                    "uuid": v_id,
                    "version_number": meta.get("version_number"),
                    "output_config": output_config,
                    "scale_min": meta.get("scale_min"),
                    "scale_max": meta.get("scale_max"),
                    "is_live": is_live,
                }
            )
        evaluators_block.append(
            {
                "uuid": ev_id,
                "name": ev.get("name"),
                "description": ev.get("description"),
                "output_type": ev.get("output_type"),
                "evaluator_type": ev.get("evaluator_type"),
                "data_type": ev.get("data_type"),
                "live_version_id": live_version_id,
                "live_version_index": live_version_index,
                "versions": versions_payload,
                "run_count": run_count_by_evaluator.get(ev_id, 0),
            }
        )

    # Filter to surviving annotators (soft-deleted ones are dropped from
    # `annotators[]` by `get_annotators_by_uuids`, so emitting their UUIDs
    # in `item_comments` would create orphans the FE has no name for).
    # Scope is `paged_items` (NOT the broader `scoped_item_ids`) so the
    # comments block tracks the rows on the current page rather than
    # shipping comments for off-page items the FE wouldn't render. To
    # collect comments for the full filtered scope (e.g. CSV export),
    # request `?limit=<total>` — the cap is set high enough for that.
    paged_item_ids = {it["uuid"] for it in paged_items}
    surviving_annotator_ids = {a["uuid"] for a in annotators}
    item_comments: Dict[str, Dict[str, str]] = {}
    for cmt_item_id, cells in all_item_comments.items():
        if cmt_item_id not in paged_item_ids:
            continue
        surviving_cells = {
            aid: text
            for aid, text in cells.items()
            if aid in surviving_annotator_ids
        }
        if surviving_cells:
            item_comments[cmt_item_id] = surviving_cells

    cannot_rate_items: Dict[str, Dict[str, str]] = {}
    for (a_item_id, annotator_id), reason in cannot_rate.items():
        if a_item_id in paged_item_ids and annotator_id in surviving_annotator_ids:
            cannot_rate_items.setdefault(a_item_id, {})[annotator_id] = reason

    response: Dict[str, Any] = {
        "task_id": task_uuid,
        "task_type": task["type"],
        "evaluators": evaluators_block,
        "annotators": annotators,
        "rows": rows,
        "item_comments": item_comments,
        "cannot_rate_items": cannot_rate_items,
        "pagination": {
            "total": total_items,
            "limit": pagination.limit,
            "offset": pagination.offset,
        },
    }

    # `?compact` nulls the heavy fields in place; no-op otherwise.
    return projection.apply(response)


@router.delete("/{task_uuid}/evaluators/{evaluator_uuid}", summary="Unlink evaluator from task")
def unlink_evaluator_from_task(
    task_uuid: str = Path(
        description="Annotation task to act on",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    evaluator_uuid: str = Path(
        description="Evaluator to unlink from the task",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    ctx: OrgContext = Depends(get_current_org),
):
    """Unlink an evaluator from a task without changing existing job snapshots"""
    _ensure_owned_task(task_uuid, ctx.org_uuid)
    linked = get_evaluators_for_annotation_task(task_uuid)
    tool_call_ids = {e["uuid"] for e in linked if is_tool_call_evaluator(e)}
    if tool_call_ids == {evaluator_uuid} and any(
        is_tool_call_row(item) for item in get_annotation_items_for_task(task_uuid)
    ):
        raise HTTPException(
            status_code=400,
            detail="This task's tool call items need a tool call evaluator. Link another one before unlinking this one",
        )
    removed = remove_evaluator_from_annotation_task(task_uuid, evaluator_uuid)
    if not removed:
        raise HTTPException(
            status_code=404, detail="Evaluator is not linked to this task"
        )
    return {"message": "Evaluator unlinked from annotation task"}
