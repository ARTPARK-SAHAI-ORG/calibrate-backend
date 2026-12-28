"""Manage workspaces and membership.

Create workspaces, update them, and add or remove members.
"""

import io
import tempfile
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Path, UploadFile
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Dict, List, Optional

from auth_utils import (
    OrgContext,
    get_current_user_id,
    get_org_jwt_or_api_key,
    is_superadmin_user,
)
from mailer import (
    MEMBER_ADDED_TEMPLATE,
    MEMBER_JOINED_TEMPLATE,
    WORKSPACE_INVITE_TEMPLATE,
    frontend_url,
    send_email,
)
from utils import (
    MemberRoleLiteral,
    ReasoningMode,
    get_s3_client,
    get_s3_output_config,
    org_logo_url,
    upload_file_to_s3,
)
from routers.org_limits import ensure_daily_message_limit_allowed
from db import (
    BRANDING_KEY,
    TALK_TO_AGENT_KEY,
    add_organization_member,
    add_organization_member_by_user_id,
    create_org_invite,
    create_organization,
    get_member_role,
    get_org_by_invite_token,
    get_org_invite,
    get_organization,
    get_user,
    list_organization_members,
    list_organizations_for_user,
    remove_organization_member,
    revoke_org_invite,
    update_organization,
)

router = APIRouter(prefix="/organizations", tags=["organizations"])
invites_router = APIRouter(prefix="/invites", tags=["organizations"])


_RUN_MODELS_IN_PARALLEL_DESCRIPTION = (
    "`true` runs the models of a comparison at the same time, `false` runs them "
    "one after another"
)


_SHOW_LIKELY_RANGES_DESCRIPTION = (
    "Whether results pages show the range each pass rate and score would "
    "likely fall in if the run were repeated"
)


class ModelBenchmarkingSettings(BaseModel):
    run_models_in_parallel: bool = Field(
        description=_RUN_MODELS_IN_PARALLEL_DESCRIPTION
    )
    show_likely_ranges: bool = Field(description=_SHOW_LIKELY_RANGES_DESCRIPTION)


_DEFAULT_MESSAGES_PER_DAY_DESCRIPTION = (
    "How many replies an agent's chat link may give in a day, counted from "
    "midnight UTC, for an agent that sets no number of its own. At most "
    "`max_chat_replies_per_day` from `GET /org-limits/me`"
)


class TalkToAgentSettings(BaseModel):
    default_messages_per_day: int = Field(
        description=_DEFAULT_MESSAGES_PER_DAY_DESCRIPTION, examples=[200]
    )


_COMMENTS_ENABLED_DESCRIPTION = (
    "Whether the labelling form lets the annotator leave a comment on each item"
)
_SHOW_RATING_SCORES_DESCRIPTION = (
    "Whether the labelling form shows the score beside the name of each option "
    "on rating evaluators"
)
_REASONING_MODE_DESCRIPTION = (
    "How the labelling form treats the reasoning box on each judgement. "
    "`optional` shows it, `required` shows it and asks the annotator to fill it "
    "in, `hidden` leaves it out"
)


MAX_WELCOME_HEADING_CHARS = 200
MAX_WELCOME_DESCRIPTION_CHARS = 20000
WELCOME_HEADING_DESCRIPTION = (
    "Heading of the welcome window an annotator sees on opening a labelling job"
)
WELCOME_DESCRIPTION_DESCRIPTION = (
    "Text of the welcome window, as HTML from a rich text editor"
)
SHOW_EXAMPLE_IMAGE_DESCRIPTION = (
    "Whether the welcome window shows the example picture of a labelling job"
)
_PRIMARY_COLOUR_DESCRIPTION = (
    "Main colour of the workspace's labelling job pages, as a hex code. "
    "`null` uses the Calibrate colour"
)


class LabellingJobsSettings(BaseModel):
    comments_enabled: bool = Field(description=_COMMENTS_ENABLED_DESCRIPTION)
    show_rating_scores: bool = Field(description=_SHOW_RATING_SCORES_DESCRIPTION)
    reasoning_mode: ReasoningMode = Field(description=_REASONING_MODE_DESCRIPTION)
    welcome_heading: Optional[str] = Field(
        description=f"{WELCOME_HEADING_DESCRIPTION}. `null` uses the default heading"
    )
    welcome_description: Optional[str] = Field(
        description=f"{WELCOME_DESCRIPTION_DESCRIPTION}. `null` uses the default text"
    )
    show_example_image: bool = Field(description=SHOW_EXAMPLE_IMAGE_DESCRIPTION)


class BrandingSettings(BaseModel):
    primary_colour: Optional[str] = Field(
        description=_PRIMARY_COLOUR_DESCRIPTION, examples=["#1A73E8"]
    )


class OrganizationSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_benchmarking: ModelBenchmarkingSettings = Field(
        description="How this workspace compares models"
    )
    talk_to_agent: TalkToAgentSettings = Field(
        description="How this workspace's agent chat links are limited"
    )
    labelling_jobs: LabellingJobsSettings = Field(
        description="What a new labelling job uses for each setting it is not given"
    )
    branding: BrandingSettings = Field(
        description="How this workspace's labelling job pages look"
    )


class ModelBenchmarkingSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_models_in_parallel: bool = Field(
        None,
        description=f"{_RUN_MODELS_IN_PARALLEL_DESCRIPTION}. Omit to leave it as it is",
    )
    show_likely_ranges: bool = Field(
        None,
        description=f"{_SHOW_LIKELY_RANGES_DESCRIPTION}. Omit to leave it as it is",
    )


class TalkToAgentSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_messages_per_day: int = Field(
        None,
        description=f"{_DEFAULT_MESSAGES_PER_DAY_DESCRIPTION}. Omit to leave it as it is",
        examples=[200],
    )


class LabellingJobsSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comments_enabled: bool = Field(
        None,
        description=f"{_COMMENTS_ENABLED_DESCRIPTION}. Omit to leave it as it is",
    )
    show_rating_scores: bool = Field(
        None,
        description=f"{_SHOW_RATING_SCORES_DESCRIPTION}. Omit to leave it as it is",
    )
    reasoning_mode: ReasoningMode = Field(
        None,
        description=f"{_REASONING_MODE_DESCRIPTION}. Omit to leave it as it is",
    )
    welcome_heading: Optional[str] = Field(
        None,
        max_length=MAX_WELCOME_HEADING_CHARS,
        description=f"{WELCOME_HEADING_DESCRIPTION}. Send `null` to use the default heading. Omit to leave it as it is",
    )
    welcome_description: Optional[str] = Field(
        None,
        max_length=MAX_WELCOME_DESCRIPTION_CHARS,
        description=f"{WELCOME_DESCRIPTION_DESCRIPTION}. Send `null` to use the default text. Omit to leave it as it is",
    )
    show_example_image: bool = Field(
        None,
        description=f"{SHOW_EXAMPLE_IMAGE_DESCRIPTION}. Omit to leave it as it is",
    )


class BrandingSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_colour: Optional[str] = Field(
        None,
        pattern=r"^#[0-9a-fA-F]{6}$",
        description=f"{_PRIMARY_COLOUR_DESCRIPTION}. Omit to leave it as it is",
        examples=["#1A73E8"],
    )


class OrganizationSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_benchmarking: Optional[ModelBenchmarkingSettingsUpdate] = Field(
        None,
        description="How this workspace compares models. Omit to leave the whole section as it is",
    )
    talk_to_agent: Optional[TalkToAgentSettingsUpdate] = Field(
        None,
        description="How this workspace's agent chat links are limited. Omit to leave the whole section as it is",
    )
    labelling_jobs: Optional[LabellingJobsSettingsUpdate] = Field(
        None,
        description="What a new labelling job uses for each setting it is not given. Omit to leave the whole section as it is",
    )
    branding: Optional[BrandingSettingsUpdate] = Field(
        None,
        description="How this workspace's labelling job pages look. Omit to leave the whole section as it is",
    )


class OrganizationResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="Workspace ID",
    )
    name: str = Field(description="Workspace display name")
    is_personal: bool = Field(
        description="`true` for your auto-created personal workspace, `false` for shared workspaces"
    )
    settings: OrganizationSettings = Field(
        description="This workspace's settings, every one of them filled in"
    )
    created_by_user_id: str = Field(
        min_length=36,
        max_length=36,
        description="ID of the user who created the workspace",
    )
    member_role: Optional[MemberRoleLiteral] = Field(
        None,
        description="Your role in this workspace",
    )
    logo_url: Optional[str] = Field(
        None,
        description="Address to download the workspace's logo from, valid for 12 hours",
    )
    created_at: str = Field(description="When the workspace was created (ISO 8601 UTC)")
    updated_at: str = Field(description="When the workspace was last updated (ISO 8601 UTC)")


def _org_response(org: Dict[str, Any], role: Optional[str] = None) -> OrganizationResponse:
    return OrganizationResponse(
        **{"member_role": role, **org}, logo_url=org_logo_url(org["settings"])
    )


class CreateOrganizationRequest(BaseModel):
    name: str = Field(..., min_length=1, description="Display name for the new workspace")


class UpdateOrganizationRequest(BaseModel):
    name: Optional[str] = Field(
        None, min_length=1, description="New display name for the workspace"
    )
    settings: Optional[OrganizationSettingsUpdate] = Field(
        None,
        description="Settings to change. Omit to leave every setting as it is",
    )


class AddMemberRequest(BaseModel):
    email: str = Field(
        ...,
        min_length=3,
        description="Email of the person to add. A stub account is created if they have not signed up yet",
    )


class InviteLinkResponse(BaseModel):
    token: str = Field(description="Token that identifies the invite link")
    created_at: str = Field(description="When the link was created (ISO 8601 UTC)")


class MemberResponse(BaseModel):
    user_id: str = Field(
        min_length=36,
        max_length=36,
        description="Member's user ID",
    )
    email: str = Field(description="Member's email address")
    first_name: str = Field(description="Member's given name")
    last_name: str = Field(description="Member's family name")
    role: MemberRoleLiteral = Field(
        description="Member's role in the workspace"
    )
    created_at: str = Field(description="When the member was added (ISO 8601 UTC)")


def _send_added_to_workspace_email(
    email: str, org_uuid: str, org_name: str, inviter: dict
) -> None:
    """Tell someone they are in. They are already a member, so the link lands
    them in the workspace; a signed-out reader is bounced to login and back."""
    send_email(
        to=email,
        template=WORKSPACE_INVITE_TEMPLATE,
        variables={
            "INVITER": _display_name(inviter),
            "WORKSPACE": org_name,
            "URL": f"{frontend_url()}/{org_uuid}/agents",
        },
    )


def _display_name(user: dict) -> str:
    return (
        f"{user.get('first_name') or ''} {user.get('last_name') or ''}".strip()
        or user.get("email")
        or ""
    )


def _email_owner(
    org_uuid: str,
    org_name: str,
    actor_id: str,
    template: str,
    member: dict,
    inviter: Optional[dict] = None,
) -> None:
    owner = next(
        (m for m in list_organization_members(org_uuid) if m["role"] == "owner"), None
    )
    if owner is None or owner["user_id"] == actor_id:
        return
    variables = {
        "MEMBER": _display_name(member),
        "WORKSPACE": org_name,
        "URL": f"{frontend_url()}/{org_uuid}/workspace-settings",
    }
    if inviter is not None:
        variables["INVITER"] = _display_name(inviter)
    send_email(to=owner["email"], template=template, variables=variables)


def _require_membership(org_uuid: str, user_id: str) -> str:
    """Resolve the caller's role in `org_uuid`, 404ing if not a member.

    Superadmin bypass: any existing workspace grants owner-level access.
    """
    role = get_member_role(org_uuid, user_id)
    if role is None:
        if is_superadmin_user(user_id) and get_organization(org_uuid) is not None:
            return "owner"
        raise HTTPException(status_code=404, detail="Organization not found")
    return role


class CurrentWorkspaceResponse(BaseModel):
    uuid: str = Field(
        min_length=36,
        max_length=36,
        description="Workspace ID. Put this at the front of a Calibrate web address to link straight to something in this workspace, as in `/<uuid>/tests`",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    )
    name: str = Field(description="Workspace display name")


@router.get(
    "/current",
    response_model=CurrentWorkspaceResponse,
    summary="Get the current workspace",
    tags=["Public API"],
)
def get_current_workspace(ctx: OrgContext = Depends(get_org_jwt_or_api_key)):
    """Get the workspace your API key belongs to"""
    org = get_organization(ctx.org_uuid)
    if org is None:
        raise HTTPException(status_code=404, detail="Organization not found")
    return CurrentWorkspaceResponse(uuid=org["uuid"], name=org["name"])


@router.get("", response_model=List[OrganizationResponse], summary="List workspaces")
def list_orgs(user_id: str = Depends(get_current_user_id)):
    """List every workspace you are an active member of"""
    return [_org_response(o) for o in list_organizations_for_user(user_id)]


@router.post("", response_model=OrganizationResponse, status_code=201, summary="Create workspace")
def create_org(
    request: CreateOrganizationRequest,
    user_id: str = Depends(get_current_user_id),
):
    """Create a new (non-personal) workspace with you as owner"""
    org_uuid = create_organization(name=request.name, owner_user_id=user_id)
    org = get_organization(org_uuid)
    return _org_response(org, "owner")


@router.patch("/{org_uuid}", response_model=OrganizationResponse, summary="Update workspace")
def update_org(
    org_uuid: str = Path(
        description="The workspace to update. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    request: UpdateOrganizationRequest = ...,
    user_id: str = Depends(get_current_user_id),
):
    """Update a workspace you belong to. Send only the fields you want to change"""
    role = _require_membership(org_uuid, user_id)
    fields = {
        k: v for k, v in request.model_dump(exclude_unset=True).items() if v is not None
    }
    if not fields:
        raise HTTPException(
            status_code=400,
            detail="Provide name or settings to update",
        )
    default = (fields.get("settings") or {}).get(TALK_TO_AGENT_KEY, {}).get(
        "default_messages_per_day"
    )
    if default is not None:
        ensure_daily_message_limit_allowed(default, org_uuid)
    update_organization(org_uuid, **fields)
    return _org_response(get_organization(org_uuid), role)


MAX_LOGO_BYTES = 5 * 1024 * 1024
MIN_LOGO_SIDE_PX = 100
_LOGO_EXTENSIONS = {"PNG": ".png", "JPEG": ".jpg"}


@router.post("/{org_uuid}/logo", response_model=OrganizationResponse, summary="Upload workspace logo")
def upload_org_logo(
    org_uuid: str = Path(
        description="The workspace to set the logo of. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    file: UploadFile = File(
        description="PNG or JPG, at most 5 MB and at least 100 by 100 pixels"
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Set the logo shown on the workspace's labelling job pages, replacing any logo it had"""
    role = _require_membership(org_uuid, user_id)
    data = file.file.read(MAX_LOGO_BYTES + 1)
    if len(data) > MAX_LOGO_BYTES:
        raise HTTPException(status_code=413, detail="Choose a PNG or JPG that is 5 MB or smaller")
    try:
        image = Image.open(io.BytesIO(data))
        extension = _LOGO_EXTENSIONS.get(image.format)
        size = image.size
        image.verify()
    except Exception:
        extension = None
    if extension is None:
        raise HTTPException(status_code=400, detail="Choose a PNG or JPG that is 5 MB or smaller")
    if min(size) < MIN_LOGO_SIDE_PX:
        raise HTTPException(
            status_code=400, detail="Choose a PNG or JPG that is at least 100 × 100 px"
        )

    path = f"org-logos/{org_uuid}/{uuid.uuid4()}{extension}"
    with tempfile.NamedTemporaryFile(suffix=extension) as temp:
        temp.write(data)
        temp.flush()
        upload_file_to_s3(get_s3_client(), temp.name, get_s3_output_config(), path)
    update_organization(org_uuid, settings={BRANDING_KEY: {"logo_path": path}})
    return _org_response(get_organization(org_uuid), role)


@router.delete("/{org_uuid}/logo", response_model=OrganizationResponse, summary="Delete workspace logo")
def delete_org_logo(
    org_uuid: str = Path(
        description="The workspace to remove the logo from. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Remove the workspace's logo, so its labelling job pages show none"""
    role = _require_membership(org_uuid, user_id)
    update_organization(org_uuid, settings={BRANDING_KEY: {"logo_path": None}})
    return _org_response(get_organization(org_uuid), role)


@router.get("/{org_uuid}/members", response_model=List[MemberResponse], summary="List members")
def list_members(
    org_uuid: str = Path(
        description="The workspace whose members to list. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """List members of a workspace you belong to"""
    _require_membership(org_uuid, user_id)
    return [MemberResponse(**m) for m in list_organization_members(org_uuid)]


@router.post(
    "/{org_uuid}/members",
    response_model=MemberResponse,
    status_code=201,
    summary="Add member",
)
def add_member(
    org_uuid: str = Path(
        description="The workspace to add a member to. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    request: AddMemberRequest = ...,
    user_id: str = Depends(get_current_user_id),
):
    """Add a member to a workspace as admin"""
    # Stub accounts are hydrated when the invitee signs up; they then see this workspace immediately.
    _require_membership(org_uuid, user_id)
    try:
        member = add_organization_member(
            org_uuid=org_uuid, email=request.email, role="admin"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    org_name = get_organization(org_uuid)["name"]
    inviter = get_user(user_id)
    _send_added_to_workspace_email(
        email=member["email"], org_uuid=org_uuid, org_name=org_name, inviter=inviter
    )

    # Re-read the full member row so the response has the joined user fields.
    for m in list_organization_members(org_uuid):
        if m["user_id"] == member["user_id"]:
            _email_owner(org_uuid, org_name, user_id, MEMBER_ADDED_TEMPLATE, m, inviter)
            return MemberResponse(**m)
    raise HTTPException(status_code=500, detail="Member not found after insert")


@router.delete("/{org_uuid}/members/{target_user_id}", status_code=204, summary="Remove member")
def remove_member(
    org_uuid: str = Path(
        description="The workspace to remove the member from. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    target_user_id: str = Path(
        description="The member to remove",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Remove a member from a workspace. Owners cannot be removed"""
    _require_membership(org_uuid, user_id)
    try:
        removed = remove_organization_member(org_uuid, target_user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not removed:
        raise HTTPException(status_code=404, detail="Member not found")
    return None


@router.get(
    "/{org_uuid}/invite-link",
    response_model=InviteLinkResponse,
    summary="Get invite link",
)
def get_invite_link(
    org_uuid: str = Path(
        description="The workspace whose invite link to read. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Get the invite link anyone can use to join a workspace you belong to"""
    _require_membership(org_uuid, user_id)
    invite = get_org_invite(org_uuid)
    if invite is None:
        raise HTTPException(status_code=404, detail="Invite link not found")
    return InviteLinkResponse(**invite)


@router.post(
    "/{org_uuid}/invite-link",
    response_model=InviteLinkResponse,
    status_code=201,
    summary="Create invite link",
)
def create_invite_link(
    org_uuid: str = Path(
        description="The workspace to create an invite link for. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Create an invite link that lets anyone with it join the workspace as admin"""
    # Replaces any existing link, so the address it had before stops working.
    _require_membership(org_uuid, user_id)
    invite = create_org_invite(org_uuid)
    if invite is None:
        raise HTTPException(status_code=404, detail="Organization not found")
    return InviteLinkResponse(**invite)


@router.delete(
    "/{org_uuid}/invite-link",
    status_code=204,
    summary="Delete invite link",
)
def delete_invite_link(
    org_uuid: str = Path(
        description="The workspace whose invite link to delete. You must be a member",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Delete the invite link for a workspace you belong to. Anyone who already joined stays a member"""
    _require_membership(org_uuid, user_id)
    revoke_org_invite(org_uuid)
    return None


@invites_router.post(
    "/{token}/accept",
    response_model=OrganizationResponse,
    summary="Accept invite",
)
def accept_invite(
    token: str = Path(
        description="Token from the invite link you were sent",
        examples=["f47ac10b-58cc-4372-a567-0e02b2c3d479"],
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Join the workspace an invite link points at, as admin"""
    org = get_org_by_invite_token(token)
    if org is None:
        raise HTTPException(status_code=404, detail="Invite not found")
    if add_organization_member_by_user_id(org["uuid"], user_id, role="admin"):
        _email_owner(
            org["uuid"], org["name"], user_id, MEMBER_JOINED_TEMPLATE, get_user(user_id)
        )
    return _org_response(org, get_member_role(org["uuid"], user_id))
