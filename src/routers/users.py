"""The signed-in user's own preferences, kept on the account so they follow
the user from one browser to another."""

import json
from typing import Annotated, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from auth_utils import get_current_user_id
from db import get_user_preferences, set_user_preferences

router = APIRouter(prefix="/users", tags=["users"])

MAX_PREFERENCES_BYTES = 64 * 1024

Theme = Literal["light", "dark", "device"]
FlagMap = Dict[Annotated[str, StringConstraints(min_length=1, max_length=200)], StrictBool]


class Preferences(BaseModel):
    """Everything stored for the user."""

    theme: Optional[Theme] = Field(
        description="Colour theme. `device` follows the device setting, and `null` means never chosen",
        examples=["dark"],
    )
    seen_tours: FlagMap = Field(
        description="Product tours by tour ID, `true` once the user finished or skipped it",
        examples=[{"agents": True}],
    )
    skip_welcome_defaults_question: FlagMap = Field(
        description="Labelling tasks by task ID, `true` when the user chose not to be asked again about storing welcome window defaults",
        examples=[{"3f2b9c1e-8a4d-4e7f-9b2a-1c5d6e7f8a9b": True}],
    )


class PreferencesUpdate(BaseModel):
    """Any subset of the preferences. Each map is merged key by key."""

    model_config = ConfigDict(extra="forbid")

    theme: Optional[Theme] = Field(
        None, description="New colour theme. `null` clears it", examples=["light"]
    )
    seen_tours: FlagMap = Field(
        default_factory=dict,
        description="Tours to set, by tour ID. Tours left out keep their value",
    )
    skip_welcome_defaults_question: FlagMap = Field(
        default_factory=dict,
        description="Labelling tasks to set, by task ID. Tasks left out keep their value",
    )


@router.get("/me/preferences", summary="Get my preferences", response_model=Preferences)
async def get_my_preferences(user_id: str = Depends(get_current_user_id)):
    """Get the signed-in user's preferences, with defaults for anything never set."""
    return get_user_preferences(user_id)


@router.patch("/me/preferences", summary="Update my preferences", response_model=Preferences)
async def update_my_preferences(
    payload: PreferencesUpdate, user_id: str = Depends(get_current_user_id)
):
    """Update some of the signed-in user's preferences and return all of them. The theme is replaced. Each map is merged key by key."""
    prefs = get_user_preferences(user_id)
    for key, value in payload.model_dump(exclude_unset=True).items():
        prefs[key] = {**prefs[key], **value} if isinstance(value, dict) else value
    if len(json.dumps(prefs)) > MAX_PREFERENCES_BYTES:
        raise HTTPException(status_code=413, detail="Preferences are too large to store")
    set_user_preferences(user_id, prefs)
    return prefs
