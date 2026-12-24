"""Parse posted prompts and explicit Plan mode settings."""

from __future__ import annotations

from typing import NamedTuple

from django.http import HttpRequest


class _MessageIntent(NamedTuple):
    prompt: str
    plan_mode: bool
    explicit_plan_mode: bool


def _message_intent(request: HttpRequest) -> _MessageIntent:
    prompt = request.POST.get("prompt", "").strip()
    plan_mode = request.POST.get("plan_mode", "").strip().lower() == "true"
    default_plan_mode = request.POST.get("default_plan_mode", "").strip().lower() == "true"
    explicit_plan_mode = (
        request.POST.get("plan_mode_explicit", "").strip().lower() == "true"
        or plan_mode != default_plan_mode
    )
    return _MessageIntent(prompt, plan_mode, explicit_plan_mode)
