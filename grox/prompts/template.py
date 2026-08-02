from __future__ import annotations

from typing import Any


class _PromptTemplate:
    name: str = "LocalPrompt"
    text: str = "You are processing a text post for Grox."

    def render(self, params: dict[str, Any] | None = None) -> str:
        if not params:
            return self.text
        rendered_params = ", ".join(f"{key}={value}" for key, value in params.items())
        return f"{self.text}\n\nParameters: {rendered_params}"


class SpamSystemLowFollower(_PromptTemplate):
    text = (
        "Classify whether the reply is spam. Return JSON with decision and reason."
    )


class BangerMiniVlmScreenScore(_PromptTemplate):
    text = (
        "Score the post's quality from 0.0 to 1.0 for the initial banger screen. "
        "Return only a JSON object with quality_score, description, and tags."
    )


class PostSafetyDeluxe(_PromptTemplate):
    text = "Analyze post safety metadata and return the requested JSON object."


class ReplyScoringSystem(_PromptTemplate):
    text = (
        "Score reply quality from 0.0 to 3.0. Return only JSON with score and reason."
    )


class SafetyPtos(_PromptTemplate):
    text = (
        "Identify safety policy categories violated by this post. Return JSON with "
        "violatedPolicies."
    )


class ViolentMediaPolicy(_PromptTemplate):
    text = "Evaluate violent media policy. Return a safety policy JSON object."


class AdultContentPolicy(_PromptTemplate):
    text = "Evaluate adult content policy. Return a safety policy JSON object."


class SpamPolicy(_PromptTemplate):
    text = "Evaluate spam policy. Return a safety policy JSON object."


class IllegalAndRegulatedBehaviorsPolicy(_PromptTemplate):
    text = (
        "Evaluate illegal and regulated behaviors policy. Return a safety policy JSON "
        "object."
    )


class HateOrAbusePolicy(_PromptTemplate):
    text = "Evaluate hate or abuse policy. Return a safety policy JSON object."


class ViolentSpeechPolicy(_PromptTemplate):
    text = "Evaluate violent speech policy. Return a safety policy JSON object."


class SuicideOrSelfHarmPolicy(_PromptTemplate):
    text = "Evaluate suicide or self-harm policy. Return a safety policy JSON object."
