"""
Rétrocompatibilité : réexporte InterviewContext et load_interview_context
depuis le module canonique app.infrastructure.providers.context.

Ce fichier est conservé pour ne pas casser les imports existants.
"""

from app.infrastructure.providers.context import (  # noqa: F401
    InterviewContext,
    load_interview_context,
)
