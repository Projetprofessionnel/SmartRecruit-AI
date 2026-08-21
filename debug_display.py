"""Debug : affiche la valeur de SHORTLIST_THRESHOLD et le résultat de _display_score."""
import os

print("ENV MATCHING_SHORTLIST_THRESHOLD =", os.getenv("MATCHING_SHORTLIST_THRESHOLD"))

from app.agents.matching.matcher import SHORTLIST_THRESHOLD

print("SHORTLIST_THRESHOLD (matcher) =", SHORTLIST_THRESHOLD)

from app.application.sourcing_matching.pipeline import _display_score

print("pipeline._display_score(0.55) =", _display_score(0.55))
print("pipeline._display_score(0.78) =", _display_score(0.78))
