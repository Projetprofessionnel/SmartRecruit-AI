"""Debug script: inspect JD text and test skills extraction."""
import sys
sys.path.insert(0, ".")

from pathlib import Path
from app.agents.sourcing_agent import extract_text_from_pdf
from app.agents.matching_agent import _extract_skills_from_jd_text, _extract_skills_keyword_fallback

jd_path = Path("data/job_description/Fiche_de_poste_Data_Scientist.pdf")
text = extract_text_from_pdf(jd_path)

print("=== JD TEXT (first 1500 chars) ===")
print(text[:1500])
print(f"\n=== JD TEXT LENGTH: {len(text)} chars ===")

print("\n=== SECTION EXTRACTION ===")
skills_section = _extract_skills_from_jd_text(text) if "_extract_skills_keyword_fallback" not in text else []
print(f"Section-based: {len(skills_section)} skills")
print(skills_section[:15])

print("\n=== KEYWORD FALLBACK ===")
skills_kw = _extract_skills_keyword_fallback(text)
print(f"Keyword-based: {len(skills_kw)} skills")
print(skills_kw[:15])
