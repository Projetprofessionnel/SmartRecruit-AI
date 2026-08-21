"""Génère un PDF de démonstration réaliste pour vérification visuelle."""
from app.utils.pdf_generator import generate_candidate_pdf_report

payload = {
    "candidat_id": "65f0abcdef1234567890abcd",
    "nom": "Nouwezem Sorrel Berboss",
    "email": "sorrel.berboss@example.com",
    "competences": ["Python", "SQL", "Machine Learning", "Data Viz"],
    "decision_status": "VALIDATED",
    "matching_score": 0.87,
    "livekit_room": None,
    "evaluation": {
        "score_pertinence": 8.4,
        "score_clarte": 7.8,
        "score_coherence": 8.2,
        "score_maitrise_technique": 9.0,
        "score_soft_skills": 7.5,
        "score_argumentation": 8.6,
        "moyenne_generale": 8.25,
        "forces": [
            "Excellente maîtrise technique de Python et des bibliothèques data (pandas, scikit-learn).",
            "Réponses structurées avec des exemples concrets de projets.",
            "Bonne capacité à expliquer des concepts complexes simplement.",
        ],
        "faiblesses": [
            "Peu d'expérience avec les outils de déploiement MLOps (Docker, CI/CD).",
            "Communication parfois trop rapide sur les détails techniques.",
        ],
        "synthese": (
            "Candidat très solide pour le poste de Data Scientist. Sa maîtrise de la "
            "modélisation statistique et son expérience sur des projets de bout en bout "
            "le placent au-dessus du niveau attendu.\n\n"
            "Les points forts principaux sont la rigueur méthodologique, la clarté des "
            "explications et une capacité démontrée à transformer une problématique métier "
            "en solution data. Les axes d'amélioration restent marginaux et ne remettent "
            "pas en cause la recommandation."
        ),
        "decision": "A recruter",
        "decision_justification": (
            "Moyenne générale de 8.25/10, au-dessus du seuil de recrutement fixé à 7/10. "
            "Score de maîtrise technique exceptionnel (9/10) et argumentation cohérente "
            "tout au long de l'entretien. Les faiblesses identifiées sont compensables par "
            "de la formation interne en MLOps."
        ),
        "evaluations_detail": [
            {
                "question": "Présentez-vous et votre parcours.",
                "reponse": (
                    "Je suis data scientist avec 5 ans d'expérience. J'ai travaillé sur "
                    "des projets de scoring crédit et de détection de fraude, avec des "
                    "volumes de plusieurs millions de lignes."
                ),
                "scores": {},
                "commentaire": (
                    "Réponse claire et bien structurée, exemples chiffrés pertinents. "
                    "Le périmètre des responsabilités est bien délimité."
                ),
                "forces": ["Clarté", "Exemples concrets"],
                "faiblesses": [],
            },
            {
                "question": "Comment gérez-vous le déséquilibre de classes en classification ?",
                "reponse": (
                    "J'utilise généralement des métriques adaptées (precision/recall, AUC-PR) "
                    "plutôt que l'accuracy. Je compare aussi SMOTE et le weighting des classes, "
                    "puis je valide par cross-validation stratifiée."
                ),
                "scores": {},
                "commentaire": (
                    "Très bonne maîtrise des techniques de resampling et des métriques de "
                    "évaluation. La démarche de validation est rigoureuse."
                ),
                "forces": ["Maîtrise technique"],
                "faiblesses": [],
            },
            {
                "question": "Quelle est votre plus grande faiblesse ?",
                "reponse": (
                    "J'ai tendance à passer trop de temps sur le perfectionnement des "
                    "modèles plutôt que de déployer rapidement une première version. Je "
                    "travaille ce point avec des deadlines intermédiaires."
                ),
                "scores": {},
                "commentaire": (
                    "Réponse honnête avec une démarche d'amélioration concrète. Cohérent "
                    "avec l'ensemble de l'entretien."
                ),
                "forces": ["Introspection"],
                "faiblesses": ["Perfectionnisme"],
            },
        ],
        "date_entretien": "2026-08-20 14:30:00",
    },
    "generated_at": "2026-08-21T01:00:00.000Z",
}

pdf_bytes = generate_candidate_pdf_report(payload)
with open("rapport_demo.pdf", "wb") as fh:
    fh.write(pdf_bytes)
print("OK", len(pdf_bytes), "bytes")
