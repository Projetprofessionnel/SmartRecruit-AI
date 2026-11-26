# Contribuer à SmartRecrut AI

Merci de contribuer. Ce projet traite des données de recrutement : ne versez ni clés API, ni secrets, ni CV ou données personnelles réelles dans vos changements ou vos fixtures de test.

## Branches

Créez votre branche depuis `main` avec l'un des préfixes suivants :

- `feat/description-courte` pour une fonctionnalité ;
- `fix/description-courte` pour une correction ;
- `docs/description-courte` pour la documentation ;
- `refactor/description-courte` pour une refactorisation ;
- `test/description-courte` pour les tests.

## Commits

Utilisez les Conventional Commits, par exemple `feat: add candidate export`, `fix: handle an empty transcript` ou `docs: clarify local setup`. Les types usuels sont `feat`, `fix`, `docs`, `refactor`, `test`, `chore` et `ci`.

Avant de pousser, installez les hooks et exécutez les vérifications disponibles :

```bash
pre-commit install
pre-commit run --all-files
pytest
cd frontend && npm run lint
```

## Pull requests

Ouvrez une Pull Request vers `main` en utilisant le modèle fourni. Décrivez le problème, la solution et les tests exécutés. Ajoutez ou adaptez les tests lorsque vous modifiez le comportement du pipeline, des routes API ou des schémas. Une modification du routage LangGraph doit couvrir les branches concernées. Ne publiez jamais une vulnérabilité ou des données personnelles dans une issue ou une PR.
