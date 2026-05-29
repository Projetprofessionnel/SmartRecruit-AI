-- Init SQL pour PostgreSQL (exécuté automatiquement au premier lancement)
-- Tables: candidats, evaluations

CREATE EXTENSION IF NOT EXISTS "pgcrypto"; -- Pour la génération des UUID si besoin

CREATE TABLE IF NOT EXISTS candidats (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  nom TEXT NOT NULL,
  email TEXT NOT NULL,
  telephone TEXT,
  cv_url TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Table pour stocker les scores IA après analyse
CREATE TABLE IF NOT EXISTS evaluations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  candidat_id UUID NOT NULL,
  date_entretien TIMESTAMPTZ NOT NULL,
  score_pertinence DOUBLE PRECISION NOT NULL,
  score_clarte DOUBLE PRECISION NOT NULL,
  score_coherence DOUBLE PRECISION NOT NULL,
  transcription_complete TEXT,
  commentaires_ia TEXT,
  CONSTRAINT evaluations_candidat_id_fkey
    FOREIGN KEY (candidat_id)
    REFERENCES candidats(id)
    ON DELETE CASCADE
    ON UPDATE CASCADE
);

-- Index utiles
CREATE INDEX IF NOT EXISTS idx_evaluations_candidat_id ON evaluations(candidat_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_date_entretien ON evaluations(date_entretien);

-- Table pour stocker les résultats du matching sémantique (JD -> CV/candidat)
-- On garde un enregistrement par candidat et par job description (jd_key).
-- (jd_key sert de clé stable pour éviter d’avoir des doublons si on retraite la même JD)
CREATE TABLE IF NOT EXISTS shortlists (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  jd_key TEXT NOT NULL,
  candidat_id UUID NOT NULL,
  score_cosinus DOUBLE PRECISION NOT NULL,
  nom_candidat TEXT,
  email_candidat TEXT,
  cv_url TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT shortlists_candidat_id_fkey
    FOREIGN KEY (candidat_id)
    REFERENCES candidats(id)
    ON DELETE CASCADE
    ON UPDATE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_shortlists_jd_key ON shortlists(jd_key);
CREATE INDEX IF NOT EXISTS idx_shortlists_candidat_id ON shortlists(candidat_id);
CREATE INDEX IF NOT EXISTS idx_shortlists_created_at ON shortlists(created_at);
