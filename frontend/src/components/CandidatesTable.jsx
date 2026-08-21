import { useState, useEffect } from "react";

const API_BASE = "http://localhost:8081";

const STATUS_BADGE = {
  SOURCED: { label: "CV analysé", class: "bg-blue-50 text-blue-700 border-blue-200" },
  MATCHED: { label: "Profil sélectionné", class: "bg-cyan-50 text-cyan-700 border-cyan-200" },
  READY_FOR_INTERVIEW: { label: "Prêt pour l'entretien", class: "bg-amber-50 text-amber-700 border-amber-200" },
  INTERVIEW_COMPLETED: { label: "Entretien terminé", class: "bg-violet-50 text-violet-700 border-violet-200" },
  REJECTED_LOW_SCORE: { label: "Non retenu", class: "bg-red-50 text-red-700 border-red-200" },
  EVALUATED: { label: "Évalué", class: "bg-emerald-50 text-emerald-700 border-emerald-200" },
};

// La recommandation affichée est celle produite par le système
// (normalisée côté serveur : "A recruter" | "Revoir" | "Rejeter").
// Le frontend ne recalcule plus la décision depuis les scores : il affiche
// la décision réelle du système, stockée dans evaluation.decision / candidate.decision.
function getDecisionBadge(candidate) {
  const decision = (candidate.decision || "").trim();

  if (/recruter/i.test(decision))
    return { label: "À recruter", class: "bg-emerald-50 text-emerald-700 border-emerald-200" };
  if (/revoir/i.test(decision))
    return { label: "À revoir", class: "bg-amber-50 text-amber-700 border-amber-200" };
  if (/rejet|reject/i.test(decision))
    return { label: "Non retenu", class: "bg-red-50 text-red-700 border-red-200" };

  // Décision absente ou pas encore évalué
  return { label: "En attente", class: "bg-gray-50 text-gray-500 border-gray-200" };
}

// Un entretien est "terminé" dès qu'il est clôturé (en attente d'évaluation)
// ou évalué. Dans les deux cas, le bouton Visio disparaît.
function isInterviewOver(candidate) {
  return (
    candidate.decision_status === "INTERVIEW_COMPLETED" ||
    candidate.decision_status === "EVALUATED"
  );
}

// Le rapport n'est téléchargeable qu'une fois l'évaluation
// terminée (EVALUATED + scores disponibles).
function hasEvaluation(candidate) {
  return candidate.decision_status === "EVALUATED" && !!candidate.evaluation_scores;
}

export default function CandidatesTable() {
  const [candidates, setCandidates] = useState([]);
  const [filter, setFilter] = useState("all");

  // Chargement initial + vérification périodique des statuts.
  // Cela permet de voir en temps réel le passage
  // "Prêt pour l'entretien" → "Évalué" après qu'un candidat
  // a raccroché l'entretien et que le système a généré le rapport.
  useEffect(() => {
    let cancelled = false;

    const fetchCandidates = async () => {
      try {
        const res = await fetch(`${API_BASE}/candidats`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled && Array.isArray(data)) {
          setCandidates((prev) => {
            if (prev.length === 0) return data;
            // Fusion : les mises à jour en direct restent prioritaires, mais on réconcilie
            // avec l'état du serveur (statuts EVALUATED, scores, tokens).
            const map = new Map(prev.map((c) => [c._id || c.email, c]));
            for (const serverC of data) {
              const key = serverC._id || serverC.email;
              const existing = map.get(key);
              if (!existing) {
                map.set(key, serverC);
              } else if (
                serverC.decision_status === "EVALUATED" ||
                serverC.decision_status === "INTERVIEW_COMPLETED"
              ) {
                map.set(key, { ...existing, ...serverC });
              }
            }
            return Array.from(map.values());
          });
        }
      } catch {
        // Silencieux : la vérification retentera
      }
    };

    fetchCandidates();
    const interval = setInterval(fetchCandidates, 5000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    const onCandidateUpdate = (e) => {
      setCandidates((prev) => {
        const updated = e.detail;
        // Clé primaire : candidat_id. Repli sur email (pour les événements d'analyse).
        const key = updated.candidat_id || updated.email || updated._id;
        if (!key) {
          return [...prev, updated];
        }
        const idx = prev.findIndex(
          (c) => c.candidat_id === key || c.email === key || c._id === key
        );
        if (idx >= 0) {
          const next = [...prev];
          next[idx] = { ...next[idx], ...updated };
          return next;
        }
        return [...prev, updated];
      });
    };
    window.addEventListener("candidate:update", onCandidateUpdate);
    return () => window.removeEventListener("candidate:update", onCandidateUpdate);
  }, []);

  // Le rapport est désormais généré en PDF à la volée par le serveur
  // (GET /candidats/{candidat_id}/pdf-report, application/pdf).
  const handleDownloadReport = (candidatId) => {
    window.open(`${API_BASE}/candidats/${candidatId}/pdf-report`, "_blank");
  };

  const handleOpenVideoRoom = (token, candidatId) => {
    const roomUrl = `/room?token=${encodeURIComponent(token)}&candidat_id=${encodeURIComponent(candidatId)}`;
    window.open(roomUrl, "_blank", "width=1200,height=800");
  };

  const filteredCandidates =
    filter === "all"
      ? candidates
      : candidates.filter((c) => c.decision_status === filter);

  return (
    <div className="bg-white rounded-xl p-6 border border-gray-200 shadow-sm">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-indigo-50 flex items-center justify-center">
            <i className="fas fa-table text-indigo-600 text-sm" />
          </div>
          <h2 className="text-lg font-bold text-gray-900 tracking-tight">
            Candidats & Actions
          </h2>
        </div>
        <div className="flex items-center gap-2">
          <i className="fas fa-filter text-gray-400 text-xs" />
          <select
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            className="bg-gray-50 text-gray-700 text-sm border border-gray-200 rounded-lg px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 focus:border-indigo-300"
          >
            <option value="all">Tous</option>
            <option value="SOURCED">CV analysé</option>
            <option value="MATCHED">Profil sélectionné</option>
            <option value="READY_FOR_INTERVIEW">Prêt entretien</option>
            <option value="INTERVIEW_COMPLETED">Entretien terminé</option>
            <option value="REJECTED_LOW_SCORE">Non retenu</option>
            <option value="EVALUATED">Évalué</option>
          </select>
        </div>
      </div>

      {filteredCandidates.length === 0 ? (
        <div className="text-center py-12">
          <div className="w-14 h-14 rounded-full bg-gray-100 flex items-center justify-center mx-auto mb-4">
            <i className="fas fa-users text-gray-300 text-xl" />
          </div>
          <p className="text-gray-500 font-semibold">Aucun candidat traité pour le moment</p>
          <p className="text-gray-400 text-sm mt-1">
            Lancez un recrutement automatique pour voir les résultats ici
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto -mx-6">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-200">
                <th className="text-left py-3 px-6 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Nom
                </th>
                <th className="text-left py-3 px-2 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Email
                </th>
                <th className="text-left py-3 px-2 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Compatibilité
                </th>
                <th className="text-left py-3 px-2 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Statut
                </th>
                <th className="text-left py-3 px-2 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Recommandation
                </th>
                <th className="text-left py-3 px-6 text-[11px] font-bold text-gray-500 uppercase tracking-widest">
                  Actions
                </th>
              </tr>
            </thead>
            <tbody>
              {filteredCandidates.map((candidate) => {
                const decisionBadge = getDecisionBadge(candidate);
                const statutBadge = STATUS_BADGE[candidate.decision_status] || {
                  label: "En cours",
                  class: "bg-gray-50 text-gray-600 border-gray-200",
                };
                const scorePct = (candidate.matching_score * 100).toFixed(1);
                const reportReady = hasEvaluation(candidate);

                return (
                  <tr
                    key={candidate._id || candidate.email}
                    className="border-b border-gray-100 hover:bg-gray-50 transition-colors"
                  >
                    <td className="py-3.5 px-6">
                      <span className="font-semibold text-gray-900">
                        {candidate.nom}
                      </span>
                    </td>
                    <td className="py-3.5 px-2 text-gray-500">{candidate.email}</td>
                    <td className="py-3.5 px-2">
                      <span
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-bold ${
                          candidate.matching_score >= 0.6
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-red-50 text-red-700"
                        }`}
                      >
                        <i
                          className={`fas fa-${
                            candidate.matching_score >= 0.6 ? "arrow-up" : "arrow-down"
                          } text-[10px]`}
                        />
                        {scorePct}%
                      </span>
                    </td>
                    <td className="py-3.5 px-2">
                      <span
                        className={`inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold border ${statutBadge.class}`}
                      >
                        {statutBadge.label}
                      </span>
                    </td>
                    <td className="py-3.5 px-2">
                      <span
                        className={`inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold border ${decisionBadge.class}`}
                      >
                        {decisionBadge.label}
                      </span>
                    </td>
                    <td className="py-3.5 px-6">
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() =>
                            handleDownloadReport(candidate._id || candidate.email)
                          }
                          disabled={!reportReady}
                          className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                            reportReady
                              ? "bg-gray-100 hover:bg-gray-200 text-gray-700"
                              : "bg-gray-50 text-gray-300 cursor-not-allowed"
                          }`}
                          title={reportReady ? "Télécharger le rapport d'évaluation" : "Le rapport sera disponible après l'évaluation"}
                        >
                          <i className="fas fa-download" />
                          Rapport
                        </button>
                        {candidate.interview_token && !isInterviewOver(candidate) && (
                          <button
                            onClick={() =>
                              handleOpenVideoRoom(
                                candidate.interview_token,
                                candidate._id || candidate.email
                              )
                            }
                            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold bg-violet-50 hover:bg-violet-100 text-violet-700 transition-colors"
                          >
                            <i className="fas fa-video" />
                            Visio
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
