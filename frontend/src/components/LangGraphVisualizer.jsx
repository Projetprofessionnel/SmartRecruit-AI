import { useState, useEffect, useRef, useCallback } from "react";
import finMp3 from "../assets/fin.mp3";

const API_BASE = "http://localhost:8081";

const NODES = [
  { id: "node_sourcing", label: "Analyse des CV" },
  { id: "node_matching", label: "Sélection des profils" },
  { id: "node_prepare_interview", label: "Entretien vidéo" },
  { id: "node_evaluation", label: "Évaluation" },
];

const INITIAL_NODE_STATUS = {
  node_sourcing: "waiting",
  node_matching: "waiting",
  node_prepare_interview: "waiting",
  node_evaluation: "waiting",
};

const NODE_ICONS = {
  node_sourcing: "fas fa-file-alt",
  node_matching: "fas fa-code-compare",
  node_prepare_interview: "fas fa-video",
  node_evaluation: "fas fa-brain",
};

const STATUS_LABELS = {
  waiting: "En attente",
  running: "En cours...",
  runningBlue: "En cours...",
  completed: "Validé",
  rejected: "Rejeté",
  error: "Erreur",
};

// ─────────────────────────────────────────────────────────────────────
// Classes d'animation du stepper (définies dans index.css)
// ─────────────────────────────────────────────────────────────────────
function getStatusClasses(status) {
  switch (status) {
    case "runningBlue":
      return { dot: "running-blue", card: "running-blue", badge: "running-blue", text: "running-blue" };
    case "running":
      return { dot: "running", card: "running", badge: "running", text: "running" };
    case "completed":
      return { dot: "completed", card: "completed", badge: "completed", text: "completed" };
    case "rejected":
    case "error":
      return { dot: "error", card: "error", badge: "error", text: "error" };
    default:
      return { dot: "", card: "", badge: "", text: "" };
  }
}

// Ligne située SOUS le nœud `status` : se remplit progressivement
// quand l'étape passe à running (flow), passe au vert une fois complétée,
// devient rouge en cas d'erreur.
function getLineClass(status) {
  switch (status) {
    case "completed":
      return "complete";
    case "error":
    case "rejected":
      return "error";
    case "runningBlue":
      return "flow-blue";
    case "running":
      return "flow-amber";
    default:
      return "";
  }
}

// ─────────────────────────────────────────────────────────────────────
// Journal d'activité : "l'évaluation d'un entretien terminé doit se voir
// dans le journal". Le flux de suivi ne couvre que la phase de traitement
// (analyse des CV → sélection → entretiens). Les entretiens et leurs
// évaluations ont lieu PLUS TARD, donc ce composant interroge les
// candidats et l'état du système en arrière-plan pour détecter :
//   - entretien terminé → message "Entretien terminé pour X"
//   - évaluation faite  → message avec le rapport (moyennes + décision)
//   - tout est évalué   → carte "Évaluation" au vert (comme les autres)
// ─────────────────────────────────────────────────────────────────────

function getDecisionLabel(candidate) {
  if (!candidate.decision) return "En attente";
  return candidate.decision;
}

function getAverageScore(scores) {
  if (!scores) return null;
  const vals = [
    scores.score_pertinence,
    scores.score_clarte,
    scores.score_coherence,
    scores.score_maitrise_technique,
    scores.score_soft_skills,
    scores.score_argumentation,
  ];
  if (vals.some((v) => typeof v !== "number")) return null;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

export default function LangGraphVisualizer() {
  const [nodeStatus, setNodeStatus] = useState(INITIAL_NODE_STATUS);
  const [logs, setLogs] = useState([]);
  const [isConnected, setIsConnected] = useState(false);
  const [pipelineActive, setPipelineActive] = useState(false);
  const [evaluationActive, setEvaluationActive] = useState(false);
  const logEndRef = useRef(null);
  const abortRef = useRef(null);
  const sourcingTimerRef = useRef(null);
  const evalPollTimerRef = useRef(null);
  const loggedCompletedRef = useRef(new Set());
  const loggedEvaluatedRef = useRef(new Set());
  const finSoundPlayedRef = useRef(false);
  const finAudioRef = useRef(null);

  const addLog = useCallback((message, type = "info") => {
    const timestamp = new Date().toLocaleTimeString("fr-FR", {
      hour: "2-digit", minute: "2-digit", second: "2-digit",
    });
    setLogs((prev) => [...prev.slice(-199), { timestamp, message, type }]);
  }, []);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  const finishPipeline = useCallback(() => {
    setPipelineActive(false);
    setIsConnected(false);
    setEvaluationActive(false);
    window.dispatchEvent(new CustomEvent("pipeline:complete"));
  }, []);

  // ── Vérification des évaluations (entretiens terminés → messages + carte verte) ──
  const stopEvaluationPolling = useCallback(() => {
    if (evalPollTimerRef.current) {
      clearInterval(evalPollTimerRef.current);
      evalPollTimerRef.current = null;
    }
    setEvaluationActive(false);
  }, []);

  const playFinSound = useCallback(() => {
    if (finSoundPlayedRef.current) return;
    finSoundPlayedRef.current = true;

    try {
      if (!finAudioRef.current) {
        finAudioRef.current = new Audio(finMp3);
      }
      finAudioRef.current.currentTime = 0;
      const playPromise = finAudioRef.current.play();
      if (playPromise !== undefined) {
        playPromise.catch((err) => {
          console.warn("Lecture de fin.mp3 bloquée par le navigateur:", err);
        });
      }
    } catch (err) {
      console.warn("Impossible de jouer fin.mp3:", err);
    }
  }, []);

  const pollEvaluations = useCallback(async () => {
    try {
      const [candsRes, statusRes] = await Promise.all([
        fetch(`${API_BASE}/candidats`),
        fetch(`${API_BASE}/system/status`),
      ]);
      if (!candsRes.ok || !statusRes.ok) return;
      const candidates = await candsRes.json();
      const status = await statusRes.json();
      if (!Array.isArray(candidates)) return;

      // Détecte les entretiens terminés → message + statut "en cours" d'évaluation
      const completed = candidates.filter(
        (c) => c.decision_status === "INTERVIEW_COMPLETED"
      );
      for (const c of completed) {
        const key = c._id || c.email;
        if (!loggedCompletedRef.current.has(key)) {
          loggedCompletedRef.current.add(key);
          addLog(`🎙️ Entretien terminé pour ${c.nom} — évaluation en cours...`, "warn");
          setNodeStatus((prev) => ({ ...prev, node_evaluation: "running" }));
          window.dispatchEvent(new CustomEvent("candidate:update", { detail: c }));
        }
      }

      // Détecte les NOUVELLES évaluations → message avec le rapport dans le journal
      const evaluated = candidates.filter(
        (c) => c.decision_status === "EVALUATED"
      );
      for (const c of evaluated) {
        const key = c._id || c.email;
        if (!loggedEvaluatedRef.current.has(key)) {
          loggedEvaluatedRef.current.add(key);
          const avg = getAverageScore(c.evaluation_scores);
          const avgTxt = avg !== null ? `${avg.toFixed(1)}/10` : "N/A";
          addLog(
            `🎓 ${c.nom} évalué — Moyenne générale: ${avgTxt} | Décision: ${getDecisionLabel(c)}`,
            "success"
          );
          if (c.evaluation_scores) {
            const s = c.evaluation_scores;
            const fmt = (v) => (typeof v === "number" ? v.toFixed(1) : "N/A");
            addLog(
              `   Notes → Pertinence ${fmt(s.score_pertinence)} · Clarté ${fmt(s.score_clarte)} · Cohérence ${fmt(s.score_coherence)} · Connaissances techniques ${fmt(s.score_maitrise_technique)} · Savoir-être ${fmt(s.score_soft_skills)} · Argumentation ${fmt(s.score_argumentation)}`,
              "info"
            );
          }
          window.dispatchEvent(new CustomEvent("candidate:update", { detail: c }));
        }
      }

      // Tous les entretiens sont évalués → carte "Évaluation" au vert.
      // C'est AUSSI le moment précis où la dernière étape se termine
      // et où le rapport final est généré : on joue fin.mp3.
      if (status.all_evaluated) {
        setNodeStatus((prev) => ({ ...prev, node_evaluation: "completed" }));
        addLog(
          `✅ Toutes les évaluations sont terminées (${status.evaluated_count}/${status.total_shortlisted} candidat(s))`,
          "success"
        );
        playFinSound();
        stopEvaluationPolling();
        finishPipeline();
      } else if (status.evaluated_count > 0) {
        addLog(
          `⏳ Progression des évaluations : ${status.evaluated_count}/${status.total_shortlisted} candidat(s) évalué(s)`,
          "info"
        );
      }
    } catch {
      // Silencieux : la vérification retentera
    }
  }, [addLog, finishPipeline, playFinSound, stopEvaluationPolling]);

  const startEvaluationPolling = useCallback(() => {
    stopEvaluationPolling();
    setEvaluationActive(true);
    // Première passe immédiate, puis toutes les 7s
    pollEvaluations();
    evalPollTimerRef.current = setInterval(pollEvaluations, 7000);
  }, [pollEvaluations, stopEvaluationPolling]);

  // ── Gestion des événements du flux de suivi (traitement des CV) ─────
  const handleSSEEvent = useCallback(
    (event, data) => {
      switch (event) {
        case "start":
          addLog(`Recrutement démarré — ${data.total_cvs} CV(s) à traiter`, "system");
          addLog(`Fiche de poste: ${data.job_description}`, "info");
          setNodeStatus({
            node_sourcing: "runningBlue",
            node_matching: "waiting",
            node_prepare_interview: "waiting",
            node_evaluation: "waiting",
          });
          break;

        case "node_sourcing":
          if (data.status === "running") {
            if (sourcingTimerRef.current) clearTimeout(sourcingTimerRef.current);
            sourcingTimerRef.current = setTimeout(() => {
              setNodeStatus((prev) => ({ ...prev, node_sourcing: "running" }));
              sourcingTimerRef.current = null;
            }, 800);
            addLog(`Analyse du CV : ${data.cv} (${data.index}/${data.total})`, "info");
          } else if (data.status === "completed") {
            if (sourcingTimerRef.current) {
              clearTimeout(sourcingTimerRef.current);
              sourcingTimerRef.current = null;
            }
            setNodeStatus((prev) => ({ ...prev, node_sourcing: "completed" }));
            addLog(`✅ CV de ${data.nom} analysé`, "success");
          } else if (data.status === "error") {
            if (sourcingTimerRef.current) {
              clearTimeout(sourcingTimerRef.current);
              sourcingTimerRef.current = null;
            }
            setNodeStatus((prev) => ({ ...prev, node_sourcing: "error" }));
            addLog("❌ Impossible de lire ce CV. Vérifiez que le document est valide.", "error");
          }
          break;

        case "node_matching":
          if (data.status === "running") {
            if (data.phase === "matching_global") {
              addLog(`Sélection des candidats : ${data.total} profil(s) en cours...`, "info");
            }
            setNodeStatus((prev) => ({ ...prev, node_matching: "running" }));
          } else if (data.status === "shortlisted") {
            setNodeStatus((prev) => ({ ...prev, node_matching: "completed" }));
            addLog(`✅ ${data.nom} — Score de compatibilité: ${(data.matching_score * 100).toFixed(1)}%`, "success");
            window.dispatchEvent(new CustomEvent("candidate:update", { detail: { ...data, decision_status: "READY_FOR_INTERVIEW" } }));
          } else if (data.status === "rejected") {
            addLog(`❌ ${data.nom} — Score de compatibilité: ${(data.matching_score * 100).toFixed(1)}%`, "error");
            window.dispatchEvent(new CustomEvent("candidate:update", { detail: { ...data, decision_status: "REJECTED_LOW_SCORE" } }));
          }
          break;

        case "node_prepare_interview":
          if (data.status === "running") {
            setNodeStatus((prev) => ({ ...prev, node_prepare_interview: "running" }));
            addLog("Préparation de l'entretien vidéo...", "info");
          } else if (data.status === "completed") {
            setNodeStatus((prev) => ({ ...prev, node_prepare_interview: "completed" }));
            addLog(`🎥 Entretien prêt pour ${data.nom || "le candidat"}`, "success");
            window.dispatchEvent(new CustomEvent("candidate:update", { detail: data }));
          } else if (data.status === "error") {
            addLog("Erreur lors de la préparation de l'entretien. Veuillez réessayer.", "error");
          }
          break;

        case "awaiting_interviews":
          addLog(`⏳ ${data.total_shortlisted} candidat(s) retenu(s) en attente d'entretien avec Professeur Penpen`, "warn");
          // Le journal reste vivant : on surveille les évaluations futures
          startEvaluationPolling();
          break;

        case "complete":
          if (data.total_sourced > 0) {
            addLog(`Phase de traitement terminée : ${data.total_sourced} CV analysés, ${data.total_shortlisted} candidats retenus`, "system");
            if (data.total_shortlisted > 0) {
              addLog("Le recrutement continue — en attente des entretiens", "warn");
            }
          }
          if (data.total_shortlisted > 0) {
            // Les évaluations arriveront après les entretiens → on surveille
            startEvaluationPolling();
          } else {
            finishPipeline();
          }
          break;

        case "interrupt":
          addLog(`Recrutement interrompu`, "warn");
          finishPipeline();
          break;

        case "error":
          addLog("Une erreur est survenue pendant le recrutement. Veuillez réessayer.", "error");
          finishPipeline();
          break;
      }
    },
    [addLog, finishPipeline, startEvaluationPolling]
  );

  const connectSSE = useCallback(async () => {
    if (abortRef.current) abortRef.current.abort();
    const abortController = new AbortController();
    abortRef.current = abortController;

    setNodeStatus(INITIAL_NODE_STATUS);
    setLogs([]);
    loggedCompletedRef.current.clear();
    loggedEvaluatedRef.current.clear();
    finSoundPlayedRef.current = false;
    setPipelineActive(true);
    addLog("Démarrage du recrutement automatique...", "system");

    try {
      const response = await fetch(`${API_BASE}/orchestrator/run-stream`, {
        method: "POST",
        signal: abortController.signal,
        headers: { Accept: "text/event-stream" },
      });

      if (!response.ok) {
        addLog("Impossible de démarrer le recrutement. Vérifiez que le service est bien lancé.", "error");
        finishPipeline();
        return;
      }

      setIsConnected(true);
      addLog("Connecté au service de suivi", "system");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        let currentEvent = "";
        let currentData = "";

        for (const line of lines) {
          if (line.startsWith("event: ")) {
            currentEvent = line.slice(7).trim();
          } else if (line.startsWith("data: ")) {
            currentData = line.slice(6).trim();
          } else if (line === "" && currentEvent) {
            try {
              const payload = JSON.parse(currentData);
              handleSSEEvent(currentEvent, payload);
            } catch { /* ignore */ }
            currentEvent = "";
            currentData = "";
          }
        }

        if (currentEvent && currentData) {
          try {
            const payload = JSON.parse(currentData);
            handleSSEEvent(currentEvent, payload);
          } catch { /* ignore */ }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        addLog("Connexion interrompue", "system");
      } else {
        addLog("Erreur de connexion. Vérifiez que le service est bien lancé.", "error");
      }
    } finally {
      setIsConnected(false);
      setPipelineActive(false);
      // La vérification des évaluations est volontairement NON stoppée ici :
      // les entretiens ont lieu après la fermeture du flux de suivi. Elle
      // sera arrêtée par stopEvaluationPolling() quand tout est évalué.
      window.dispatchEvent(new CustomEvent("pipeline:complete"));
    }
  }, [addLog, handleSSEEvent, finishPipeline]);

  useEffect(() => {
    const onLaunch = () => connectSSE();
    const onInterrupt = () => {
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
      setIsConnected(false);
      setPipelineActive(false);
      stopEvaluationPolling();
      addLog("Recrutement arrêté par vos soins", "warn");
    };
    window.addEventListener("pipeline:launch", onLaunch);
    window.addEventListener("pipeline:interrupt", onInterrupt);
    return () => {
      window.removeEventListener("pipeline:launch", onLaunch);
      window.removeEventListener("pipeline:interrupt", onInterrupt);
      if (abortRef.current) abortRef.current.abort();
      stopEvaluationPolling();
    };
  }, [connectSSE, addLog, stopEvaluationPolling]);

  // ── Contenu de la pastille selon l'état ─────────────────────────────
  function renderDotContent(status) {
    switch (status) {
      case "runningBlue":
      case "running":
        return <span className="pipe-spinner" />;
      case "completed":
        return <i className="fas fa-check pipe-check" />;
      case "rejected":
      case "error":
        return <i className="fas fa-exclamation pipe-error-icon" />;
      default:
        return <span className="pipe-dot-idle" />;
    }
  }

  return (
    <div className="bg-white rounded-xl p-6 border border-gray-200 shadow-sm">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-amber-50 flex items-center justify-center">
            <i className="fas fa-arrows-alt-v text-amber-600 text-sm" />
          </div>
          <h2 className="text-lg font-bold text-gray-900 tracking-tight">
            Suivi du Recrutement en Temps Réel
          </h2>
        </div>
        {isConnected && (
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700 bg-emerald-50 px-3 py-1.5 rounded-full border border-emerald-200">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            Connecté
          </span>
        )}
      </div>

      {/* ── Étapes animées ─────────────────────────────────────────── */}
      <div className="flex flex-col mb-6">
        {NODES.map((node, index) => {
          const status = nodeStatus[node.id] || "waiting";
          const cls = getStatusClasses(status);
          const lineCls = index < NODES.length - 1 ? getLineClass(status) : "";
          const isRunning = status === "running" || status === "runningBlue";

          return (
            <div key={node.id} className="flex gap-4">
              {/* Colonne pastille + ligne de connexion */}
              <div className="flex flex-col items-center">
                <div className={`pipe-dot ${cls.dot}`}>
                  <div className="pipe-dot-content">{renderDotContent(status)}</div>
                </div>
                {index < NODES.length - 1 && (
                  <div className={`pipe-line ${lineCls}`}>
                    <div className="pipe-line-fill" />
                  </div>
                )}
              </div>

              {/* Carte étape */}
              <div className="flex-1 min-w-0 pb-3">
                <div className={`pipe-card ${cls.card}`}>
                  <div className="flex items-center gap-3">
                    <div className={`pipe-node-badge ${cls.badge}`}>
                      <i className={`${NODE_ICONS[node.id]} text-sm`} />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="font-bold text-gray-900 text-sm">{node.label}</p>
                      <div className="flex items-center gap-1.5 mt-1">
                        <span className={`pipe-status-text ${cls.text}`}>
                          {STATUS_LABELS[status]}
                        </span>
                        {isRunning && (
                          <span className="pipe-dots" aria-hidden="true">
                            <span /><span /><span />
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* ── Journal d'activité ─────────────────────────────────────── */}
      <div className="bg-gray-50 rounded-lg border border-gray-200 overflow-hidden">
        <div className="flex items-center gap-2 px-4 py-2.5 border-b border-gray-200 bg-white">
          <i className="fas fa-terminal text-gray-400 text-xs" />
          <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">
            Journal d'activité
          </span>
          {(pipelineActive || evaluationActive) && (
            <span className="ml-auto flex items-center gap-1.5 text-xs font-semibold text-emerald-600">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
              Activité en cours
            </span>
          )}
        </div>
        <div className="h-48 overflow-y-auto p-3 font-mono text-xs space-y-1">
          {logs.length === 0 && (
            <p className="text-gray-400 italic">En attente des prochaines étapes...</p>
          )}
          {logs.map((log, i) => (
            <div
              key={i}
              className={`pipe-log flex gap-2 ${
                log.type === "error" ? "text-red-600"
                : log.type === "success" ? "text-emerald-600"
                : log.type === "warn" ? "text-amber-600"
                : log.type === "system" ? "text-blue-600"
                : "text-gray-700"
              }`}
            >
              <span className="text-gray-400 shrink-0">[{log.timestamp}]</span>
              <span>{log.message}</span>
            </div>
          ))}
          <div ref={logEndRef} />
        </div>
      </div>
    </div>
  );
}
