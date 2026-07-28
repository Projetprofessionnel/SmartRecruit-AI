import { useState, useEffect, useRef, useCallback } from "react";

const API_BASE = "http://localhost:8081";

const NODES = [
  { id: "node_sourcing", label: "Sourcing" },
  { id: "node_matching", label: "Matching" },
  { id: "node_prepare_interview", label: "Salon Vidéo" },
  { id: "node_evaluation", label: "Évaluation ML" },
];

const INITIAL_NODE_STATUS = {
  node_sourcing: "waiting",
  node_matching: "waiting",
  node_prepare_interview: "waiting",
  node_evaluation: "waiting",
};

const STATUS_CONFIG = {
  waiting:    { icon: "far fa-circle",               cardCls: "border-gray-200 bg-gray-50 text-gray-300",         iconCls: "text-gray-300" },
  runningBlue:{ icon: "fas fa-spinner fa-spin",       cardCls: "border-blue-300 bg-blue-50 text-blue-500",         iconCls: "text-blue-500" },
  running:    { icon: "fas fa-spinner fa-spin",       cardCls: "border-amber-300 bg-amber-50 text-amber-500",     iconCls: "text-amber-500" },
  completed:  { icon: "fas fa-check-circle",          cardCls: "border-emerald-200 bg-emerald-50 text-emerald-500", iconCls: "text-emerald-500" },
  rejected:   { icon: "fas fa-times-circle",          cardCls: "border-red-200 bg-red-50 text-red-500",           iconCls: "text-red-500" },
  error:      { icon: "fas fa-exclamation-circle",    cardCls: "border-red-200 bg-red-50 text-red-500",           iconCls: "text-red-500" },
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

export default function LangGraphVisualizer() {
  const [nodeStatus, setNodeStatus] = useState(INITIAL_NODE_STATUS);
  const [logs, setLogs] = useState([]);
  const [isConnected, setIsConnected] = useState(false);
  const [pipelineActive, setPipelineActive] = useState(false);
  const logEndRef = useRef(null);
  const abortRef = useRef(null);
  const sourcingTimerRef = useRef(null);

  const addLog = useCallback((message, type = "info") => {
    const timestamp = new Date().toLocaleTimeString("fr-FR", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    setLogs((prev) => [...prev.slice(-199), { timestamp, message, type }]);
  }, []);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  const resetPipeline = useCallback(() => {
    setPipelineActive(false);
    setIsConnected(false);
  }, []);

  const handleSSEEvent = useCallback(
    (event, data) => {
      switch (event) {
        case "start":
          addLog(
            `Pipeline démarré — ${data.total_cvs} CV(s) à traiter`,
            "system"
          );
          addLog(`Fiche de poste: ${data.job_description}`, "info");
          // Bleu immédiat pour que l'utilisateur voie la transition
          setNodeStatus((prev) => ({ ...prev, node_sourcing: "runningBlue" }));
          // Reset les autres noeuds
          setNodeStatus((prev) => ({ ...prev,
            node_matching: "waiting",
            node_prepare_interview: "waiting",
            node_evaluation: "waiting",
          }));
          break;

        case "node_sourcing":
          if (data.status === "running") {
            // Annule l'ancien timer si existant
            if (sourcingTimerRef.current) clearTimeout(sourcingTimerRef.current);
            // Passe en orange après 800ms pour que le bleu soit bien visible
            sourcingTimerRef.current = setTimeout(() => {
              setNodeStatus((prev) => ({ ...prev, node_sourcing: "running" }));
              sourcingTimerRef.current = null;
            }, 800);
            addLog(`Sourcing: ${data.cv}`, "info");
          } else if (data.status === "completed") {
            // Annule le timer orange pour ne pas override "completed"
            if (sourcingTimerRef.current) {
              clearTimeout(sourcingTimerRef.current);
              sourcingTimerRef.current = null;
            }
            setNodeStatus((prev) => ({ ...prev, node_sourcing: "completed" }));
            addLog(`Sourcing terminé — ${data.nom} (${data.email})`, "success");
            window.dispatchEvent(
              new CustomEvent("candidate:update", {
                detail: { ...data, decision_status: "SOURCED", matching_score: 0 },
              })
            );
          } else if (data.status === "error") {
            // Annule le timer orange pour ne pas override "error"
            if (sourcingTimerRef.current) {
              clearTimeout(sourcingTimerRef.current);
              sourcingTimerRef.current = null;
            }
            setNodeStatus((prev) => ({ ...prev, node_sourcing: "error" }));
            addLog(`Sourcing échoué: ${data.error}`, "error");
          }
          break;

        case "node_matching":
          if (data.status === "running") {
            setNodeStatus((prev) => ({ ...prev, node_matching: "running" }));
            addLog(`Matching en cours...`, "info");
          } else if (data.status === "shortlisted") {
            setNodeStatus((prev) => ({ ...prev, node_matching: "completed" }));
            addLog(
              `Shortlisté — Score: ${(data.matching_score * 100).toFixed(1)}%`,
              "success"
            );
            window.dispatchEvent(
              new CustomEvent("candidate:update", { detail: data })
            );
          } else if (data.status === "rejected") {
            setNodeStatus((prev) => ({ ...prev, node_matching: "rejected" }));
            addLog(
              `Rejeté — Score: ${(data.matching_score * 100).toFixed(1)}%`,
              "error"
            );
            window.dispatchEvent(
              new CustomEvent("candidate:update", { detail: data })
            );
          }
          break;

        case "node_prepare_interview":
          setNodeStatus((prev) => ({ ...prev, node_prepare_interview: "running" }));
          addLog(`Préparation salon vidéo...`, "info");
          setTimeout(() => {
            setNodeStatus((prev) => ({ ...prev, node_prepare_interview: "completed" }));
            addLog(`Salon vidéo prêt`, "success");
          }, 1000);
          break;

        case "node_evaluation":
          setNodeStatus((prev) => ({ ...prev, node_evaluation: "running" }));
          addLog(`Évaluation ML en cours...`, "info");
          break;

        case "complete":
          if (data.has_errors) {
            const errorCount = data.errors ? data.errors.length : 1;
            addLog(
              `Pipeline terminé avec ${errorCount} erreur(s)`,
              "warn"
            );
            data.errors.forEach((err) => {
              addLog(`  ${err.cv} : ${err.error}`, "error");
            });
          } else {
            addLog(`Pipeline terminé avec succès`, "system");
          }
          resetPipeline();
          window.dispatchEvent(new CustomEvent("pipeline:complete"));
          break;

        case "interrupt":
          addLog(`Pipeline interrompu par l'utilisateur`, "warn");
          resetPipeline();
          window.dispatchEvent(new CustomEvent("pipeline:complete"));
          break;

        case "error":
          addLog(`Erreur: ${data.error || data.status}`, "error");
          window.dispatchEvent(new CustomEvent("pipeline:error", { detail: data }));
          break;
      }
    },
    [addLog, resetPipeline]
  );

  const connectSSE = useCallback(async () => {
    if (abortRef.current) abortRef.current.abort();
    const abortController = new AbortController();
    abortRef.current = abortController;

    setNodeStatus(INITIAL_NODE_STATUS);
    setLogs([]);
    setPipelineActive(true);
    addLog("Connexion au pipeline SSE...", "system");

    try {
      const response = await fetch(`${API_BASE}/orchestrator/run-stream`, {
        method: "POST",
        signal: abortController.signal,
        headers: { Accept: "text/event-stream" },
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        addLog(`Erreur: ${errData.detail || `HTTP ${response.status}`}`, "error");
        setPipelineActive(false);
        return;
      }

      setIsConnected(true);
      addLog("Connecté au flux SSE", "system");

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
        addLog(`Erreur de connexion: ${err.message}`, "error");
      }
    } finally {
      setIsConnected(false);
      setPipelineActive(false);
    }
  }, [addLog, handleSSEEvent]);

  useEffect(() => {
    const onLaunch = () => connectSSE();
    const onInterrupt = () => {
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
      setIsConnected(false);
      setPipelineActive(false);
      addLog("Pipeline interrompu par l'utilisateur", "warn");
    };
    window.addEventListener("pipeline:launch", onLaunch);
    window.addEventListener("pipeline:interrupt", onInterrupt);
    return () => {
      window.removeEventListener("pipeline:launch", onLaunch);
      window.removeEventListener("pipeline:interrupt", onInterrupt);
      if (abortRef.current) abortRef.current.abort();
    };
  }, [connectSSE, addLog]);

  return (
    <div className="bg-white rounded-xl p-6 border border-gray-200 shadow-sm">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-amber-50 flex items-center justify-center">
            <i className="fas fa-arrows-alt-v text-amber-600 text-sm" />
          </div>
          <h2 className="text-lg font-bold text-gray-900 tracking-tight">
            Suivi du Flux en Temps Réel
          </h2>
        </div>
        {isConnected && (
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700 bg-emerald-50 px-3 py-1.5 rounded-full border border-emerald-200">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            SSE Connecté
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mb-6">
        {NODES.map((node) => {
          const status = nodeStatus[node.id] || "waiting";
          const config = STATUS_CONFIG[status] || STATUS_CONFIG.waiting;

          return (
            <div
              key={node.id}
              className={`relative rounded-xl border-2 p-4 transition-all duration-300 ${config.cardCls}`}
            >
              <div className="flex items-center gap-3">
                <i className={`${NODE_ICONS[node.id]} text-base ${config.iconCls}`} />
                <div className="flex-1 min-w-0">
                  <p className="font-bold text-gray-900 text-sm">{node.label}</p>
                  <div className="flex items-center gap-1.5 mt-1">
                    <i className={`${config.icon} text-xs`} />
                    <span className="text-[11px] font-semibold text-gray-500 uppercase tracking-wider">
                      {STATUS_LABELS[status]}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="bg-gray-50 rounded-lg border border-gray-200 overflow-hidden">
        <div className="flex items-center gap-2 px-4 py-2.5 border-b border-gray-200 bg-white">
          <i className="fas fa-terminal text-gray-400 text-xs" />
          <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">
            Terminal de logs
          </span>
          {pipelineActive && (
            <span className="ml-auto flex items-center gap-1.5 text-xs font-semibold text-emerald-600">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
              Live
            </span>
          )}
        </div>
        <div className="h-48 overflow-y-auto p-3 font-mono text-xs space-y-1">
          {logs.length === 0 && (
            <p className="text-gray-400 italic">En attente des logs du pipeline...</p>
          )}
          {logs.map((log, i) => (
            <div
              key={i}
              className={`flex gap-2 ${
                log.type === "error"
                  ? "text-red-600"
                  : log.type === "success"
                    ? "text-emerald-600"
                    : log.type === "warn"
                      ? "text-amber-600"
                      : log.type === "system"
                        ? "text-blue-600"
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
