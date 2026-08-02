import { useState, useEffect, useCallback } from "react";

const API_BASE = "http://localhost:8081";

function StatusBadge({ connected, label, icon, colorOn }) {
  const classes = {
    mongodb: { onIcon: "text-orange-500", onDot: "text-orange-500", onText: "text-orange-600", offIcon: "text-gray-400", offDot: "text-gray-400", offText: "text-gray-500" },
    redis: { onIcon: "text-red-500", onDot: "text-red-500", onText: "text-red-600", offIcon: "text-gray-400", offDot: "text-gray-400", offText: "text-gray-500" },
    chromadb: { onIcon: "text-purple-500", onDot: "text-purple-500", onText: "text-purple-600", offIcon: "text-gray-400", offDot: "text-gray-400", offText: "text-gray-500" },
    livekit: { onIcon: "text-blue-500", onDot: "text-blue-500", onText: "text-blue-600", offIcon: "text-gray-400", offDot: "text-gray-400", offText: "text-gray-500" },
  };
  const c = classes[colorOn] || { onIcon: "text-emerald-500", onDot: "text-emerald-500", onText: "text-emerald-600", offIcon: "text-gray-400", offDot: "text-gray-400", offText: "text-gray-500" };
  return (
    <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
      <div className="flex items-center gap-2 mb-2">
        <i className={`fas fa-${icon} text-sm ${connected ? c.onIcon : c.offIcon}`} />
        <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">{label}</span>
      </div>
      <div className="flex items-center gap-2">
        <i className={`fas fa-circle text-[8px] ${connected ? c.onDot : c.offDot}`} />
        <span className={`text-sm font-semibold ${connected ? c.onText : c.offText}`}>
          {connected ? "Connecté" : "Déconnecté"}
        </span>
      </div>
    </div>
  );
}

export default function SystemStatus() {
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const [error, setError] = useState(null);

  // Fonction pour charger le statut depuis l'API
  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/system/status`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setStatus(data);
      setError(null);
      return data;
    } catch (err) {
      setError(err.message);
      setStatus(null);
      return null;
    }
  }, []);

  // Chargement initial
  useEffect(() => {
    let cancelled = false;
    (async () => {
      await fetchStatus();
      if (!cancelled) setLoading(false);
    })();
    return () => { cancelled = true; };
  }, [fetchStatus]);

  const handleRefresh = () => {
    setLoading(true);
    fetch(`${API_BASE}/system/refresh-scan`, { method: "POST" }).catch(() => {});
    fetchStatus().finally(() => setLoading(false));
  };

  const handleLaunch = (e) => {
    if (e) e.preventDefault();
    setPipelineRunning(true);
    setError(null);
    window.dispatchEvent(new CustomEvent("pipeline:launch"));
  };

  const handleInterrupt = (e) => {
    if (e) e.preventDefault();
    setPipelineRunning(false);
    window.dispatchEvent(new CustomEvent("pipeline:interrupt"));
    fetch(`${API_BASE}/orchestrator/interrupt`, { method: "POST" }).catch((err) => setError(err.message));
  };

  useEffect(() => {
    const onComplete = () => setPipelineRunning(false);
    const onError = () => setPipelineRunning(false);
    window.addEventListener("pipeline:complete", onComplete);
    window.addEventListener("pipeline:error", onError);
    return () => {
      window.removeEventListener("pipeline:complete", onComplete);
      window.removeEventListener("pipeline:error", onError);
    };
  }, []);

  // Polling du statut serveur : le pipeline reste "actif" tant qu'il reste
  // des candidats shortlistés en attente d'entretien ou dont l'évaluation
  // n'est pas terminée. Le bouton "Pipeline en cours" reste donc cohérent
  // même après la clôture du flux SSE.
  useEffect(() => {
    let cancelled = false;

    const pollStatus = async () => {
      try {
        const res = await fetch(`${API_BASE}/system/status`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled && data && typeof data.pipeline_running === "boolean") {
          setPipelineRunning(data.pipeline_running);
          setStatus((prev) => (prev ? { ...prev, ...data } : data));
        }
      } catch {
        // Silencieux : le polling retentera
      }
    };

    const interval = setInterval(pollStatus, 5000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  if (loading) {
    return (
      <div className="bg-white rounded-xl p-6 border border-gray-200 shadow-sm">
        <div className="flex items-center justify-center h-32 gap-3">
          <i className="fas fa-spinner fa-spin text-gray-400" />
          <span className="text-gray-500">Chargement du statut...</span>
        </div>
        {error && (
          <div className="mt-4 bg-red-50 border border-red-200 rounded-lg p-3 flex items-start gap-2">
            <i className="fas fa-exclamation-triangle text-red-500 mt-0.5" />
            <div className="flex-1">
              <p className="text-sm font-bold text-red-700">API inaccessible</p>
              <p className="text-xs text-red-600 mt-1">{error}</p>
              <button
                onClick={handleRefresh}
                className="mt-2 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-100 hover:bg-red-200 text-red-700 transition-colors"
              >
                <i className="fas fa-sync-alt text-xs" /> Réessayer
              </button>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="bg-white rounded-xl p-6 border border-gray-200 shadow-sm">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-emerald-50 flex items-center justify-center">
            <i className="fas fa-sliders-h text-emerald-600 text-sm" />
          </div>
          <h2 className="text-xl font-bold text-gray-900 tracking-tight">INTERFACE DE CONTROLE DES OPERATIONS</h2>
        </div>
        <button
          type="button"
          onClick={handleRefresh}
          disabled={loading}
          className={`w-8 h-8 rounded-lg transition-colors flex items-center justify-center ${loading ? "text-gray-300 cursor-not-allowed" : "hover:bg-gray-100 text-gray-400 hover:text-gray-600"}`}
          title="Rafraîchir"
        >
          <i className={`fas fa-sync-alt text-xs ${loading ? "animate-spin" : ""}`} />
        </button>
      </div>

      {error && (
        <div className="mb-6 flex items-center gap-3 bg-red-50 rounded-lg px-4 py-3 border border-red-100">
          <i className="fas fa-exclamation-triangle text-red-500" />
          <span className="text-sm font-bold text-red-700">
            {error === "TypeError: Failed to fetch" ? "API inaccessible — vérifiez que le backend est lancé (port 8081)" : error}
          </span>
        </div>
      )}

      {status && (
        <>
          <div className="mb-6 flex items-center gap-3 bg-gray-50 rounded-lg px-4 py-3 border border-gray-100">
            <i className={`fas fa-${status.status === "ready" ? "check-circle text-emerald-500" : "exclamation-triangle text-amber-500"}`} />
            <span className={`text-sm font-bold ${status.status === "ready" ? "text-emerald-700" : "text-amber-700"}`}>
              {status.status === "ready" ? "Tous les services sont opérationnels" : "Certains services sont indisponibles"}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-4">
            <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
              <div className="flex items-center gap-2 mb-2">
                <i className="fas fa-file-alt text-emerald-500 text-sm" />
                <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">CVs détectés</span>
              </div>
              <p className="text-3xl font-black text-gray-900">{status.cv_count ?? 0}</p>
              <p className="text-xs text-gray-400 mt-0.5">document(s) trouvé(s)</p>
            </div>
            <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
              <div className="flex items-center gap-2 mb-2">
                <i className="fas fa-briefcase text-violet-500 text-sm" />
                <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">Fiche de poste</span>
              </div>
              {status.jd_count > 0 ? (
                <><p className="text-3xl font-black text-gray-900">{status.jd_count}</p><p className="text-xs text-gray-400 mt-0.5">fiche(s) trouvée(s)</p></>
              ) : (
                <><p className="text-3xl font-black text-gray-300">0</p><p className="text-xs text-gray-400 mt-0.5">Aucune fiche détectée</p></>
              )}
            </div>
            <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
              <div className="flex items-center gap-2 mb-2">
                <i className="fas fa-microchip text-blue-500 text-sm" />
                <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">Workers IA</span>
              </div>
              <p className="text-3xl font-black text-gray-900">{status.workers_registered ?? 0}</p>
              <p className="text-xs text-gray-400 mt-0.5">agent(s) LiveKit</p>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
            <StatusBadge connected={status.mongodb_connected} label="MongoDB" icon="database" colorOn="orange" />
            <StatusBadge connected={status.redis_connected} label="Redis" icon="database" colorOn="red" />
            <StatusBadge connected={status.chromadb_connected} label="ChromaDB" icon="database" colorOn="purple" />
            <StatusBadge connected={status.livekit_connected} label="LiveKit Cloud" icon="cloud" colorOn="blue" />
          </div>

          <div className="flex flex-wrap gap-3">
            <button onClick={handleLaunch} disabled={pipelineRunning}
              className={`inline-flex items-center gap-2.5 px-6 py-3 rounded-xl font-bold text-sm tracking-wide transition-all duration-200 ${pipelineRunning ? "bg-gray-200 text-gray-400 cursor-not-allowed" : "bg-emerald-600 hover:bg-emerald-700 text-white shadow-sm hover:shadow-md active:scale-[0.97]"}`}>
              {pipelineRunning ? <i className="fas fa-spinner fa-spin" /> : <i className="fas fa-play" />}
              {pipelineRunning ? "Pipeline en cours..." : "Lancer le Recrutement Automatique"}
            </button>
            <button onClick={handleInterrupt} disabled={!pipelineRunning}
              className={`inline-flex items-center gap-2.5 px-5 py-3 rounded-xl font-bold text-sm tracking-wide transition-all duration-200 ${pipelineRunning ? "bg-red-50 text-red-600 border border-red-200 hover:bg-red-100 active:scale-[0.97]" : "bg-gray-50 text-gray-400 border border-gray-200 cursor-not-allowed"}`}>
              <i className="fas fa-stop" /> Interrompre
            </button>
          </div>
        </>
      )}
    </div>
  );
}
