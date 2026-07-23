import { useState, useEffect, useCallback } from "react";

const API_BASE = "http://localhost:8081";

export default function SystemStatus() {
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const [error, setError] = useState(null);

  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/system/status`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setStatus(data);
      setError(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => fetchStatus(), 0);
    const interval = setInterval(() => fetchStatus(), 5000);
    return () => {
      clearTimeout(timer);
      clearInterval(interval);
    };
  }, [fetchStatus]);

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
    fetch(`${API_BASE}/orchestrator/interrupt`, {
      method: "POST",
    }).catch((err) => setError(err.message));
  };

  const handlePipelineComplete = useCallback(() => {
    setPipelineRunning(false);
  }, []);

  const handlePipelineError = useCallback(() => {
    setPipelineRunning(false);
  }, []);

  useEffect(() => {
    window.addEventListener("pipeline:complete", handlePipelineComplete);
    window.addEventListener("pipeline:error", handlePipelineError);
    return () => {
      window.removeEventListener("pipeline:complete", handlePipelineComplete);
      window.removeEventListener("pipeline:error", handlePipelineError);
    };
  }, [handlePipelineComplete, handlePipelineError]);

  if (loading) {
    return (
      <div className="bg-white rounded-xl p-6 border border-gray-200 flex items-center justify-center h-32 shadow-sm">
        <i className="fas fa-spinner fa-spin text-gray-400 mr-3" />
        <span className="text-gray-500">Chargement du statut...</span>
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
          <h2 className="text-lg font-bold text-gray-900 tracking-tight">
            Panneau de Contrôle
          </h2>
        </div>
        <button
          type="button"
          onClick={fetchStatus}
          className="w-8 h-8 rounded-lg hover:bg-gray-100 text-gray-400 hover:text-gray-600 transition-colors flex items-center justify-center"
          title="Rafraîchir"
        >
          <i className="fas fa-sync-alt text-xs" />
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-6">
        <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
          <div className="flex items-center gap-2 mb-2">
            <i className="fas fa-file-alt text-emerald-500 text-sm" />
            <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">
              CVs détectés
            </span>
          </div>
          <p className="text-3xl font-black text-gray-900">
            {status?.cv_count ?? 0}
          </p>
          {status?.cv_files?.length > 0 && (
            <div className="mt-2 space-y-0.5">
              {status.cv_files.map((f, i) => (
                <p key={i} className="text-xs text-gray-400 truncate">
                  {f}
                </p>
              ))}
            </div>
          )}
        </div>

        <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
          <div className="flex items-center gap-2 mb-2">
            <i className="fas fa-briefcase text-violet-500 text-sm" />
            <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">
              Fiche de poste
            </span>
          </div>
          {status?.jd_count > 0 ? (
            <>
              <p className="text-sm font-semibold text-gray-900 truncate">
                {status.jd_files[0]}
              </p>
              <p className="text-xs text-gray-400 mt-0.5">
                {status.jd_count} fichier(s)
              </p>
            </>
          ) : (
            <p className="text-sm text-gray-400 italic">Aucune fiche</p>
          )}
        </div>

        <div className="bg-gray-50 rounded-lg p-4 border border-gray-100">
          <div className="flex items-center gap-2 mb-2">
            <i className="fas fa-database text-orange-500 text-sm" />
            <span className="text-[11px] font-bold text-gray-500 uppercase tracking-widest">
              Base de données
            </span>
          </div>
          <div className="flex items-center gap-2">
            <i
              className={`fas fa-circle text-[8px] ${
                status?.status === "degraded"
                  ? "text-red-500"
                  : "text-emerald-500"
              }`}
            />
            <span
              className={`text-sm font-semibold ${
                status?.status === "degraded"
                  ? "text-red-600"
                  : "text-emerald-600"
              }`}
            >
              {status?.status === "degraded" ? "Déconnecté" : "Connecté"}
            </span>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={handleLaunch}
          disabled={pipelineRunning}
          className={`inline-flex items-center gap-2.5 px-6 py-3 rounded-xl font-bold text-sm tracking-wide transition-all duration-200 ${
            pipelineRunning
              ? "bg-gray-200 text-gray-400 cursor-not-allowed"
              : "bg-emerald-600 hover:bg-emerald-700 text-white shadow-sm hover:shadow-md active:scale-[0.97]"
          }`}
        >
          {pipelineRunning ? (
            <i className="fas fa-spinner fa-spin" />
          ) : (
            <i className="fas fa-play" />
          )}
          {pipelineRunning
            ? "Pipeline en cours..."
            : "Lancer le Recrutement Automatique"}
        </button>

        <button
          type="button"
          onClick={handleInterrupt}
          disabled={!pipelineRunning}
          className={`inline-flex items-center gap-2.5 px-5 py-3 rounded-xl font-bold text-sm tracking-wide transition-all duration-200 ${
            pipelineRunning
              ? "bg-red-50 text-red-600 border border-red-200 hover:bg-red-100 active:scale-[0.97]"
              : "bg-gray-50 text-gray-400 border border-gray-200 cursor-not-allowed"
          }`}
        >
          <i className="fas fa-stop" />
          Interrompre
        </button>
      </div>

      {error && (
        <div className="mt-4 bg-red-50 border border-red-200 rounded-lg p-3 flex items-start gap-2">
          <i className="fas fa-exclamation-triangle text-red-500 mt-0.5" />
          <p className="text-sm text-red-700">{error}</p>
        </div>
      )}
    </div>
  );
}
