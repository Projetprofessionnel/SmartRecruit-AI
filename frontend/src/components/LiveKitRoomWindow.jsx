import { useEffect, useState } from "react";

export default function LiveKitRoomWindow() {
  const params = new URLSearchParams(window.location.search);
  const t = params.get("token");
  const cId = params.get("candidat_id");
  const candidatName = params.get("nom") || "Candidat";

  const [audioEnabled, setAudioEnabled] = useState(true);
  const [videoEnabled, setVideoEnabled] = useState(true);
  const [callDuration, setCallDuration] = useState(0);

  const roomReady = !!t && !!cId;
  const error = !t || !cId
    ? (!t
        ? "Token LiveKit manquant dans l'URL (?token=...)"
        : "ID candidat manquant dans l'URL (?candidat_id=...)")
    : null;

  useEffect(() => {
    if (!roomReady) return;
    const interval = setInterval(() => setCallDuration((d) => d + 1), 1000);
    return () => clearInterval(interval);
  }, [roomReady]);

  const formatDuration = (seconds) => {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  };

  const handleEndCall = () => window.close();

  if (error) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-xl p-8 max-w-md w-full text-center border border-red-200 shadow-sm">
          <div className="w-14 h-14 rounded-full bg-red-100 flex items-center justify-center mx-auto mb-4">
            <i className="fas fa-exclamation-triangle text-red-500 text-xl" />
          </div>
          <h2 className="text-xl font-bold text-gray-900 mb-2">Erreur de connexion</h2>
          <p className="text-gray-500 mb-6">{error}</p>
          <button
            onClick={handleEndCall}
            className="px-6 py-2.5 bg-red-500 hover:bg-red-600 text-white rounded-lg font-semibold transition-colors"
          >
            <i className="fas fa-times mr-2" />
            Fermer
          </button>
        </div>
      </div>
    );
  }

  if (!roomReady) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <i className="fas fa-spinner fa-spin text-blue-500 text-3xl mb-4" />
          <p className="text-gray-500 font-medium">Connexion à la salle d'entretien...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-900 flex flex-col">
      {/* Header */}
      <header className="bg-gray-800 border-b border-gray-700 px-5 py-3 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-violet-500/20 flex items-center justify-center">
            <i className="fas fa-video text-violet-400 text-sm" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-white">Entretien — {candidatName}</h1>
            <p className="text-xs text-gray-400">
              Professeur Penpen • <i className="far fa-clock mr-1" />
              {formatDuration(callDuration)}
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-400 bg-emerald-500/10 px-3 py-1.5 rounded-full border border-emerald-500/30">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
          En direct
        </span>
      </header>

      {/* Zone vidéo */}
      <div className="flex-1 flex items-center justify-center bg-gray-950">
        <div className="text-center">
          <div className="w-24 h-24 rounded-full bg-linear-to-br from-violet-500 to-blue-500 flex items-center justify-center mx-auto mb-4 shadow-lg">
            <i className="fas fa-user text-white text-3xl" />
          </div>
          <h2 className="text-lg font-bold text-white">{candidatName}</h2>
          <p className="text-sm text-gray-400 mt-1">Connecté à la salle d'entretien</p>
          <div className="mt-6 flex items-center justify-center gap-4">
            <span className="inline-flex items-center gap-2 bg-gray-800 px-4 py-2 rounded-lg border border-gray-700">
              <i className="fas fa-video text-emerald-400 text-xs" />
              <span className="text-xs text-gray-400">Vidéo active</span>
            </span>
            <span className="inline-flex items-center gap-2 bg-gray-800 px-4 py-2 rounded-lg border border-gray-700">
              <i className="fas fa-microphone text-emerald-400 text-xs" />
              <span className="text-xs text-gray-400">Audio actif</span>
            </span>
          </div>
        </div>
      </div>

      {/* Contrôles */}
      <footer className="bg-gray-800 border-t border-gray-700 px-5 py-4 flex items-center justify-center gap-4 shrink-0">
        <button
          onClick={() => setAudioEnabled(!audioEnabled)}
          className={`w-12 h-12 rounded-full flex items-center justify-center transition-colors ${
            audioEnabled
              ? "bg-gray-700 hover:bg-gray-600 text-white"
              : "bg-red-500/80 hover:bg-red-500 text-white"
          }`}
          title={audioEnabled ? "Couper le micro" : "Activer le micro"}
        >
          <i className={`fas fa-microphone${audioEnabled ? "" : "-slash"} text-sm`} />
        </button>

        <button
          onClick={() => setVideoEnabled(!videoEnabled)}
          className={`w-12 h-12 rounded-full flex items-center justify-center transition-colors ${
            videoEnabled
              ? "bg-gray-700 hover:bg-gray-600 text-white"
              : "bg-red-500/80 hover:bg-red-500 text-white"
          }`}
          title={videoEnabled ? "Couper la caméra" : "Activer la caméra"}
        >
          <i className={`fas fa-video${videoEnabled ? "" : "-slash"} text-sm`} />
        </button>

        <button
          onClick={handleEndCall}
          className="w-12 h-12 rounded-full bg-red-500 hover:bg-red-600 text-white flex items-center justify-center transition-colors"
          title="Raccrocher"
        >
          <i className="fas fa-phone-slash text-sm" />
        </button>
      </footer>
    </div>
  );
}
