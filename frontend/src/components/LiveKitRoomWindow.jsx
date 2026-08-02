import { useEffect, useState, useRef, useCallback } from "react";
import { Room, RoomEvent, createLocalTracks, VideoPresets } from "livekit-client";

const API_BASE = "http://localhost:8081";

export default function LiveKitRoomWindow() {
  const params = new URLSearchParams(window.location.search);
  const t = params.get("token");
  const cId = params.get("candidat_id");
  const candidatName = params.get("nom") || "Candidat";

  const [audioEnabled, setAudioEnabled] = useState(true);
  const [videoEnabled, setVideoEnabled] = useState(true);
  const [callDuration, setCallDuration] = useState(0);
  const [connectionStatus, setConnectionStatus] = useState("connecting");
  const [isPenpenSpeaking, setIsPenpenSpeaking] = useState(false);
  const [livekitUrl, setLivekitUrl] = useState(null);
  const roomRef = useRef(null);
  const localVideoRef = useRef(null);
  const remoteVideoRef = useRef(null);
  const remoteAudioRef = useRef(null);
  const localTracksRef = useRef([]);
  const durationIntervalRef = useRef(null);
  const transcriptRef = useRef([]);
  const isEndingRef = useRef(false);

  const roomReady = !!t && !!cId;
  const errorMsg = !t || !cId
    ? (!t
        ? "Token LiveKit manquant dans l'URL (?token=...)"
        : "ID candidat manquant dans l'URL (?candidat_id=...)")
    : null;

  const cleanup = useCallback(async () => {
    if (durationIntervalRef.current) {
      clearInterval(durationIntervalRef.current);
      durationIntervalRef.current = null;
    }
    if (roomRef.current) {
      try { await roomRef.current.disconnect(); } catch { /* */ }
      roomRef.current = null;
    }
    for (const track of localTracksRef.current) {
      try { track.stop(); } catch { /* */ }
    }
    localTracksRef.current = [];
    if (localVideoRef.current) localVideoRef.current.srcObject = null;
    if (remoteVideoRef.current) remoteVideoRef.current.srcObject = null;
  }, []);

  const handleEndCall = useCallback(() => {
    if (isEndingRef.current) return; // anti-double-clic
    isEndingRef.current = true;

    // 1. Construire la transcription (best-effort : le backend la relit
    //    aussi depuis Redis via le room_name si la transcription est vide)
    const messages = transcriptRef.current;
    const transcriptionText = messages
      .map((m) => `${m.role.toUpperCase()}: ${m.content}`)
      .join("\n");

    // 2. Raccrochage IMMÉDIAT : coupe la room LiveKit. Côté worker, le
    //    handler room.disconnected déclenche la sauvegarde Redis et
    //    l'évaluation — le pipeline continue donc même si la notification
    //    HTTP ci-dessous échoue.
    if (roomRef.current) {
      try {
        roomRef.current.disconnect();
      } catch { /* */ }
      roomRef.current = null;
    }

    // 3. Notifie le backend SANS bloquer la fermeture (sendBeacon est
    //    fire-and-forget : aucun await, la page peut se fermer aussitôt)
    if (cId) {
      try {
        const payload = JSON.stringify({
          candidat_id: cId,
          transcription: transcriptionText,
          livekit_token: t || "",
        });
        const blob = new Blob([payload], { type: "application/json" });
        navigator.sendBeacon(`${API_BASE}/interview/end`, blob);
      } catch (err) {
        console.error("Erreur notification fin entretien:", err);
      }
    }

    // 4. Ferme la fenêtre immédiatement — le clic n'est plus jamais bloqué
    window.close();
  }, [cId, t]);

  // Valide le token et récupère l'URL LiveKit
  useEffect(() => {
    if (!roomReady) return;

    let cancelled = false;

    async function validateAndConnect() {
      try {
        const res = await fetch(`${API_BASE}/interview/validate/${encodeURIComponent(t)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        if (!data.valid) {
          if (!cancelled) {
            console.error("Token invalide:", data.message);
            setConnectionStatus("error");
          }
          return;
        }

        const url = data.livekit_url || "wss://ai-recruiter-6ju9jfbd.livekit.cloud";
        if (!cancelled) setLivekitUrl(url);
      } catch (err) {
        if (!cancelled) {
          console.warn("Validation API échouée, utilisation de l'URL par défaut:", err);
          if (!cancelled) setLivekitUrl("wss://ai-recruiter-6ju9jfbd.livekit.cloud");
        }
      }
    }

    validateAndConnect();
    return () => { cancelled = true; };
  }, [roomReady, t]);

  // Connexion LiveKit (déclenchée quand livekitUrl est connu)
  useEffect(() => {
    if (!roomReady || !livekitUrl) return;

    let cancelled = false;

    async function connectToLiveKit() {
      try {
        const room = new Room({
          adaptiveStream: true,
          dynacast: true,
          videoCaptureDefaults: { resolution: VideoPresets.h720.resolution },
        });
        roomRef.current = room;

        room.on(RoomEvent.TrackSubscribed, (track) => {
          if (track.kind === "video" && remoteVideoRef.current) {
            track.attach(remoteVideoRef.current);
          }
          if (track.kind === "audio") {
            track.attach();
          }
        });
        room.on(RoomEvent.TrackUnsubscribed, (track) => track.detach());
        room.on(RoomEvent.ActiveSpeakersChanged, (speakers) => {
          const remoteSpeaker = speakers.find((s) => !s.identity?.startsWith("candidat"));
          setIsPenpenSpeaking(!!remoteSpeaker);
        });
        room.on(RoomEvent.Disconnected, () => {
          if (!cancelled) handleEndCall();
        });

        const tracks = await createLocalTracks({ audio: true, video: true });
        localTracksRef.current = tracks;

        const localVideoTrack = tracks.find((t) => t.kind === "video");
        if (localVideoTrack && localVideoRef.current) {
          localVideoTrack.attach(localVideoRef.current);
        }

        await room.connect(livekitUrl, t);
        for (const track of tracks) {
          await room.localParticipant.publishTrack(track);
        }

        durationIntervalRef.current = setInterval(() => {
          setCallDuration((d) => d + 1);
        }, 1000);

        if (!cancelled) setConnectionStatus("connected");
      } catch (err) {
        if (!cancelled) {
          console.error("Erreur de connexion LiveKit:", err);
          setConnectionStatus("error");
        }
      }
    }

    connectToLiveKit();

    return () => {
      cancelled = true;
      cleanup();
    };
  }, [roomReady, livekitUrl, t, handleEndCall, cleanup]);

  const formatDuration = (seconds) => {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  };

  const toggleAudio = useCallback(() => {
    const room = roomRef.current;
    if (!room) return;
    const pub = room.localParticipant.getTrackPublication("microphone");
    if (pub && pub.track) {
      audioEnabled ? pub.track.mute() : pub.track.unmute();
    }
    setAudioEnabled(!audioEnabled);
  }, [audioEnabled]);

  const toggleVideo = useCallback(() => {
    const room = roomRef.current;
    if (!room) return;
    const pub = room.localParticipant.getTrackPublication("camera");
    if (pub && pub.track) {
      videoEnabled ? pub.track.mute() : pub.track.unmute();
    }
    setVideoEnabled(!videoEnabled);
  }, [videoEnabled]);

  // ── Écran d'erreur ──
  if (errorMsg || connectionStatus === "error") {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-xl p-8 max-w-md w-full text-center border border-red-200 shadow-sm">
          <div className="w-14 h-14 rounded-full bg-red-100 flex items-center justify-center mx-auto mb-4">
            <i className="fas fa-exclamation-triangle text-red-500 text-xl" />
          </div>
          <h2 className="text-xl font-bold text-gray-900 mb-2">Erreur de connexion</h2>
          <p className="text-gray-500 mb-6">{errorMsg || "Impossible de rejoindre la salle d'entretien"}</p>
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

  // ── Écran de chargement ──
  if (connectionStatus === "connecting") {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <div className="w-16 h-16 rounded-full border-4 border-violet-500/30 border-t-violet-500 animate-spin mx-auto mb-6" />
          <p className="text-gray-500 font-medium">Connexion à la salle d'entretien...</p>
          <p className="text-gray-400 text-sm mt-2">Validation du token de session</p>
        </div>
      </div>
    );
  }

  // ── Interface connectée ──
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
            <p className="text-xs text-gray-400 flex items-center gap-1.5">
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
              Professeur Penpen
              <span className="mx-1">•</span>
              <i className="far fa-clock mr-1" />
              {formatDuration(callDuration)}
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-400 bg-emerald-500/10 px-3 py-1.5 rounded-full border border-emerald-500/30">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
          En direct
        </span>
      </header>

      {/* Audio caché pour la lecture forcée (autoplay policy bypass) */}
      <audio ref={remoteAudioRef} autoPlay playsInline style={{ display: 'none' }} />

      {/* Zone vidéo */}
      <div className="flex-1 flex items-center justify-center bg-gray-950 p-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full max-w-5xl h-full max-h-[70vh]">
          {/* Remote: Professeur Penpen */}
          <div className="relative bg-gray-900 rounded-2xl border-2 border-gray-800 overflow-hidden flex items-center justify-center">
            <video ref={remoteVideoRef} autoPlay playsInline className="absolute inset-0 w-full h-full object-cover" />
            <div className="flex flex-col items-center gap-3">
              <div className="w-32 h-32 rounded-full border-4 border-gray-700 bg-gray-800 flex items-center justify-center">
                <svg viewBox="0 0 120 120" className="w-4/5 h-4/5">
                  <circle cx="60" cy="50" r="35" fill="#fbbf24" stroke="#1f2937" strokeWidth="3" />
                  <circle cx="45" cy="48" r="12" fill="none" stroke="#1f2937" strokeWidth="2.5" />
                  <circle cx="75" cy="48" r="12" fill="none" stroke="#1f2937" strokeWidth="2.5" />
                  <line x1="57" y1="48" x2="63" y2="48" stroke="#1f2937" strokeWidth="2.5" />
                  <circle cx="45" cy="48" r="3" fill="#1f2937" />
                  <circle cx="75" cy="48" r="3" fill="#1f2937" />
                  {isPenpenSpeaking ? (
                    <path d="M48 68 Q60 78 72 68" fill="none" stroke="#1f2937" strokeWidth="2.5" strokeLinecap="round" />
                  ) : (
                    <path d="M48 66 Q60 74 72 66" fill="none" stroke="#1f2937" strokeWidth="2.5" strokeLinecap="round" />
                  )}
                  <rect x="35" y="8" width="50" height="8" rx="2" fill="#4f46e5" stroke="#1f2937" strokeWidth="2" />
                  <rect x="50" y="2" width="20" height="10" rx="2" fill="#4f46e5" stroke="#1f2937" strokeWidth="2" />
                  <circle cx="60" cy="10" r="2" fill="#fbbf24" stroke="#1f2937" strokeWidth="1.5" />
                </svg>
              </div>
              <p className="text-sm font-semibold text-gray-400">Professeur Penpen</p>
              {isPenpenSpeaking && (
                <span className="text-xs text-emerald-400 font-medium animate-pulse">En train de parler...</span>
              )}
            </div>
            <div className="absolute bottom-3 left-3 bg-gray-900/80 backdrop-blur-sm rounded-lg px-3 py-1.5 border border-gray-700/50">
              <p className="text-xs font-medium text-gray-300">
                {isPenpenSpeaking ? (
                  <span className="flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Professeur Penpen • Interlocuteur
                  </span>
                ) : "Professeur Penpen"}
              </p>
            </div>
          </div>

          {/* Local: Candidat */}
          <div className="relative bg-gray-900 rounded-2xl border-2 border-gray-800 overflow-hidden flex items-center justify-center">
            <video ref={localVideoRef} autoPlay playsInline muted className="absolute inset-0 w-full h-full object-cover scale-x-[-1]" />
            {!videoEnabled && (
              <div className="flex flex-col items-center gap-2">
                <div className="w-16 h-16 rounded-full bg-violet-500/20 border-2 border-violet-500/30 flex items-center justify-center">
                  <i className="fas fa-user text-violet-400 text-2xl" />
                </div>
                <p className="text-sm font-semibold text-gray-400">{candidatName}</p>
              </div>
            )}
            <div className="absolute bottom-3 left-3 bg-gray-900/80 backdrop-blur-sm rounded-lg px-3 py-1.5 border border-gray-700/50">
              <p className="text-xs font-medium text-gray-300 flex items-center gap-1.5">
                <i className="fas fa-user text-[10px]" />
                {candidatName}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Contrôles */}
      <footer className="bg-gray-800 border-t border-gray-700 px-5 py-4 flex items-center justify-center gap-4 shrink-0">
        <button
          onClick={toggleAudio}
          className={`w-14 h-14 rounded-full flex items-center justify-center transition-all duration-200 border-2 ${
            audioEnabled
              ? "bg-gray-700 hover:bg-gray-600 text-white border-gray-600"
              : "bg-red-600/20 hover:bg-red-600/30 text-red-400 border-red-500/30"
          }`}
          title={audioEnabled ? "Couper le micro" : "Activer le micro"}
        >
          <i className={`fas fa-microphone${audioEnabled ? "" : "-slash"} text-sm`} />
        </button>

        <button
          onClick={handleEndCall}
          className="w-14 h-14 rounded-full bg-red-500 hover:bg-red-600 text-white flex items-center justify-center transition-all duration-200 border-2 border-red-500/30 hover:border-red-400"
          title="Raccrocher"
        >
          <i className="fas fa-phone-slash text-sm" />
        </button>

        <button
          onClick={toggleVideo}
          className={`w-14 h-14 rounded-full flex items-center justify-center transition-all duration-200 border-2 ${
            videoEnabled
              ? "bg-gray-700 hover:bg-gray-600 text-white border-gray-600"
              : "bg-red-600/20 hover:bg-red-600/30 text-red-400 border-red-500/30"
          }`}
          title={videoEnabled ? "Couper la caméra" : "Activer la caméra"}
        >
          <i className={`fas fa-video${videoEnabled ? "" : "-slash"} text-sm`} />
        </button>
      </footer>
    </div>
  );
}
