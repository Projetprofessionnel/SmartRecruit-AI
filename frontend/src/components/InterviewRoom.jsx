import { useState, useEffect, useRef, useCallback } from "react";
import { useParams } from "react-router-dom";
import { Room, RoomEvent, createLocalTracks, VideoPresets } from "livekit-client";

const API_BASE = "http://localhost:8081";

const STATUS = {
  LOADING: "loading",
  WELCOME: "welcome",
  JOINING: "joining",
  CONNECTED: "connected",
  ENDED: "ended",
  ERROR: "error",
};

// ── Icônes SVG inline ──────────────────────────────────────────
const Icons = {
  mic: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <line x1="12" y1="19" x2="12" y2="23" />
      <line x1="8" y1="23" x2="16" y2="23" />
    </svg>
  ),
  micOff: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <line x1="1" y1="1" x2="23" y2="23" />
      <path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6" />
      <path d="M17 16.95A7 7 0 0 1 5 12v-2" />
      <line x1="12" y1="19" x2="12" y2="23" />
      <line x1="8" y1="23" x2="16" y2="23" />
    </svg>
  ),
  cam: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <path d="M23 7l-7 5 7 5V7z" />
      <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
    </svg>
  ),
  camOff: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <line x1="1" y1="1" x2="23" y2="23" />
      <path d="M21 15V9l-7 4 7 2z" />
      <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
    </svg>
  ),
  phoneSlash: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z" />
    </svg>
  ),
  video: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-6 h-6">
      <polygon points="23 7 16 12 23 17 23 7" />
      <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
    </svg>
  ),
  logOut: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
      <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
      <polyline points="16 17 21 12 16 7" />
      <line x1="21" y1="12" x2="9" y2="12" />
    </svg>
  ),
};

// ── Avatar Professeur Penpen ────────────────────────────────────
function ProfessorPenpenAvatar({ size = "lg", isSpeaking = false }) {
  const sizeClass = size === "lg" ? "w-48 h-48" : "w-32 h-32";
  const borderClass = isSpeaking
    ? "border-4 border-emerald-400 shadow-lg shadow-emerald-500/20"
    : "border-4 border-gray-700";

  return (
    <div className={`relative ${sizeClass} rounded-full ${borderClass} bg-gray-800 flex items-center justify-center overflow-hidden transition-all duration-300`}>
      <div className="absolute inset-2 rounded-full bg-linear-to-br from-violet-600/30 to-blue-600/30" />
      <svg viewBox="0 0 120 120" className="w-4/5 h-4/5 relative z-10">
        <circle cx="60" cy="50" r="35" fill="#fbbf24" stroke="#1f2937" strokeWidth="3" />
        <circle cx="45" cy="48" r="12" fill="none" stroke="#1f2937" strokeWidth="2.5" />
        <circle cx="75" cy="48" r="12" fill="none" stroke="#1f2937" strokeWidth="2.5" />
        <line x1="57" y1="48" x2="63" y2="48" stroke="#1f2937" strokeWidth="2.5" />
        <line x1="33" y1="48" x2="25" y2="44" stroke="#1f2937" strokeWidth="2.5" />
        <line x1="87" y1="48" x2="95" y2="44" stroke="#1f2937" strokeWidth="2.5" />
        <circle cx="45" cy="48" r="3" fill="#1f2937" />
        <circle cx="75" cy="48" r="3" fill="#1f2937" />
        {isSpeaking ? (
          <path d="M48 68 Q60 78 72 68" fill="none" stroke="#1f2937" strokeWidth="2.5" strokeLinecap="round" />
        ) : (
          <path d="M48 66 Q60 74 72 66" fill="none" stroke="#1f2937" strokeWidth="2.5" strokeLinecap="round" />
        )}
        <path d="M60 52 Q58 56 60 58" fill="none" stroke="#1f2937" strokeWidth="2" strokeLinecap="round" />
        <path d="M36 38 Q45 34 54 37" fill="none" stroke="#1f2937" strokeWidth="2" strokeLinecap="round" />
        <path d="M66 37 Q75 34 84 38" fill="none" stroke="#1f2937" strokeWidth="2" strokeLinecap="round" />
        <rect x="35" y="8" width="50" height="8" rx="2" fill="#4f46e5" stroke="#1f2937" strokeWidth="2" />
        <rect x="50" y="2" width="20" height="10" rx="2" fill="#4f46e5" stroke="#1f2937" strokeWidth="2" />
        <circle cx="60" cy="10" r="2" fill="#fbbf24" stroke="#1f2937" strokeWidth="1.5" />
      </svg>
      {isSpeaking && <div className="absolute inset-0 rounded-full animate-ping bg-emerald-400/20" />}
    </div>
  );
}

// ── Composant principal ─────────────────────────────────────────
export default function InterviewRoom() {
  const { token: interviewToken } = useParams();

  const [status, setStatus] = useState(() =>
    interviewToken ? STATUS.LOADING : STATUS.ERROR
  );
  const [candidat, setCandidat] = useState({ nom: "", email: "", candidat_id: "" });
  const [livekitInfo, setLivekitInfo] = useState({ url: "", token: "", room: "" });
  const [errorMsg, setErrorMsg] = useState(() =>
    interviewToken ? "" : "Aucun token d'entretien fourni dans l'URL."
  );
  const [callDuration, setCallDuration] = useState(0);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [videoEnabled, setVideoEnabled] = useState(true);
  const [isPenpenSpeaking, setIsPenpenSpeaking] = useState(false);
  const [transcript] = useState("");

  const roomRef = useRef(null);
  const localVideoRef = useRef(null);
  const remoteVideoRef = useRef(null);
  const localTracksRef = useRef([]);
  const durationIntervalRef = useRef(null);

  // ── Validation du token ───────────────────────────────────────
  useEffect(() => {
    let cancelled = false;

    if (!interviewToken) return; // handled by lazy initial state

    async function validateToken() {
      try {
        const res = await fetch(`${API_BASE}/interview/validate/${encodeURIComponent(interviewToken)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (cancelled) return;

        if (!data.valid) {
          setStatus(STATUS.ERROR);
          setErrorMsg(data.message || "Token d'entretien invalide ou expiré.");
          return;
        }

        setCandidat({
          nom: data.nom || "Candidat",
          email: data.email || "",
          candidat_id: data.candidat_id || "",
        });
        setLivekitInfo({
          url: data.livekit_url || "ws://localhost:7880",
          token: data.livekit_token || interviewToken,
          room: data.room_name || "",
        });
        setStatus(STATUS.WELCOME);
      } catch (err) {
        if (!cancelled) {
          setStatus(STATUS.ERROR);
          setErrorMsg(`Impossible de valider le token : ${err.message}`);
        }
      }
    }

    validateToken();
    return () => { cancelled = true; };
  }, [interviewToken]);

  // ── Nettoyage ─────────────────────────────────────────────────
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

  // ── Raccrochage ───────────────────────────────────────────────
  const handleEndCall = useCallback(async () => {
    const currentCandidatId = candidat.candidat_id;
    const currentTranscript = transcript;

    setStatus(STATUS.ENDED);
    await cleanup();

    try {
      await fetch(`${API_BASE}/interview/end`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidat_id: currentCandidatId,
          transcription: currentTranscript,
          livekit_token: livekitInfo.token,
        }),
      });
    } catch { /* */ }
  }, [candidat.candidat_id, transcript, livekitInfo.token, cleanup]);

  // ── Connexion LiveKit ─────────────────────────────────────────
  const handleJoinRoom = useCallback(async () => {
    setStatus(STATUS.JOINING);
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
      });
      room.on(RoomEvent.TrackUnsubscribed, (track) => track.detach());
      room.on(RoomEvent.ActiveSpeakersChanged, (speakers) => {
        const remoteSpeaker = speakers.find((s) => !s.identity?.startsWith("candidat"));
        setIsPenpenSpeaking(!!remoteSpeaker);
      });
      room.on(RoomEvent.Disconnected, () => handleEndCall());

      const tracks = await createLocalTracks({ audio: true, video: true });
      localTracksRef.current = tracks;

      const localVideoTrack = tracks.find((t) => t.kind === "video");
      if (localVideoTrack && localVideoRef.current) {
        localVideoTrack.attach(localVideoRef.current);
      }

      await room.connect(livekitInfo.url, livekitInfo.token);
      for (const track of tracks) {
        await room.localParticipant.publishTrack(track);
      }

      durationIntervalRef.current = setInterval(() => {
        setCallDuration((d) => d + 1);
      }, 1000);

      setStatus(STATUS.CONNECTED);
    } catch (err) {
      setErrorMsg(`Erreur de connexion : ${err.message}`);
      setStatus(STATUS.ERROR);
      await cleanup();
    }
  }, [livekitInfo, handleEndCall, cleanup]);

  // Nettoyage au démontage
  useEffect(() => () => { cleanup(); }, [cleanup]);

  const formatDuration = (s) => {
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return `${m.toString().padStart(2, "0")}:${sec.toString().padStart(2, "0")}`;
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

  // ── LOADING ──────────────────────────────────────────────────
  if (status === STATUS.LOADING) {
    return (
      <div className="min-h-screen bg-gray-950 flex items-center justify-center">
        <div className="text-center">
          <div className="w-16 h-16 rounded-full border-4 border-violet-500/30 border-t-violet-500 animate-spin mx-auto mb-6" />
          <p className="text-gray-400 text-lg font-medium">Connexion à la salle d'entretien...</p>
          <p className="text-gray-600 text-sm mt-2">Validation de votre token de session</p>
        </div>
      </div>
    );
  }

  // ── ERROR ────────────────────────────────────────────────────
  if (status === STATUS.ERROR) {
    return (
      <div className="min-h-screen bg-gray-950 flex items-center justify-center p-4">
        <div className="bg-gray-900 border-2 border-red-500/30 rounded-2xl p-8 max-w-md w-full text-center">
          <div className="w-16 h-16 rounded-full bg-red-500/10 flex items-center justify-center mx-auto mb-4 border-2 border-red-500/30">
            <svg viewBox="0 0 24 24" fill="none" stroke="#ef4444" strokeWidth="2" className="w-8 h-8">
              <circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
          </div>
          <h2 className="text-xl font-bold text-white mb-2">Erreur de connexion</h2>
          <p className="text-gray-400 mb-6">{errorMsg}</p>
          <button onClick={() => window.close()} className="px-6 py-3 bg-red-600 hover:bg-red-700 text-white rounded-xl font-bold transition-colors border-2 border-red-500/50 hover:border-red-500">
            <span className="flex items-center gap-2 justify-center">{Icons.logOut}Fermer</span>
          </button>
        </div>
      </div>
    );
  }

  // ── WELCOME ──────────────────────────────────────────────────
  if (status === STATUS.WELCOME) {
    return (
      <div className="min-h-screen bg-gray-950 flex items-center justify-center p-4">
        <div className="max-w-md w-full text-center">
          <div className="flex justify-center mb-8">
            <ProfessorPenpenAvatar size="lg" isSpeaking={false} />
          </div>
          <h1 className="text-3xl font-black text-white mb-2">Bienvenue, {candidat.nom}</h1>
          <p className="text-lg text-gray-400 mb-8">
            à votre entretien vocal avec le <span className="text-violet-400 font-bold">Professeur Penpen</span>
          </p>
          <div className="bg-gray-900 border-2 border-gray-800 rounded-xl p-4 mb-8 text-left space-y-3">
            <div className="flex items-center gap-3 text-sm text-gray-300">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-5 h-5 text-emerald-400 shrink-0">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" /><path d="M19 10v2a7 7 0 0 1-14 0v-2" /><line x1="12" y1="19" x2="12" y2="23" />
              </svg>
              <span>Microphone et caméra seront activés</span>
            </div>
            <div className="flex items-center gap-3 text-sm text-gray-300">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-5 h-5 text-violet-400 shrink-0">
                <rect x="2" y="3" width="20" height="14" rx="2" ry="2" /><line x1="8" y1="21" x2="16" y2="21" /><line x1="12" y1="17" x2="12" y2="21" />
              </svg>
              <span>Entretien en direct avec l'Agent Vocal IA</span>
            </div>
            <div className="flex items-center gap-3 text-sm text-gray-300">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-5 h-5 text-amber-400 shrink-0">
                <circle cx="12" cy="12" r="10" /><polyline points="12 6 12 12 16 14" />
              </svg>
              <span>Durée estimée : 15-20 minutes</span>
            </div>
          </div>
          <button onClick={handleJoinRoom} className="w-full py-4 px-8 bg-violet-600 hover:bg-violet-500 text-white text-lg font-bold rounded-xl border-2 border-violet-400/30 hover:border-violet-400 transition-all duration-200 shadow-lg shadow-violet-600/20 hover:shadow-violet-600/40 active:scale-[0.98]">
            <span className="flex items-center gap-3 justify-center">{Icons.video}Rejoindre le salon virtuel</span>
          </button>
        </div>
      </div>
    );
  }

  // ── ENDED ─────────────────────────────────────────────────────
  if (status === STATUS.ENDED) {
    return (
      <div className="min-h-screen bg-gray-950 flex items-center justify-center p-4">
        <div className="text-center max-w-md">
          <div className="w-20 h-20 rounded-full bg-emerald-500/10 border-2 border-emerald-500/30 flex items-center justify-center mx-auto mb-6">
            <svg viewBox="0 0 24 24" fill="none" stroke="#10b981" strokeWidth="2" className="w-10 h-10"><polyline points="20 6 9 17 4 12" /></svg>
          </div>
          <h2 className="text-2xl font-bold text-white mb-2">Entretien terminé</h2>
          <p className="text-gray-400 mb-2">Merci, {candidat.nom}, d'avoir participé à cet entretien.</p>
          <p className="text-gray-500 text-sm mb-6">Votre évaluation est en cours de traitement. Le recruteur recevra une notification dès qu'elle sera disponible.</p>
          <button onClick={() => window.close()} className="px-6 py-3 bg-gray-800 hover:bg-gray-700 text-white rounded-xl font-bold border-2 border-gray-700 hover:border-gray-600 transition-colors">
            <span className="flex items-center gap-2 justify-center">{Icons.logOut}Fermer cette fenêtre</span>
          </button>
        </div>
      </div>
    );
  }

  // ── CONNECTED / JOINING (interface Google Meet) ───────────────
  return (
    <div className="min-h-screen bg-gray-950 flex flex-col">
      {/* Header */}
      <header className="bg-gray-900/80 backdrop-blur-sm border-b border-gray-800 px-4 py-3 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-violet-600/20 border border-violet-500/30 flex items-center justify-center">
            <svg viewBox="0 0 24 24" fill="none" stroke="#8b5cf6" strokeWidth="2" className="w-4 h-4">
              <polygon points="23 7 16 12 23 17 23 7" /><rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
            </svg>
          </div>
          <div>
            <h1 className="text-sm font-bold text-white">Entretien avec {candidat.nom}</h1>
            <p className="text-xs text-gray-500 flex items-center gap-1.5">
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
              Professeur Penpen
              <span className="mx-1">•</span>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-3 h-3 inline"><circle cx="12" cy="12" r="10" /><polyline points="12 6 12 12 16 14" /></svg>
              {formatDuration(callDuration)}
            </p>
          </div>
        </div>
        {status === STATUS.JOINING && (
          <div className="flex items-center gap-2 text-sm text-amber-400 font-medium">
            <div className="w-4 h-4 rounded-full border-2 border-amber-400/30 border-t-amber-400 animate-spin" />
            Connexion en cours...
          </div>
        )}
        {status === STATUS.CONNECTED && (
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-400 bg-emerald-500/10 px-3 py-1.5 rounded-full border border-emerald-500/30">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
            En direct
          </span>
        )}
      </header>

      {/* Zone vidéo */}
      <div className="flex-1 flex items-center justify-center bg-gray-950 p-4 relative">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full max-w-5xl h-full max-h-[70vh]">
          {/* Remote: Professeur Penpen */}
          <div className="relative bg-gray-900 rounded-2xl border-2 border-gray-800 overflow-hidden flex items-center justify-center">
            <video ref={remoteVideoRef} autoPlay playsInline className="absolute inset-0 w-full h-full object-cover" />
            <div className="flex flex-col items-center gap-3">
              <ProfessorPenpenAvatar size="md" isSpeaking={isPenpenSpeaking} />
              <p className="text-sm font-semibold text-gray-400">Professeur Penpen</p>
              {isPenpenSpeaking && <span className="text-xs text-emerald-400 font-medium animate-pulse">En train de parler...</span>}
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
                  <svg viewBox="0 0 24 24" fill="none" stroke="#8b5cf6" strokeWidth="2" className="w-8 h-8"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" /><circle cx="12" cy="7" r="4" /></svg>
                </div>
                <p className="text-sm font-semibold text-gray-400">{candidat.nom}</p>
              </div>
            )}
            <div className="absolute bottom-3 left-3 bg-gray-900/80 backdrop-blur-sm rounded-lg px-3 py-1.5 border border-gray-700/50">
              <p className="text-xs font-medium text-gray-300 flex items-center gap-1.5">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-3 h-3"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" /><circle cx="12" cy="7" r="4" /></svg>
                {candidat.nom}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Contrôles */}
      <footer className="bg-gray-900/80 backdrop-blur-sm border-t border-gray-800 px-4 py-4 flex items-center justify-center gap-4 shrink-0">
        <button onClick={toggleAudio} disabled={status === STATUS.JOINING}
          className={`w-14 h-14 rounded-full flex items-center justify-center transition-all duration-200 border-2 ${audioEnabled ? "bg-gray-800 hover:bg-gray-700 text-white border-gray-700" : "bg-red-600/20 hover:bg-red-600/30 text-red-400 border-red-500/30"} disabled:opacity-50 disabled:cursor-not-allowed`}
          title={audioEnabled ? "Couper le micro" : "Activer le micro"}
        >{audioEnabled ? Icons.mic : Icons.micOff}</button>

        <button onClick={handleEndCall} disabled={status === STATUS.JOINING}
          className="w-14 h-14 rounded-full bg-red-600 hover:bg-red-500 text-white flex items-center justify-center transition-all duration-200 border-2 border-red-500/30 hover:border-red-400 disabled:opacity-50 disabled:cursor-not-allowed"
          title="Quitter l'entretien"
        >{Icons.phoneSlash}</button>

        <button onClick={toggleVideo} disabled={status === STATUS.JOINING}
          className={`w-14 h-14 rounded-full flex items-center justify-center transition-all duration-200 border-2 ${videoEnabled ? "bg-gray-800 hover:bg-gray-700 text-white border-gray-700" : "bg-red-600/20 hover:bg-red-600/30 text-red-400 border-red-500/30"} disabled:opacity-50 disabled:cursor-not-allowed`}
          title={videoEnabled ? "Couper la caméra" : "Activer la caméra"}
        >{videoEnabled ? Icons.cam : Icons.camOff}</button>
      </footer>
    </div>
  );
}
