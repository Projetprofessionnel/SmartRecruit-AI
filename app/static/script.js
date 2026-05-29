document.addEventListener("DOMContentLoaded", () => {
  const participantNameInput = document.getElementById("participantName");
  const roomNameInput = document.getElementById("roomName");
  const startInterviewButton = document.getElementById("startInterview");
  const statusDiv = document.getElementById("status");
  const errorDiv = document.getElementById("error");
  const livekitVideo = document.getElementById("livekit-video");

  let room;

  startInterviewButton.addEventListener("click", async () => {
    const participantName = participantNameInput.value.trim();
    const roomName = roomNameInput.value.trim();

    if (!participantName || !roomName) {
      errorDiv.textContent = "Veuillez entrer votre nom et le nom de la salle.";
      return;
    }

    statusDiv.textContent = "Connexion en cours...";
    errorDiv.textContent = "";
    startInterviewButton.disabled = true;

    try {
      // 1. Récupérer le token depuis FastAPI
      const response = await fetch(
        `/token?participant_name=${encodeURIComponent(participantName)}&room_name=${encodeURIComponent(roomName)}`,
      );

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || `Erreur HTTP: ${response.status}`);
      }

      const data = await response.json();
      const token = data.token;
      const livekitUrl = data.livekit_url;

      if (!token || !livekitUrl) {
        throw new Error(
          "Jeton ou URL LiveKit manquant dans la réponse du serveur.",
        );
      }

      // 2. Connexion LiveKit
      room = new LiveKit.Room();

      room.on(LiveKit.RoomEvent.Connected, async () => {
        statusDiv.textContent = `Connecté à la salle "${roomName}" en tant que "${participantName}"`;

        livekitVideo.style.display = "block";

        // Activer le micro
        await room.localParticipant.setMicrophoneEnabled(true);
        statusDiv.textContent += " - Microphone activé.";

        // Écoute des pistes distantes
        room.on(
          LiveKit.RoomEvent.TrackSubscribed,
          (track, publication, participant) => {
            if (
              track.kind === LiveKit.Track.Kind.Audio ||
              track.kind === LiveKit.Track.Kind.Video
            ) {
              const element = track.attach();

              if (element.tagName === "VIDEO") {
                livekitVideo.srcObject = element.srcObject;
                livekitVideo.play();
              } else if (element.tagName === "AUDIO") {
                document.body.appendChild(element);
              }
            }
          },
        );
      });

      room.on(LiveKit.RoomEvent.Disconnected, () => {
        statusDiv.textContent = "Déconnecté de la salle.";
        livekitVideo.style.display = "none";
        startInterviewButton.disabled = false;
      });

      await room.connect(livekitUrl, token);
    } catch (error) {
      console.error("Erreur lors de la connexion LiveKit:", error);
      errorDiv.textContent = `Erreur: ${error.message}`;
      statusDiv.textContent = "Échec de la connexion.";
      startInterviewButton.disabled = false;
    }
  });
});
