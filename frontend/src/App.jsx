import { Routes, Route } from "react-router-dom";
import SystemStatus from "./components/SystemStatus";
import LangGraphVisualizer from "./components/LangGraphVisualizer";
import CandidatesTable from "./components/CandidatesTable";
import InterviewRoom from "./components/InterviewRoom";
import LiveKitRoomWindow from "./components/LiveKitRoomWindow";

function HomePage() {
  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center h-16 gap-4">
            <div className="w-9 h-9 rounded-lg bg-linear-to-br from-emerald-500 to-emerald-700 flex items-center justify-center shadow-sm">
              <i className="fas fa-robot text-white text-sm" />
            </div>
            <div>
              <h1 className="text-base font-black text-gray-900 tracking-tight">
                AI Recruiter Agent
              </h1>
              <p className="text-[11px] text-gray-500 font-medium">
                Pipeline multi-agents — Sourcing → Matching → Entretien → Évaluation
              </p>
            </div>
            <div className="ml-auto flex items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700 bg-emerald-50 px-3 py-1.5 rounded-full border border-emerald-200">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                API: localhost:8081
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <SystemStatus />
        <LangGraphVisualizer />
        <CandidatesTable />
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-200 bg-white mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5">
          <p className="text-xs text-gray-400 text-center font-medium">
            AI Recruiter Agent v2.0 — Propulsé par LangGraph, LiveKit & FastAPI
          </p>
        </div>
      </footer>
    </div>
  );
}

function App() {
  return (
    <Routes>
      <Route path="/interview/:token" element={<InterviewRoom />} />
      <Route path="/room" element={<LiveKitRoomWindow />} />
      <Route path="*" element={<HomePage />} />
    </Routes>
  );
}

export default App;
