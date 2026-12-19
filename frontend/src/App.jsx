import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import Sidebar from './components/layout/Sidebar';
import DocumentsPage from './pages/DocumentsPage';
import SystemPage from './pages/SystemPage';
import SemanticSearchPage from './pages/SemanticSearchPage';
import HybridSearchPage from './pages/HybridSearchPage';
import RerankPage from './pages/RerankPage';
import ChatPage from './pages/ChatPage';
import EvaluationPage from './pages/EvaluationPage';
import LandingPage from './pages/LandingPage';
import DashboardPage from './pages/DashboardPage';
import UploadPage from './pages/UploadPage';
import HistoryPage from './pages/HistoryPage';
import SettingsPage from './pages/SettingsPage';

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Sidebar />
        <main className="main-area">
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/documents" element={<DocumentsPage />} />
            <Route path="/upload" element={<UploadPage />} />
            <Route path="/search" element={<HybridSearchPage />} />
            <Route path="/search/semantic" element={<SemanticSearchPage />} />
            <Route path="/search/hybrid" element={<HybridSearchPage />} />
            <Route path="/search/rerank" element={<RerankPage />} />
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/evaluation" element={<EvaluationPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/system" element={<SystemPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
