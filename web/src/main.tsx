import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import "./index.css";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { ScopeProvider } from "./state/scope";
import Overview from "./pages/Overview";
import Workflow from "./pages/Workflow";
import Anomalies from "./pages/Anomalies";
import Incidents from "./pages/Incidents";
import Predictions from "./pages/Predictions";
import Recommendations from "./pages/Recommendations";
import Replay from "./pages/Replay";
import Ask from "./pages/Ask";
import Report from "./pages/Report";

const queryClient = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false } } });

function Pages() {
  const { pathname } = useLocation();
  return (
    <ErrorBoundary resetKey={pathname}>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/workflow" element={<Workflow />} />
        <Route path="/anomalies" element={<Anomalies />} />
        <Route path="/incidents" element={<Incidents />} />
        <Route path="/predictions" element={<Predictions />} />
        <Route path="/recommendations" element={<Recommendations />} />
        <Route path="/replay" element={<Replay />} />
        <Route path="/ask" element={<Ask />} />
        <Route path="/report" element={<Report />} />
      </Routes>
    </ErrorBoundary>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <ScopeProvider>
        <BrowserRouter>
          <Layout>
            <Pages />
          </Layout>
        </BrowserRouter>
      </ScopeProvider>
    </QueryClientProvider>
  </StrictMode>,
);
