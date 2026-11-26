import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./lib/auth";
import { Layout } from "./components/Layout";
import { Loading } from "./components/ui";
import { SignIn } from "./pages/SignIn";
import { Dashboard } from "./pages/Dashboard";
import { Workspace } from "./pages/Workspace";
import { Documents } from "./pages/Documents";
import { Jobs } from "./pages/Jobs";
import { Models } from "./pages/Models";
import { Datasets } from "./pages/Datasets";
import { Experiments } from "./pages/Experiments";
import { Evaluation } from "./pages/Evaluation";
import { Annotation } from "./pages/Annotation";
import { Settings } from "./pages/Settings";

export function AppRoutes() {
  const { identity, restoring } = useAuth();
  if (restoring) {
    return (
      <main id="main" className="p-8">
        <Loading label="Restoring session…" />
      </main>
    );
  }
  if (!identity) return <SignIn />;
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="workspace" element={<Workspace />} />
        <Route path="documents" element={<Documents />} />
        <Route path="jobs" element={<Jobs />} />
        <Route path="models" element={<Models />} />
        <Route path="datasets" element={<Datasets />} />
        <Route path="experiments" element={<Experiments />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="annotation" element={<Annotation />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}

export function App() {
  return (
    <AuthProvider>
      <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </BrowserRouter>
    </AuthProvider>
  );
}
