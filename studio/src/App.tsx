import { useState } from "react";
import { Navigate, Route, RouterProvider, Routes, createBrowserRouter, useLocation } from "react-router-dom";
import { AuthProvider, useAuth } from "./lib/auth";
import { Layout } from "./components/Layout";
import { Loading } from "./components/ui";
import { SignIn } from "./pages/SignIn";
import { Landing } from "./pages/Landing";
import { Help } from "./pages/Help";
import { Dashboard } from "./pages/Dashboard";
import { Workspace } from "./pages/Workspace";
import { Documents } from "./pages/Documents";
import { Jobs } from "./pages/Jobs";
import { Models } from "./pages/Models";
import { Datasets } from "./pages/Datasets";
import { Experiments } from "./pages/Experiments";
import { Evaluation } from "./pages/Evaluation";
import { Annotation } from "./pages/Annotation";
import { AnnotationEditor } from "./pages/AnnotationEditor";
import { Settings } from "./pages/Settings";
import { Audit } from "./pages/Audit";

export function AppRoutes() {
  const { identity, restoring, sessionExpired } = useAuth();
  const { pathname } = useLocation();
  if (restoring) {
    return (
      <main id="main" className="p-8">
        <Loading label="Restoring session…" />
      </main>
    );
  }
  // The setup guide is public documentation: the same page signed in or out.
  if (pathname === "/help") return <Help />;
  if (!identity) {
    // Signed out: "/" is the public landing page; every other path (deep links, /signin) asks to sign in and
    // keeps the URL, so the user lands where they were going. An ended session goes straight back to sign-in.
    return pathname === "/" && !sessionExpired ? <Landing /> : <SignIn />;
  }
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
        <Route path="annotation/:id" element={<AnnotationEditor />} />
        <Route path="audit" element={<Audit />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}

/** Future flags shared by the app router and data-router tests (opt in to v7 behaviour, no console warnings). */
export const ROUTER_FUTURE = {
  v7_relativeSplatPath: true,
  v7_fetcherPersist: true,
  v7_normalizeFormMethod: true,
  v7_partialHydration: true,
  v7_skipActionErrorRevalidation: true,
} as const;

/** A single splat route rendering the declarative <AppRoutes/>; a data router is needed for `useBlocker`
 *  (the annotation editor's unsaved-changes guard). */
export const APP_ROUTE_OBJECTS = [{ path: "*", element: <AppRoutes /> }];

export function App() {
  const [router] = useState(() => createBrowserRouter(APP_ROUTE_OBJECTS, { future: ROUTER_FUTURE }));
  return (
    <AuthProvider>
      <RouterProvider router={router} future={{ v7_startTransition: true }} />
    </AuthProvider>
  );
}
