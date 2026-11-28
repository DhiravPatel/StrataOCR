import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../lib/auth";
import { Button } from "./ui";

interface NavItem {
  to: string;
  label: string;
  adminOnly?: boolean;
  /** Hidden unless the caller has this permission. */
  permission?: string;
  note?: string;
}

export const NAV: NavItem[] = [
  { to: "/", label: "Dashboard" },
  { to: "/workspace", label: "OCR Workspace" },
  { to: "/documents", label: "Documents" },
  { to: "/jobs", label: "Batch Jobs" },
  { to: "/models", label: "Model Registry" },
  { to: "/datasets", label: "Datasets", adminOnly: true },
  { to: "/experiments", label: "Experiments", adminOnly: true },
  { to: "/evaluation", label: "Evaluation" },
  { to: "/annotation", label: "Annotation", permission: "annotations:read" },
  { to: "/audit", label: "Audit log", permission: "audit:read" },
  { to: "/settings", label: "Settings" },
];

export function Layout() {
  const { identity, mode, signOut, can } = useAuth();
  const isAdmin = identity?.role === "admin";
  return (
    <div className="flex min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2 focus:shadow">
        Skip to main content
      </a>
      <aside className="flex w-56 shrink-0 flex-col border-r border-slate-200 bg-slate-900 text-slate-100">
        <div className="px-4 py-4">
          <p className="text-lg font-semibold">StrataOCR Studio</p>
          <p className="text-xs text-slate-300">Self-hosted OCR platform</p>
        </div>
        <nav aria-label="Primary" className="flex-1 px-2">
          <ul className="space-y-0.5">
            {NAV.filter((item) => !item.permission || can(item.permission)).map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.to === "/"}
                  className={({ isActive }) =>
                    `flex items-center justify-between rounded-md px-3 py-2 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-300 ${
                      isActive ? "bg-slate-700 font-semibold text-white" : "text-slate-200 hover:bg-slate-800"
                    }`
                  }
                >
                  <span>{item.label}</span>
                  {item.adminOnly && !isAdmin ? <span className="text-[10px] uppercase text-slate-300">admin</span> : null}
                  {item.note ? <span className="text-[10px] uppercase text-slate-300">{item.note}</span> : null}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <div className="border-t border-slate-700 px-4 py-3 text-xs">
          {identity ? (
            <p className="text-slate-200">
              Signed in as <span className="font-semibold text-white">{identity.name}</span>
              <br />
              role: <span className="font-semibold text-white">{identity.role}</span>
              <br />
              via: <span className="text-white">{mode === "session" ? "password session" : "API key"}</span>
            </p>
          ) : null}
          <Button variant="secondary" className="mt-2 w-full" onClick={() => void signOut()}>
            Sign out
          </Button>
        </div>
      </aside>
      <main id="main" tabIndex={-1} className="min-w-0 flex-1 px-6 py-6 lg:px-8">
        <Outlet />
      </main>
    </div>
  );
}
