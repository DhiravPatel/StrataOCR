import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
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
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const isAdmin = identity?.role === "admin";
  return (
    <div className="flex min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2 focus:shadow">
        Skip to main content
      </a>
      <aside className="sticky top-0 flex h-screen w-56 shrink-0 flex-col overflow-y-auto bg-slate-900 text-slate-100">
        <div className="flex items-center gap-2.5 px-4 py-5">
          <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
            <rect width="32" height="32" rx="7" fill="#2c2820" />
            <path d="M7 10.5h18" stroke="#dcb877" strokeWidth="3" strokeLinecap="round" />
            <path d="M7 16h13" stroke="#c28424" strokeWidth="3" strokeLinecap="round" />
            <path d="M7 21.5h18" stroke="#b04a2a" strokeWidth="3" strokeLinecap="round" />
          </svg>
          <div>
            <p className="text-[15px] font-semibold leading-tight">StrataOCR Studio</p>
            <p className="text-xs text-slate-300">Self-hosted OCR platform</p>
          </div>
        </div>
        <nav aria-label="Primary" className="flex-1 px-2">
          <ul className="space-y-0.5">
            {NAV.filter((item) => !item.permission || can(item.permission)).map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.to === "/"}
                  className={({ isActive }) =>
                    `flex items-center justify-between rounded-lg border-l-[3px] px-3 py-2 text-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-sand ${
                      isActive ? "border-sand bg-slate-800 font-semibold text-white" : "border-transparent text-slate-200 hover:bg-slate-800"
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
          <Button variant="secondary" className="mt-2 w-full" onClick={() => void signOut().then(() => navigate("/signin", { replace: true }))}>
            Sign out
          </Button>
        </div>
      </aside>
      <main id="main" tabIndex={-1} className="min-w-0 flex-1 px-6 py-8 lg:px-10">
        <div key={pathname.split("/")[1] ?? ""} className="studio-enter">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
