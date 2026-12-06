import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../lib/auth";
import { Button } from "./ui";

type IconName = "home" | "scan" | "docs" | "jobs" | "models" | "data" | "flask" | "chart" | "pen" | "log" | "gear";

interface NavItem {
  to: string;
  label: string;
  group: string;
  icon: IconName;
  adminOnly?: boolean;
  /** Hidden unless the caller has this permission. */
  permission?: string;
  note?: string;
}

export const NAV: NavItem[] = [
  { to: "/", label: "Dashboard", group: "Overview", icon: "home" },
  { to: "/workspace", label: "OCR Workspace", group: "Read", icon: "scan" },
  { to: "/documents", label: "Documents", group: "Read", icon: "docs" },
  { to: "/jobs", label: "Batch Jobs", group: "Read", icon: "jobs" },
  { to: "/annotation", label: "Annotation", group: "Read", icon: "pen", permission: "annotations:read" },
  { to: "/models", label: "Model Registry", group: "Models", icon: "models" },
  { to: "/datasets", label: "Datasets", group: "Models", icon: "data", adminOnly: true },
  { to: "/experiments", label: "Experiments", group: "Models", icon: "flask", adminOnly: true },
  { to: "/evaluation", label: "Evaluation", group: "Models", icon: "chart" },
  { to: "/audit", label: "Audit log", group: "Admin", icon: "log", permission: "audit:read" },
  { to: "/settings", label: "Settings", group: "Admin", icon: "gear" },
];

const ICON_PATHS: Record<IconName, string> = {
  home: "M3 9.5 10 3l7 6.5V17h-4.5v-5h-5v5H3z",
  scan: "M3 7V3h4M13 3h4v4M17 13v4h-4M7 17H3v-4M3 10h14",
  docs: "M5 2.5h7l3.5 3.5v11.5h-10.5zM12 2.5V6h3.5M7.5 10h5M7.5 13h5",
  jobs: "M3 4.5h14M3 10h14M3 15.5h14M6 3v3M11 8.5v3M8 14v3",
  models: "M10 2.5 17 6v8l-7 3.5L3 14V6zM3 6l7 3.5L17 6M10 9.5v8",
  data: "M3.5 5c0-1.4 2.9-2.5 6.5-2.5s6.5 1.1 6.5 2.5-2.9 2.5-6.5 2.5S3.5 6.4 3.5 5zM3.5 5v5c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5V5M3.5 10v5c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5v-5",
  flask: "M7.5 2.5h5M8.5 2.5v5L4 15.5c-.5 1 .2 2 1.3 2h9.4c1.1 0 1.8-1 1.3-2L11.5 7.5v-5M6 12.5h8",
  chart: "M3 17V3M3 17h14M6.5 14V9.5M10 14V6M13.5 14v-3",
  pen: "M3 17l1-4L13.5 3.5l3 3L7 16zM11.5 5.5l3 3",
  log: "M4 3h12v14H4zM7 7h6M7 10h6M7 13h3.5",
  gear: "M10 7.25a2.75 2.75 0 1 0 0 5.5 2.75 2.75 0 0 0 0-5.5zM10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M4.7 15.3l1.4-1.4M13.9 6.1l1.4-1.4",
};

function Icon({ name }: { name: IconName }) {
  return (
    <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className="shrink-0">
      <path d={ICON_PATHS[name]} />
    </svg>
  );
}

function initials(name: string): string {
  const parts = name.trim().split(/[\s._-]+/).filter(Boolean);
  return ((parts[0]?.[0] ?? "?") + (parts[1]?.[0] ?? "")).toUpperCase();
}

export function Layout() {
  const { identity, mode, signOut, can } = useAuth();
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const isAdmin = identity?.role === "admin";
  const visible = NAV.filter((item) => !item.permission || can(item.permission));
  const groups = [...new Set(visible.map((i) => i.group))];
  return (
    <div className="flex min-h-screen bg-slate-50">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:bg-white focus:px-3 focus:py-2 focus:shadow">
        Skip to main content
      </a>
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col overflow-y-auto bg-slate-900 text-slate-100">
        <div className="flex items-center gap-2.5 border-b border-slate-800 px-5 py-5">
          <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
            <rect width="32" height="32" fill="#2c2820" />
            <path d="M7 10.5h18" stroke="#dcb877" strokeWidth="3" strokeLinecap="round" />
            <path d="M7 16h13" stroke="#c28424" strokeWidth="3" strokeLinecap="round" />
            <path d="M7 21.5h18" stroke="#b04a2a" strokeWidth="3" strokeLinecap="round" />
          </svg>
          <div>
            <p className="text-[15px] font-semibold leading-tight">StrataOCR Studio</p>
            <p className="text-xs text-slate-300">Self-hosted OCR platform</p>
          </div>
        </div>
        <nav aria-label="Primary" className="flex-1 px-3 py-4">
          {groups.map((group) => (
            <div key={group} className="mb-4">
              <p className="px-2 pb-1.5 font-mono text-[10.5px] uppercase tracking-[0.12em] text-slate-400" aria-hidden="true">
                {group}
              </p>
              <ul className="space-y-0.5">
                {visible
                  .filter((item) => item.group === group)
                  .map((item) => (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        end={item.to === "/"}
                        className={({ isActive }) =>
                          `flex items-center gap-2.5 border-l-[3px] px-2.5 py-2 text-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-sand ${
                            isActive ? "border-sand bg-slate-800 font-semibold text-white" : "border-transparent text-slate-300 hover:bg-slate-800 hover:text-white"
                          }`
                        }
                      >
                        <Icon name={item.icon} />
                        <span className="flex-1">{item.label}</span>
                        {item.adminOnly && !isAdmin ? <span className="text-[10px] uppercase text-slate-300">admin</span> : null}
                        {item.note ? <span className="text-[10px] uppercase text-slate-300">{item.note}</span> : null}
                      </NavLink>
                    </li>
                  ))}
              </ul>
            </div>
          ))}
        </nav>
        <div className="border-t border-slate-800 px-4 py-4 text-xs">
          {identity ? (
            <div className="flex items-start gap-3">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center bg-sand font-mono text-[13px] font-semibold text-slate-900" aria-hidden="true">
                {initials(identity.name)}
              </span>
              <p className="min-w-0 leading-relaxed text-slate-300">
                Signed in as <span className="break-words font-semibold text-white">{identity.name}</span>
                <br />
                role: <span className="font-semibold text-white">{identity.role}</span>
                <br />
                via: <span className="text-white">{mode === "session" ? "password session" : "API key"}</span>
              </p>
            </div>
          ) : null}
          <Button variant="secondary" className="mt-3 w-full" onClick={() => void signOut().then(() => navigate("/signin", { replace: true }))}>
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
