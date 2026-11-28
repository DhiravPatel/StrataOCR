import { useCallback, useContext, useEffect } from "react";
import { UNSAFE_DataRouterContext, useBlocker, type BlockerFunction } from "react-router-dom";
import { ConfirmDialog } from "./ui";

/**
 * Asks before in-app navigation (links, back/forward inside Studio) while `when` is true. Uses React Router's
 * `useBlocker`, which needs a data router (the app uses `createBrowserRouter`); under a plain `<MemoryRouter>`
 * / `<BrowserRouter>` it renders nothing. Reload / tab close is covered separately by `beforeunload`.
 */
export function UnsavedChangesGuard({ when }: { when: boolean }) {
  const dataRouter = useContext(UNSAFE_DataRouterContext);
  return dataRouter ? <NavigationPrompt when={when} /> : null;
}

function NavigationPrompt({ when }: { when: boolean }) {
  const shouldBlock = useCallback<BlockerFunction>(
    ({ currentLocation, nextLocation }) => when && (currentLocation.pathname !== nextLocation.pathname || currentLocation.search !== nextLocation.search),
    [when],
  );
  const blocker = useBlocker(shouldBlock);
  const blocked = blocker.state === "blocked";
  useEffect(() => {
    if (blocked && !when) blocker.reset?.();
  }, [blocked, when, blocker]);
  const stay = useCallback(() => blocker.reset?.(), [blocker]);
  return (
    <ConfirmDialog open={blocked} title="Leave without saving?" confirmLabel="Discard changes and leave" onConfirm={() => blocker.proceed?.()} onCancel={stay}>
      <p>This annotation has unsaved changes. If you leave now they are lost. Choose Cancel to stay and save a revision first.</p>
    </ConfirmDialog>
  );
}
