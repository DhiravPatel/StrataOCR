import { useId, useState, type FormEvent } from "react";
import type { AnnotationExport, DatasetSplit } from "../api/types";
import { useApi } from "../lib/auth";
import { useAsync, useInterval } from "../lib/hooks";
import { downloadBlob, formatBytes, formatNumber, formatTime, shortHash } from "../lib/format";
import { Button, Card, ConfirmDialog, ErrorNotice, LiveStatus, Loading, StatusBadge } from "./ui";

export const DATASET_ID_RE = /^[a-z0-9][a-z0-9._-]{2,79}$/;
export const VERSION_RE = /^\d+\.\d+\.\d+$/;
export const LICENSE_UNVERIFIED_TEXT =
  "License UNVERIFIED — this dataset cannot be used for training or evaluation until a human records the license/consent evidence in manifest.yaml";
const POLL_MS = 1500;
const UNFINISHED = new Set(["queued", "running"]);

export function ValidationSummary({ exp }: { exp: AnnotationExport }) {
  const v = exp.validation;
  if (exp.status !== "succeeded" && !v) return null;
  return (
    <div className="mt-2 space-y-2 text-sm">
      {!v || v.license_blocked ? (
        <p role="note" aria-label="License status" className="rounded border-l-4 border-red-700 bg-red-50 p-2 font-semibold text-red-950">
          {LICENSE_UNVERIFIED_TEXT}
        </p>
      ) : (
        <p className="rounded border-l-4 border-amber-600 bg-amber-50 p-2 text-amber-950">
          The validator reported no license block, which is unexpected for a fresh export. Check manifest.yaml before any use.
        </p>
      )}
      {v ? (
        <>
          <p>
            Structure: <StatusBadge status={v.structure_ok ? "succeeded" : "failed"} label={v.structure_ok ? "valid" : "invalid"} />
          </p>
          {v.errors.length ? (
            <ul aria-label="Validation errors" className="list-disc pl-5 text-red-900">
              {v.errors.map((e, i) => (
                <li key={i}>
                  <span className="font-mono text-xs">{e.code}</span>: {e.message}
                </li>
              ))}
            </ul>
          ) : null}
          {Object.keys(v.stats ?? {}).length ? (
            <details>
              <summary className="cursor-pointer text-xs font-medium">Validator stats</summary>
              <dl className="mt-1 grid grid-cols-[max-content_1fr] gap-x-3 text-xs">
                {Object.entries(v.stats).map(([k, val]) => (
                  <div key={k} className="contents">
                    <dt className="text-slate-600">{k}</dt>
                    <dd className="break-all">{typeof val === "object" && val !== null ? JSON.stringify(val) : formatNumber(val)}</dd>
                  </div>
                ))}
              </dl>
            </details>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

/** Admin-only: export APPROVED annotations as a dataset archive (never used for training automatically). */
export function AnnotationExports() {
  const api = useApi();
  const list = useAsync((s) => api.listAnnotationExports(s), [api]);
  const [datasetId, setDatasetId] = useState("");
  const [version, setVersion] = useState("0.1.0");
  const [split, setSplit] = useState<DatasetSplit>("test");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const [toDelete, setToDelete] = useState<AnnotationExport | null>(null);
  const [deleting, setDeleting] = useState(false);
  const fid = { ds: useId(), ver: useId(), split: useId(), desc: useId() };

  const items = list.data ?? [];
  useInterval(list.reload, POLL_MS, items.some((e) => UNFINISHED.has(e.status)));

  const idOk = DATASET_ID_RE.test(datasetId);
  const verOk = VERSION_RE.test(version);
  const descOk = description.trim() === "" || description.trim().length >= 3;

  async function create(e: FormEvent) {
    e.preventDefault();
    if (!idOk || !verOk || !descOk) return;
    setBusy(true);
    setError(null);
    setNotice("");
    try {
      const exp = await api.createAnnotationExport({
        dataset_id: datasetId,
        version,
        split,
        ...(description.trim() ? { description: description.trim() } : {}),
      });
      setNotice(`Export ${exp.dataset_id} ${exp.dataset_version} queued.`);
      list.reload();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function download(exp: AnnotationExport) {
    setError(null);
    try {
      const { blob, filename } = await api.downloadAnnotationExport(exp.id);
      downloadBlob(blob, filename);
      setNotice(`Downloaded ${filename} (${formatBytes(blob.size)}).`);
    } catch (err) {
      setError(err);
    }
  }

  async function confirmDelete() {
    if (!toDelete) return;
    setDeleting(true);
    setError(null);
    try {
      await api.deleteAnnotationExport(toDelete.id);
      setNotice(`Deleted export ${toDelete.dataset_id} ${toDelete.dataset_version}.`);
      setToDelete(null);
      list.reload();
    } catch (err) {
      setError(err);
    } finally {
      setDeleting(false);
    }
  }

  return (
    <Card title="Dataset exports (admin)">
      <p className="mb-3 text-sm text-slate-700">
        Exports every <strong>approved</strong> annotation of this workspace as a <code>strata-pages-jsonl</code> dataset archive with full provenance.
        Exports never feed training automatically: the manifest’s license is <strong>UNVERIFIED</strong>, so <code>strataocr dataset validate</code> blocks
        every training or evaluation use until a human records the license and consent evidence.
      </p>
      <p className="mb-3 text-xs text-slate-700">
        The manifest’s languages are taken from the regions’ <em>Language</em> field (English when none is set). The export is validated like any
        dataset: text in a script that no listed language uses fails with <code>label_script_not_allowed</code>, so set the language of non-English
        regions before approving.
      </p>
      <form aria-label="Create export" onSubmit={(e) => void create(e)} className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <label htmlFor={fid.ds} className="block text-sm font-medium">
            Dataset id
          </label>
          <input
            id={fid.ds}
            value={datasetId}
            onChange={(e) => setDatasetId(e.target.value)}
            placeholder="my-corrections"
            aria-invalid={datasetId !== "" && !idOk}
            aria-describedby={`${fid.ds}-hint`}
            className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm"
          />
          <p id={`${fid.ds}-hint`} className={`mt-1 text-xs ${datasetId !== "" && !idOk ? "text-red-800" : "text-slate-600"}`}>
            3–80 chars: lowercase letters, digits, “.”, “_”, “-”; starts with a letter or digit.
          </p>
        </div>
        <div>
          <label htmlFor={fid.ver} className="block text-sm font-medium">
            Version
          </label>
          <input
            id={fid.ver}
            value={version}
            onChange={(e) => setVersion(e.target.value)}
            aria-invalid={!verOk}
            className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm"
          />
          {!verOk ? <p className="mt-1 text-xs text-red-800">Use x.y.z (for example 0.1.0).</p> : null}
        </div>
        <div>
          <label htmlFor={fid.split} className="block text-sm font-medium">
            Split
          </label>
          <select id={fid.split} value={split} onChange={(e) => setSplit(e.target.value as DatasetSplit)} className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm">
            <option value="test">test</option>
            <option value="validation">validation</option>
            <option value="train">train</option>
          </select>
        </div>
        <div>
          <label htmlFor={fid.desc} className="block text-sm font-medium">
            Description (optional)
          </label>
          <input
            id={fid.desc}
            value={description}
            maxLength={500}
            onChange={(e) => setDescription(e.target.value)}
            aria-invalid={!descOk}
            className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm"
          />
          {!descOk ? <p className="mt-1 text-xs text-red-800">At least 3 characters.</p> : null}
        </div>
        <div className="sm:col-span-2 lg:col-span-4">
          <Button type="submit" variant="primary" disabled={busy || !idOk || !verOk || !descOk}>
            {busy ? "Creating…" : "Create export"}
          </Button>
        </div>
      </form>

      <div className="mt-3 space-y-2">
        {notice ? <LiveStatus>{notice}</LiveStatus> : null}
        <ErrorNotice error={error} />
        <ErrorNotice error={list.error} title="Could not load exports" />
      </div>

      {list.loading && !list.data ? <Loading /> : null}
      {list.data && items.length === 0 ? <p className="mt-3 text-sm text-slate-600">No exports yet.</p> : null}
      <ul aria-label="Exports" className="mt-3 space-y-3">
        {items.map((exp) => (
          <li key={exp.id} aria-label={`Export ${exp.dataset_id} ${exp.dataset_version}`} className="rounded border border-slate-200 p-3">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span className="font-semibold">
                {exp.dataset_id} {exp.dataset_version}
              </span>
              <StatusBadge status={exp.status} />
              <span>split: {exp.split}</span>
              <span>
                {exp.pages ?? exp.annotations} page(s) from {exp.documents} document(s)
              </span>
              <span className="text-slate-600">created {formatTime(exp.created_at)}</span>
              {exp.finished_at ? <span className="text-slate-600">finished {formatTime(exp.finished_at)}</span> : null}
              <span className="ml-auto flex gap-2">
                {exp.status === "succeeded" ? (
                  <Button onClick={() => void download(exp)} aria-label={`Download ${exp.dataset_id} ${exp.dataset_version}`}>
                    Download
                  </Button>
                ) : null}
                {exp.status !== "deleted" ? (
                  <Button variant="danger" onClick={() => setToDelete(exp)} aria-label={`Delete export ${exp.dataset_id} ${exp.dataset_version}`}>
                    Delete
                  </Button>
                ) : null}
              </span>
            </div>
            {UNFINISHED.has(exp.status) ? <p className="mt-1 text-xs text-slate-700">Building and validating the archive… (refreshes automatically)</p> : null}
            {exp.error ? (
              <p className="mt-1 text-sm text-red-900">
                <span className="font-medium">Error:</span> {exp.error}
              </p>
            ) : null}
            {exp.archive_sha256 ? (
              <p className="mt-1 text-xs text-slate-600">
                {formatBytes(exp.archive_bytes)} · sha256 <span className="font-mono">{shortHash(exp.archive_sha256, 16)}</span>
              </p>
            ) : null}
            <ValidationSummary exp={exp} />
          </li>
        ))}
      </ul>

      <ConfirmDialog
        open={toDelete !== null}
        title="Delete export?"
        confirmLabel="Delete export"
        busy={deleting}
        onConfirm={() => void confirmDelete()}
        onCancel={() => setToDelete(null)}
      >
        <p>
          The archive of {toDelete?.dataset_id} {toDelete?.dataset_version} is deleted from the server. The approved annotations themselves are kept.
        </p>
      </ConfirmDialog>
    </Card>
  );
}
