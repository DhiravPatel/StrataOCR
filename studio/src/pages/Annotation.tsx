import { PageHeader, UnavailablePanel } from "../components/ui";

export function Annotation() {
  return (
    <>
      <PageHeader title="Annotation" />
      <UnavailablePanel title="Unavailable until the annotation API exists">
        <p>
          Annotation (drawing or correcting ground-truth polygons and transcriptions and saving them as a dataset) needs server endpoints to store
          annotations, version them and export them as a dataset manifest. The StrataOCR API v1 has none of these, so this screen intentionally
          has no functionality.
        </p>
        <p>
          For quick, non-persistent text corrections, use the editable lines in the OCR Workspace; those edits stay in your browser tab and are
          never sent to the server.
        </p>
      </UnavailablePanel>
    </>
  );
}
