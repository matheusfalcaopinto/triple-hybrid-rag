import { useState, useCallback, useEffect, useMemo, useRef } from "react";
import { useConfig, useIngestion } from "../hooks/useApi";
import {
  API_BASE,
  readJsonResponse,
  resolveApiUrl,
  tenantRequestHeaders,
} from "../hooks/apiUtils";
import { useTenant } from "../context/useTenant";
import type {
  AdvancedIngestionResponse,
  IngestionCapabilities,
  IngestionJob,
  IngestionStage,
} from "../hooks/useApi";

const SUPPORTED_FORMATS = [
  { ext: ".pdf", label: "PDF" },
  { ext: ".docx", label: "Word" },
  { ext: ".xlsx", label: "Excel" },
  { ext: ".csv", label: "CSV" },
  { ext: ".txt", label: "Text" },
  { ext: ".md", label: "Markdown" },
  { ext: ".png", label: "PNG" },
  { ext: ".jpg", label: "JPEG" },
  { ext: ".jpeg", label: "JPEG" },
  { ext: ".webp", label: "WebP" },
  { ext: ".tiff", label: "TIFF" },
  { ext: ".tif", label: "TIFF" },
  { ext: ".bmp", label: "BMP" },
];

const SUPPORTED_FORMAT_EXTENSIONS = new Set(
  SUPPORTED_FORMATS.map((format) => format.ext),
);

const LEGACY_CONVERSION_FORMATS = new Set([".doc", ".xls"]);

const SUPPORTED_FORMAT_HELP =
  "PDF, DOCX, XLSX, CSV, TXT, MD, PNG, JPG/JPEG, WEBP, TIFF/TIF, BMP";

const LEGACY_CONVERSION_HELP =
  "Legacy DOC and XLS files are not supported here; convert them to DOCX or XLSX before uploading.";

const DEFAULT_UPLOAD_LIMITS = {
  maxFileBytes: 25 * 1024 * 1024,
  maxBatchFiles: 100,
  maxBatchBytes: 250 * 1024 * 1024,
  uploadConcurrency: 2,
};

type UploadCandidate = {
  file: File;
  relativePath: string;
};

type ValidatedUploadCandidate = UploadCandidate & {
  clientFileId: string;
};

type UploadValidationIssue = {
  relativePath: string;
  message: string;
};

type BatchCreateResponse = {
  batch_id: string;
};

type BatchFileStatus = {
  client_file_id?: string;
  relative_path?: string;
  name?: string;
  size?: number;
  status?: string;
  job_id?: string;
  job?: IngestionJob;
};

type BatchStatusResponse = {
  batch_id: string;
  status?: string;
  accepted_files?: number;
  total_files?: number;
  files?: BatchFileStatus[];
  items?: BatchFileStatus[];
  jobs?: Array<{ job_id?: string; job?: IngestionJob }>;
};

type UploadLimits = typeof DEFAULT_UPLOAD_LIMITS;

type FileUploadResponse = {
  job_id: string;
  job?: IngestionJob;
};

function batchItems(batch: BatchStatusResponse): BatchFileStatus[] {
  return [...(batch.files ?? []), ...(batch.items ?? [])];
}

function batchAcceptedItems(batch: BatchStatusResponse): BatchFileStatus[] {
  return batchItems(batch).filter(
    (item) => item.status !== "rejected" && item.status !== "invalid",
  );
}

function jobsFromBatch(batch: BatchStatusResponse): IngestionJob[] {
  const directJobs = (batch.jobs ?? [])
    .map((entry) => entry.job)
    .filter((job): job is IngestionJob => Boolean(job));
  const itemJobs = batchItems(batch)
    .map((entry) => entry.job)
    .filter((job): job is IngestionJob => Boolean(job));
  return [...directJobs, ...itemJobs];
}

type BrowserFileEntry = {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  file?: (
    success: (file: File) => void,
    error?: (error: DOMException) => void,
  ) => void;
  createReader?: () => {
    readEntries: (
      success: (entries: BrowserFileEntry[]) => void,
      error?: (error: DOMException) => void,
    ) => void;
  };
};

type FileWithRelativePath = File & {
  webkitRelativePath?: string;
};

type DataTransferItemWithEntry = DataTransferItem & {
  webkitGetAsEntry?: () => BrowserFileEntry | null;
};

function fileExtension(fileName: string): string {
  return fileName.includes(".")
    ? `.${fileName.toLowerCase().split(".").pop() ?? ""}`
    : "";
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function normalizeRelativePath(path: string, fallbackName: string): string {
  const normalized = (path || fallbackName)
    .replace(/\\/g, "/")
    .replace(/^\/+/, "");
  const parts = normalized.split("/").filter(Boolean);
  if (
    parts.length === 0 ||
    parts.some((part) => part === "." || part === "..")
  ) {
    return fallbackName;
  }
  return parts.join("/");
}

function clientFileId(candidate: UploadCandidate): string {
  return [
    candidate.relativePath,
    candidate.file.size,
    candidate.file.lastModified || 0,
  ].join(":");
}

function disambiguateClientFileId(
  baseClientFileId: string,
  seenClientFileIds: Map<string, number>,
): string {
  const previousCount = seenClientFileIds.get(baseClientFileId) ?? 0;
  seenClientFileIds.set(baseClientFileId, previousCount + 1);
  return previousCount === 0
    ? baseClientFileId
    : `${baseClientFileId}:${previousCount}`;
}

function unsupportedFileMessage(candidate: UploadCandidate, ext: string): string {
  const missingBrowserRelativePath =
    !ext &&
    !candidate.file.type &&
    candidate.relativePath === candidate.file.name;
  if (missingBrowserRelativePath) {
    return `Unsupported file type: unknown. If you selected a directory, this browser did not expose its files; choose files inside the directory or use a browser that supports directory enumeration. Supported formats: ${SUPPORTED_FORMAT_HELP}.`;
  }
  return `Unsupported file type: ${ext || "unknown"}. Supported formats: ${SUPPORTED_FORMAT_HELP}.`;
}

function terminalResult(job: IngestionJob): IngestionJob["result"] {
  const record = job as unknown as Record<string, unknown>;
  if (isRecord(record.terminal_result)) {
    return record.terminal_result as IngestionJob["result"];
  }
  return job.result;
}

function acceptedMetadata(job: IngestionJob): Record<string, unknown> | null {
  const record = job as unknown as Record<string, unknown>;
  return isRecord(record.accepted_metadata) ? record.accepted_metadata : null;
}

function jobField(job: IngestionJob, key: string): string | number | null {
  const record = job as unknown as Record<string, unknown>;
  const value = record[key];
  if (typeof value === "string" && value.trim()) return value;
  if (typeof value === "number" && Number.isFinite(value)) return value;
  return null;
}

function hasTerminalOutcome(job: IngestionJob): boolean {
  return job.status === "completed" && Boolean(terminalResult(job));
}

function boundedProgressValue(value: number): number {
  const normalized = value > 1 ? value / 100 : value;
  return Math.max(0, Math.min(1, normalized));
}

function numericCounterValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

type CounterProgress = { completed: number; total: number };

function counterProgressFromRecord(
  counters: Record<string, unknown> | null,
): CounterProgress | null {
  if (!counters) return null;
  const pairs: CounterProgress[] = [];

  const collectPair = (record: Record<string, unknown>) => {
    const total = numericCounterValue(record.total);
    const completed =
      numericCounterValue(record.completed) ??
      numericCounterValue(record.processed) ??
      numericCounterValue(record.done) ??
      numericCounterValue(record.current);
    if (total !== null && total > 0 && completed !== null && completed >= 0) {
      pairs.push({ completed, total });
    }
  };

  collectPair(counters);
  for (const value of Object.values(counters)) {
    if (isRecord(value)) collectPair(value);
  }

  if (pairs.length === 0) return null;
  return pairs.reduce(
    (acc, pair) => ({
      completed: acc.completed + pair.completed,
      total: acc.total + pair.total,
    }),
    { completed: 0, total: 0 },
  );
}

type ProgressDisplay =
  | { kind: "determinate"; value: number; label: string }
  | { kind: "indeterminate"; label: string };

function progressDisplayForJob(
  job: IngestionJob,
  counters: Record<string, unknown> | null,
): ProgressDisplay {
  if (hasTerminalOutcome(job)) {
    return { kind: "determinate", value: 1, label: "100%" };
  }

  const counterProgress = counterProgressFromRecord(counters);
  if (counterProgress) {
    const value = boundedProgressValue(
      counterProgress.completed / counterProgress.total,
    );
    return {
      kind: "determinate",
      value,
      label: `${Math.round(value * 100)}% · ${counterProgress.completed}/${counterProgress.total}`,
    };
  }

  if (job.status === "processing")
    return { kind: "indeterminate", label: "In progress" };
  if (job.status === "pending")
    return { kind: "indeterminate", label: "Queued" };
  if (job.status === "failed")
    return { kind: "indeterminate", label: "Failed" };
  return { kind: "indeterminate", label: "Waiting" };
}

type CounterSummary = { label: string; value: string | number };

function counterSummaries(
  counters: Record<string, unknown> | null,
): CounterSummary[] {
  if (!counters) return [];
  const summaries: CounterSummary[] = [];

  for (const [key, value] of Object.entries(counters)) {
    if (typeof value === "number") {
      summaries.push({ label: key, value });
      continue;
    }
    if (!isRecord(value)) continue;

    const total = numericCounterValue(value.total);
    const completed =
      numericCounterValue(value.completed) ??
      numericCounterValue(value.processed) ??
      numericCounterValue(value.done) ??
      numericCounterValue(value.current);
    if (total !== null && completed !== null) {
      summaries.push({ label: key, value: `${completed} / ${total}` });
      continue;
    }

    for (const [nestedKey, nestedValue] of Object.entries(value)) {
      if (typeof nestedValue === "number") {
        summaries.push({ label: `${key}.${nestedKey}`, value: nestedValue });
      }
    }
  }

  return summaries;
}

const CODE_BUNDLE_FORMATS = [".zip", ".tar", ".tgz", ".tar.gz"];

function isSupportedCodeBundle(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  return CODE_BUNDLE_FORMATS.some((ext) => lower.endsWith(ext));
}

function isAllowedFeedUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:";
  } catch {
    return false;
  }
}

function fileFromEntry(entry: BrowserFileEntry): Promise<File> {
  return new Promise((resolve, reject) => {
    if (!entry.file) {
      reject(new Error(`Cannot read ${entry.name}`));
      return;
    }
    entry.file(resolve, reject);
  });
}

async function readAllDirectoryEntries(
  entry: BrowserFileEntry,
): Promise<BrowserFileEntry[]> {
  const reader = entry.createReader?.();
  if (!reader) return [];
  const entries: BrowserFileEntry[] = [];
  while (true) {
    const next = await new Promise<BrowserFileEntry[]>((resolve, reject) => {
      reader.readEntries(resolve, reject);
    });
    if (next.length === 0) return entries;
    entries.push(...next);
  }
}

async function walkEntry(
  entry: BrowserFileEntry,
  parentPath = "",
): Promise<UploadCandidate[]> {
  const entryPath = parentPath ? `${parentPath}/${entry.name}` : entry.name;
  if (entry.isFile) {
    const file = await fileFromEntry(entry);
    return [
      {
        file,
        relativePath: normalizeRelativePath(entryPath, file.name),
      },
    ];
  }
  if (!entry.isDirectory) return [];
  const children = await readAllDirectoryEntries(entry);
  const nested = await Promise.all(
    children.map((child) => walkEntry(child, entryPath)),
  );
  return nested.flat();
}

async function candidatesFromDataTransfer(
  dataTransfer: DataTransfer,
): Promise<UploadCandidate[]> {
  const entries = Array.from(dataTransfer.items)
    .map(
      (item) =>
        ((item as DataTransferItemWithEntry).webkitGetAsEntry?.() ??
          null) as BrowserFileEntry | null,
    )
    .filter((entry): entry is BrowserFileEntry => Boolean(entry));
  if (entries.length > 0) {
    const nested = await Promise.all(entries.map((entry) => walkEntry(entry)));
    return nested.flat();
  }
  return Array.from(dataTransfer.files).map((file) => ({
    file,
    relativePath: file.name,
  }));
}

function candidatesFromFileList(files: FileList | null): UploadCandidate[] {
  if (!files) return [];
  return Array.from(files).map((file) => {
    const candidate = file as FileWithRelativePath;
    return {
      file,
      relativePath: normalizeRelativePath(
        candidate.webkitRelativePath || file.name,
        file.name,
      ),
    };
  });
}

function validateUploadCandidates(
  candidates: UploadCandidate[],
  limits: UploadLimits,
): {
  valid: ValidatedUploadCandidate[];
  issues: UploadValidationIssue[];
} {
  const issues: UploadValidationIssue[] = [];
  const valid: ValidatedUploadCandidate[] = [];
  let acceptedBytes = 0;
  const seenClientFileIds = new Map<string, number>();
  for (const candidate of candidates) {
    const ext = fileExtension(candidate.file.name);
    const relativePath = normalizeRelativePath(
      candidate.relativePath,
      candidate.file.name,
    );
    if (LEGACY_CONVERSION_FORMATS.has(ext)) {
      issues.push({ relativePath, message: LEGACY_CONVERSION_HELP });
      continue;
    }
    if (!SUPPORTED_FORMAT_EXTENSIONS.has(ext)) {
      issues.push({
        relativePath,
        message: unsupportedFileMessage(candidate, ext),
      });
      continue;
    }
    if (candidate.file.size > limits.maxFileBytes) {
      issues.push({
        relativePath,
        message: `File is ${formatBytes(candidate.file.size)}; limit is ${formatBytes(limits.maxFileBytes)}.`,
      });
      continue;
    }
    if (valid.length >= limits.maxBatchFiles) {
      issues.push({
        relativePath,
        message: `Batch limit is ${limits.maxBatchFiles} files; this file was not uploaded.`,
      });
      continue;
    }
    if (acceptedBytes + candidate.file.size > limits.maxBatchBytes) {
      issues.push({
        relativePath,
        message: `Batch size limit is ${formatBytes(limits.maxBatchBytes)}; this file was not uploaded.`,
      });
      continue;
    }
    acceptedBytes += candidate.file.size;
    const baseClientFileId = clientFileId({ ...candidate, relativePath });
    valid.push({
      ...candidate,
      relativePath,
      clientFileId: disambiguateClientFileId(
        baseClientFileId,
        seenClientFileIds,
      ),
    });
  }
  return { valid, issues };
}

function resolveCapability(
  capabilities: IngestionCapabilities | null,
  key: "code_aware" | "feed_ingestion",
) {
  if (key === "code_aware")
    return capabilities?.code_aware ?? capabilities?.code_aware_ingestion;
  return capabilities?.feed_ingestion ?? capabilities?.feeds;
}

function capabilityDisabled(
  capabilities: IngestionCapabilities | null,
  key: "code_aware" | "feed_ingestion",
): string | null {
  const capability = resolveCapability(capabilities, key);
  if (!capability || capability.enabled) return null;
  return capability.reason || "disabled by backend capability flags";
}

type IngestionResult = NonNullable<IngestionJob["result"]>;

type TableExtractionSummary = {
  status: string;
  tableCount?: number;
  reason?: string;
  error?: string;
  tables: TablePreview[];
};

type TablePreview = {
  tableId?: string;
  pageNumber?: number;
  sourceFormat?: string;
  text?: string;
  headers: string[];
  rows: string[][];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function numberValue(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : undefined;
}

function errorMessage(body: Record<string, unknown>, fallback: string): string {
  if (typeof body.detail === "string") return body.detail;
  if (typeof body.message === "string") return body.message;
  if (typeof body.error === "string") return body.error;
  if (isRecord(body.detail)) {
    try {
      return JSON.stringify(body.detail);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.map((item) => String(item)) : [];
}

function tableRows(value: unknown): string[][] {
  if (!Array.isArray(value)) return [];
  return value
    .filter(Array.isArray)
    .map((row) => row.map((cell) => String(cell)));
}

function rawTableExtraction(
  result: IngestionJob["result"],
): Record<string, unknown> | undefined {
  if (!result) return undefined;
  if (isRecord(result.table_extraction)) return result.table_extraction;
  if (isRecord(result.metadata) && isRecord(result.metadata.table_extraction))
    return result.metadata.table_extraction;
  if (
    isRecord(result.ingestion_result) &&
    isRecord(result.ingestion_result.table_extraction)
  )
    return result.ingestion_result.table_extraction;
  if ("table_count" in result || "tables" in result)
    return result as Record<string, unknown>;
  return undefined;
}

function normalizeTableExtraction(
  result: IngestionJob["result"],
): TableExtractionSummary | null {
  const raw = rawTableExtraction(result);
  if (!raw) return null;
  const rawTables = Array.isArray(raw.tables) ? raw.tables : [];
  const tables = rawTables.filter(isRecord).map((item): TablePreview => {
    const table = isRecord(item.table) ? item.table : {};
    return {
      tableId: stringValue(item.table_id) ?? stringValue(item.chunk_id),
      pageNumber: numberValue(item.page_number),
      sourceFormat: stringValue(item.source_format),
      text: stringValue(item.text),
      headers: stringArray(table.headers),
      rows: tableRows(table.rows),
    };
  });
  return {
    status: stringValue(raw.status) ?? "unknown",
    tableCount: numberValue(raw.table_count) ?? tables.length,
    reason: stringValue(raw.reason),
    error: stringValue(raw.error),
    tables,
  };
}

function numericValue(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return undefined;
}

function advancedResultFromResponse(
  response: AdvancedIngestionResponse,
): IngestionResult | undefined {
  const result = response.result ?? response.job?.result;
  const resultRecord = result as Record<string, unknown> | undefined;
  const summary = response.summary;
  const recordCounts =
    resultRecord?.record_counts &&
    typeof resultRecord.record_counts === "object"
      ? (resultRecord.record_counts as Record<string, unknown>)
      : undefined;
  const tableExtraction = rawTableExtraction(result);
  const next: IngestionResult = {
    pages: numericValue(result?.pages),
    pages_ocr: numericValue(result?.pages_ocr),
    parent_chunks: numericValue(result?.parent_chunks),
    child_chunks: numericValue(
      result?.child_chunks,
      result?.chunks,
      recordCounts?.rag_child_chunks,
      recordCounts?.child_chunks,
    ),
    chunks: numericValue(result?.chunks, recordCounts?.chunks),
    entities: numericValue(
      result?.entities,
      recordCounts?.rag_entities,
      recordCounts?.entities,
    ),
    relations: numericValue(
      result?.relations,
      recordCounts?.rag_relationships,
      recordCounts?.relations,
    ),
    files: numericValue(
      result?.files,
      result?.source_files,
      recordCounts?.rag_code_files,
      recordCounts?.code_files,
    ),
    source_files: numericValue(
      result?.source_files,
      recordCounts?.rag_code_files,
      recordCounts?.code_files,
    ),
    symbols: numericValue(
      result?.symbols,
      recordCounts?.rag_code_symbols,
      recordCounts?.code_symbols,
    ),
    feed_items: numericValue(
      result?.feed_items,
      result?.items,
      summary?.items_total,
      summary?.items_accepted,
    ),
    items: numericValue(result?.items, summary?.items_total),
    documents: numericValue(
      result?.documents,
      summary?.items_accepted,
      summary?.documents_created,
    ),
    table_count: numericValue(
      result?.table_count,
      tableExtraction?.table_count,
    ),
    table_extraction: tableExtraction,
  };
  return Object.values(next).some(
    (value) => typeof value === "number" || isRecord(value),
  )
    ? next
    : undefined;
}

function advancedStatus(
  response: AdvancedIngestionResponse,
): IngestionJob["status"] {
  const status = response.job?.status ?? response.status;
  return status === "completed" ||
    status === "processing" ||
    status === "failed" ||
    status === "pending"
    ? status
    : "pending";
}

function jobFromAdvancedResponse(
  response: AdvancedIngestionResponse,
  fallback: { fileName: string; fileType: string },
): IngestionJob {
  const now = new Date().toISOString();
  const result = advancedResultFromResponse(response);
  return {
    job_id: response.job_id,
    status: advancedStatus(response),
    file_name: response.job?.file_name || fallback.fileName,
    file_type: response.job?.file_type || fallback.fileType,
    progress:
      response.job?.progress ??
      (advancedStatus(response) === "completed" ? 1 : 0),
    stages: response.job?.stages ?? [],
    result: result ?? response.job?.result,
    error: response.job?.error,
    created_at: response.job?.created_at || now,
    updated_at: response.job?.updated_at || now,
    entity_extraction_status: response.job?.entity_extraction_status,
    entity_extraction_result: response.job?.entity_extraction_result,
    entity_extraction_error: response.job?.entity_extraction_error,
  };
}

function StageIndicator({ stage }: { stage: IngestionStage }) {
  const getStatusIcon = () => {
    switch (stage.status) {
      case "completed":
        return <span style={{ color: "var(--color-success)" }}>✓</span>;
      case "running":
        return <span className="spinner" style={{ width: 14, height: 14 }} />;
      case "failed":
        return <span style={{ color: "var(--color-error)" }}>✗</span>;
      default:
        return <span style={{ color: "var(--color-text-muted)" }}>○</span>;
    }
  };

  const getStatusColor = () => {
    switch (stage.status) {
      case "completed":
        return "var(--color-success)";
      case "running":
        return "var(--color-accent-primary)";
      case "failed":
        return "var(--color-error)";
      default:
        return "var(--color-text-muted)";
    }
  };

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: "var(--space-2)",
        padding: "var(--space-2) var(--space-3)",
        background:
          stage.status === "running"
            ? "rgba(99, 102, 241, 0.1)"
            : "transparent",
        borderRadius: "var(--radius-md)",
        borderLeft: `3px solid ${getStatusColor()}`,
      }}
    >
      <div style={{ width: 18, display: "flex", justifyContent: "center" }}>
        {getStatusIcon()}
      </div>
      <div style={{ flex: 1 }}>
        <div style={{ fontSize: "var(--text-sm)", fontWeight: 500 }}>
          {stage.name}
        </div>
        {stage.items_processed > 0 && (
          <div
            style={{
              fontSize: "var(--text-xs)",
              color: "var(--color-text-tertiary)",
            }}
          >
            {stage.items_processed} items
          </div>
        )}
        {stage.error && (
          <div
            style={{ fontSize: "var(--text-xs)", color: "var(--color-error)" }}
          >
            {stage.error}
          </div>
        )}
      </div>
    </div>
  );
}

type EntityExtractionResult = NonNullable<
  IngestionJob["entity_extraction_result"]
>;

function extractionCount(
  result: EntityExtractionResult | null | undefined,
  key: keyof EntityExtractionResult,
): number | null {
  const value = result?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function candidateFactCount(
  result: EntityExtractionResult | null | undefined,
): number | null {
  return (
    extractionCount(result, "candidate_facts_total") ??
    extractionCount(result, "candidate_facts") ??
    extractionCount(result, "relations")
  );
}

function hasExtractionCounts(
  result: EntityExtractionResult | null | undefined,
): boolean {
  if (!result) return false;
  return [
    "entities",
    "mentions",
    "relations",
    "relations_extracted",
    "candidate_facts",
    "candidate_facts_inserted",
    "candidate_facts_total",
    "candidate_facts_pending",
    "published_relations",
  ].some(
    (key) =>
      extractionCount(result, key as keyof EntityExtractionResult) !== null,
  );
}

function extractionCountItems(
  result: EntityExtractionResult,
): Array<{ label: string; value: string | number }> {
  const items: Array<{ label: string; value: string | number }> = [];
  const entities = extractionCount(result, "entities");
  const mentions = extractionCount(result, "mentions");
  const extractedRelations = extractionCount(result, "relations_extracted");
  const candidates = candidateFactCount(result);
  const insertedCandidates =
    extractionCount(result, "candidate_facts_inserted") ??
    extractionCount(result, "candidate_facts");
  const pending = extractionCount(result, "candidate_facts_pending");
  const published = extractionCount(result, "published_relations");
  const legacyRelations = extractionCount(result, "relations");

  if (entities !== null) items.push({ label: "Entities", value: entities });
  if (mentions !== null) items.push({ label: "Mentions", value: mentions });
  if (extractedRelations !== null) {
    items.push({ label: "Extracted relations", value: extractedRelations });
  }
  if (candidates !== null) {
    items.push({ label: "Relation candidates", value: candidates });
  }
  if (insertedCandidates !== null) {
    items.push({ label: "New candidates", value: insertedCandidates });
  }
  if (pending !== null) items.push({ label: "Pending review", value: pending });
  if (published !== null) {
    items.push({ label: "Published relations", value: published });
  } else if (legacyRelations !== null) {
    items.push({ label: "Publication", value: "unknown" });
  }
  return items;
}

function resultCountItems(
  job: IngestionJob,
): Array<{ label: string; value: number }> {
  const result = terminalResult(job);
  if (!result) return [];
  const relationCount: [string, number | undefined] =
    typeof result.relations_extracted === "number"
      ? ["Extracted relations", result.relations_extracted]
      : ["Relations (legacy)", result.relations];
  const candidates: Array<[string, number | undefined]> = [
    ["Pages", result.pages],
    ["OCR", result.pages_ocr],
    ["Chunks", result.child_chunks ?? result.chunks],
    ["Entities", result.entities],
    relationCount,
    ["Relation candidates", result.candidate_facts_total ?? result.candidate_facts],
    ["Published relations", result.published_relations],
    ["Files", result.source_files ?? result.files],
    ["Symbols", result.symbols],
    ["Feed items", result.feed_items ?? result.items],
    ["Documents", result.documents],
    [
      "Tables",
      result.table_count ?? normalizeTableExtraction(result)?.tableCount,
    ],
  ];
  return candidates
    .filter(([, value]) => typeof value === "number")
    .map(([label, value]) => ({ label, value: value as number }));
}

function TableExtractionPanel({
  summary,
}: {
  summary: TableExtractionSummary;
}) {
  const status = summary.status.toLowerCase();
  const tableCount = summary.tableCount ?? summary.tables.length;
  const isError = status === "failed";
  const isSkipped = status === "skipped";
  const isLoading =
    status === "running" || status === "processing" || status === "pending";
  const border = isError
    ? "var(--color-error)"
    : isSkipped || tableCount === 0
      ? "var(--color-warning)"
      : "var(--color-success)";

  return (
    <div
      style={{
        marginTop: "var(--space-4)",
        padding: "var(--space-3)",
        borderRadius: "var(--radius-md)",
        background: "rgba(99, 102, 241, 0.08)",
        borderLeft: `3px solid ${border}`,
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          gap: "var(--space-3)",
          alignItems: "center",
        }}
      >
        <div style={{ fontSize: "var(--text-sm)", fontWeight: 600 }}>
          Table Extraction
        </div>
        <span
          className={
            isError
              ? "badge badge-error"
              : isSkipped
                ? "badge badge-warning"
                : "badge badge-info"
          }
        >
          {summary.status}
        </span>
      </div>
      {isLoading && (
        <div
          style={{
            display: "flex",
            gap: "var(--space-2)",
            alignItems: "center",
            marginTop: "var(--space-2)",
            fontSize: "var(--text-sm)",
          }}
        >
          <span className="spinner" style={{ width: 14, height: 14 }} />
          Extracting table structure…
        </div>
      )}
      {summary.reason && (
        <div
          style={{
            fontSize: "var(--text-sm)",
            color: "var(--color-text-secondary)",
            marginTop: "var(--space-2)",
          }}
        >
          {summary.reason}
        </div>
      )}
      {summary.error && (
        <div
          style={{
            fontSize: "var(--text-sm)",
            color: "var(--color-error)",
            marginTop: "var(--space-2)",
          }}
        >
          {summary.error}
        </div>
      )}
      {!isLoading && !summary.reason && !summary.error && tableCount === 0 && (
        <div
          style={{
            fontSize: "var(--text-sm)",
            color: "var(--color-text-secondary)",
            marginTop: "var(--space-2)",
          }}
        >
          No tables detected in this document.
        </div>
      )}
      <div style={{ marginTop: "var(--space-2)", fontSize: "var(--text-sm)" }}>
        <strong>{tableCount}</strong> table{tableCount === 1 ? "" : "s"}{" "}
        detected
      </div>
      {summary.tables.slice(0, 3).map((table, index) => (
        <div
          key={`${table.tableId ?? "table"}-${index}`}
          style={{
            marginTop: "var(--space-3)",
            paddingTop: "var(--space-3)",
            borderTop: "1px solid var(--color-border)",
          }}
        >
          <div
            style={{
              fontSize: "var(--text-xs)",
              color: "var(--color-text-tertiary)",
              marginBottom: "var(--space-1)",
            }}
          >
            {table.tableId ?? `table-${index + 1}`}
            {table.pageNumber !== undefined
              ? ` · page ${table.pageNumber}`
              : ""}
            {table.sourceFormat ? ` · ${table.sourceFormat}` : ""}
          </div>
          {table.headers.length > 0 && (
            <div
              style={{
                fontSize: "var(--text-sm)",
                fontWeight: 600,
                marginBottom: "var(--space-1)",
              }}
            >
              {table.headers.join(" | ")}
            </div>
          )}
          {table.rows.slice(0, 3).map((row, rowIndex) => (
            <div
              key={`${table.tableId ?? index}-row-${rowIndex}`}
              style={{
                fontSize: "var(--text-sm)",
                color: "var(--color-text-secondary)",
              }}
            >
              {row.slice(0, 4).join(" | ")}
            </div>
          ))}
          {table.rows.length === 0 && table.text && (
            <div
              style={{
                fontSize: "var(--text-sm)",
                color: "var(--color-text-secondary)",
              }}
            >
              {table.text.slice(0, 180)}
              {table.text.length > 180 ? "…" : ""}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

function JobCard({
  job,
  onRefresh,
  onRetry,
}: {
  job: IngestionJob;
  onRefresh: () => void;
  onRetry: () => void;
}) {
  const result = terminalResult(job);
  const metadata = acceptedMetadata(job);
  const currentStage = jobField(job, "current_stage");
  const attempt = jobField(job, "attempt");
  const heartbeatAt = jobField(job, "heartbeat_at");
  const completedAt = jobField(job, "completed_at");
  const contentStatus = jobField(job, "content_status");
  const extractionStatus = jobField(job, "extraction_status");
  const graphStatus = jobField(job, "graph_status");
  const counters = isRecord(
    (job as unknown as Record<string, unknown>).counters,
  )
    ? ((job as unknown as Record<string, unknown>).counters as Record<
        string,
        unknown
      >)
    : null;
  const progressDisplay = progressDisplayForJob(job, counters);
  const counterRows = counterSummaries(counters).slice(0, 4);
  const getStatusBadge = () => {
    const badges: Record<string, { color: string; bg: string; label: string }> =
      {
        pending: {
          color: "var(--color-warning)",
          bg: "rgba(245, 158, 11, 0.2)",
          label: "Pending",
        },
        processing: {
          color: "var(--color-info)",
          bg: "rgba(59, 130, 246, 0.2)",
          label: "Processing",
        },
        completed: {
          color: "var(--color-success)",
          bg: "rgba(34, 197, 94, 0.2)",
          label: "Completed",
        },
        failed: {
          color: "var(--color-error)",
          bg: "rgba(239, 68, 68, 0.2)",
          label: "Failed",
        },
      };
    const badge = badges[job.status] || badges.pending;
    return (
      <span
        style={{
          background: badge.bg,
          color: badge.color,
          padding: "var(--space-1) var(--space-2)",
          borderRadius: "var(--radius-full)",
          fontSize: "var(--text-xs)",
          fontWeight: 600,
          textTransform: "uppercase",
        }}
      >
        {badge.label}
      </span>
    );
  };

  return (
    <div className="card" style={{ marginBottom: "var(--space-4)" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          marginBottom: "var(--space-4)",
        }}
      >
        <div>
          <div
            style={{
              fontSize: "var(--text-lg)",
              fontWeight: 600,
              marginBottom: "var(--space-1)",
            }}
          >
            {job.file_name}
          </div>
          <div
            style={{
              display: "flex",
              gap: "var(--space-3)",
              alignItems: "center",
            }}
          >
            <span className="badge badge-info">
              {job.file_type.toUpperCase()}
            </span>
            {getStatusBadge()}
          </div>
        </div>
        <div style={{ display: "flex", gap: "var(--space-2)" }}>
          {job.status === "failed" && (
            <button
              className="btn btn-secondary"
              onClick={onRetry}
              type="button"
            >
              Retry
            </button>
          )}
          <button className="btn btn-icon" onClick={onRefresh} title="Refresh">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <polyline points="23 4 23 10 17 10" />
              <polyline points="1 20 1 14 7 14" />
              <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
            </svg>
          </button>
        </div>
      </div>

      {metadata && (
        <div
          style={{
            marginBottom: "var(--space-3)",
            fontSize: "var(--text-xs)",
            color: "var(--color-text-tertiary)",
          }}
        >
          Accepted by server
          {stringValue(metadata.relative_path)
            ? ` · ${stringValue(metadata.relative_path)}`
            : ""}
        </div>
      )}

      {Array.isArray(result?.warnings) && (
        <div
          role="status"
          style={{
            color: "var(--color-warning)",
            marginBottom: "var(--space-3)",
          }}
        >
          {result.warnings
            .filter((warning) => typeof warning === "string")
            .map((warning, index) => (
              <p key={index}>{warning}</p>
            ))}
        </div>
      )}

      {/* Progress */}
      <div style={{ marginBottom: "var(--space-4)" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            marginBottom: "var(--space-1)",
          }}
        >
          <span
            style={{
              fontSize: "var(--text-sm)",
              color: "var(--color-text-secondary)",
            }}
          >
            Progress
          </span>
          <span style={{ fontSize: "var(--text-sm)", fontWeight: 600 }}>
            {progressDisplay.label}
          </span>
        </div>
        {progressDisplay.kind === "determinate" ? (
          <div className="progress-bar">
            <div
              className="progress-bar-fill"
              style={{
                width: `${progressDisplay.value * 100}%`,
                background:
                  job.status === "failed" ? "var(--color-error)" : undefined,
              }}
            />
          </div>
        ) : (
          <div
            role="status"
            style={{
              padding: "var(--space-2) 0",
              color: "var(--color-text-secondary)",
              fontSize: "var(--text-sm)",
            }}
          >
            {currentStage
              ? `Current stage: ${currentStage}`
              : "Awaiting stage progress"}
          </div>
        )}
      </div>

      {/* Stages */}
      {job.stages.length > 0 && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "var(--space-2)",
          }}
        >
          {job.stages.map((stage, idx) => (
            <StageIndicator key={idx} stage={stage} />
          ))}
        </div>
      )}

      {(currentStage ||
        attempt !== null ||
        heartbeatAt ||
        completedAt ||
        contentStatus ||
        extractionStatus ||
        graphStatus ||
        counters) && (
        <div
          style={{
            marginTop: "var(--space-4)",
            padding: "var(--space-3)",
            background: "rgba(99, 102, 241, 0.08)",
            borderRadius: "var(--radius-md)",
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
            gap: "var(--space-2)",
            fontSize: "var(--text-xs)",
          }}
        >
          {currentStage && (
            <div>
              <strong>Stage</strong>
              <br />
              {currentStage}
            </div>
          )}
          {contentStatus && (
            <div>
              <strong>Content</strong>
              <br />
              {contentStatus}
            </div>
          )}
          {extractionStatus && (
            <div>
              <strong>Extraction</strong>
              <br />
              {extractionStatus}
            </div>
          )}
          {graphStatus && (
            <div>
              <strong>Graph</strong>
              <br />
              {graphStatus}
            </div>
          )}
          {attempt !== null && (
            <div>
              <strong>Attempt</strong>
              <br />
              {attempt}
            </div>
          )}
          {heartbeatAt && (
            <div>
              <strong>Heartbeat</strong>
              <br />
              {heartbeatAt}
            </div>
          )}
          {completedAt && (
            <div>
              <strong>Completed at</strong>
              <br />
              {completedAt}
            </div>
          )}
          {counterRows.map(({ label, value }) => (
            <div key={label}>
              <strong>{label}</strong>
              <br />
              {value}
            </div>
          ))}
        </div>
      )}

      {/* Error Message */}
      {job.error && (
        <div
          style={{
            marginTop: "var(--space-4)",
            padding: "var(--space-3)",
            background: "rgba(239, 68, 68, 0.1)",
            borderRadius: "var(--radius-md)",
            color: "var(--color-error)",
            fontSize: "var(--text-sm)",
          }}
        >
          <strong>Error:</strong> {job.error}
        </div>
      )}

      {/* Entity Extraction Status */}
      {job.entity_extraction_status && (
        <div
          style={{
            marginTop: "var(--space-4)",
            padding: "var(--space-3)",
            borderRadius: "var(--radius-md)",
            background:
              job.entity_extraction_status === "succeeded" ||
              job.entity_extraction_status === "completed"
                ? job.entity_extraction_result?.entities &&
                  job.entity_extraction_result.entities > 0
                  ? "rgba(34, 197, 94, 0.1)"
                  : "rgba(234, 179, 8, 0.1)"
                : job.entity_extraction_status === "running" ||
                    job.entity_extraction_status === "fallback"
                  ? "rgba(99, 102, 241, 0.1)"
                  : job.entity_extraction_status === "failed"
                    ? "rgba(239, 68, 68, 0.1)"
                    : "rgba(156, 163, 175, 0.1)",
            borderLeft: `3px solid ${
              job.entity_extraction_status === "succeeded" ||
              job.entity_extraction_status === "completed"
                ? job.entity_extraction_result?.entities &&
                  job.entity_extraction_result.entities > 0
                  ? "var(--color-success)"
                  : "var(--color-warning)"
                : job.entity_extraction_status === "running" ||
                    job.entity_extraction_status === "fallback"
                  ? "var(--color-accent-primary)"
                  : job.entity_extraction_status === "failed"
                    ? "var(--color-error)"
                    : "var(--color-text-muted)"
            }`,
          }}
        >
          <div
            style={{
              fontSize: "var(--text-sm)",
              fontWeight: 600,
              marginBottom: "var(--space-2)",
            }}
          >
            {(job.entity_extraction_status === "succeeded" ||
              job.entity_extraction_status === "completed") &&
            job.entity_extraction_result?.entities !== undefined
              ? job.entity_extraction_result.entities > 0
                ? `Entity Extraction: ${job.entity_extraction_result.entities} entities found`
                : "Entity Extraction: No entities found"
              : job.entity_extraction_status === "running"
                ? "Entity Extraction: Running..."
                : job.entity_extraction_status === "fallback"
                  ? `Entity Extraction: Fallback (${job.entity_extraction_result?.provider || "local"})`
                  : job.entity_extraction_status === "failed"
                    ? "Entity Extraction: Failed"
                    : job.entity_extraction_status === "skipped"
                      ? "Entity Extraction: Not configured"
                      : `Entity Extraction: ${job.entity_extraction_status}`}
          </div>
          {hasExtractionCounts(job.entity_extraction_result) &&
            job.entity_extraction_result && (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))",
                  gap: "var(--space-2)",
                }}
              >
                {extractionCountItems(job.entity_extraction_result).map(
                  ({ label, value }) => (
                    <div key={label}>
                      <div
                        style={{
                          fontSize: "var(--text-xs)",
                          color: "var(--color-text-tertiary)",
                        }}
                      >
                        {label}
                      </div>
                      <div style={{ fontWeight: 600 }}>{value}</div>
                    </div>
                  ),
                )}
              </div>
            )}
          {job.entity_extraction_error && (
            <div
              style={{
                fontSize: "var(--text-xs)",
                color: "var(--color-error)",
                marginTop: "var(--space-1)",
              }}
            >
              {job.entity_extraction_error}
            </div>
          )}
          {job.entity_extraction_result?.fallback && (
            <div
              style={{
                fontSize: "var(--text-xs)",
                color: "var(--color-warning)",
                marginTop: "var(--space-1)",
              }}
            >
              ⚠ Results from local fallback extraction
            </div>
          )}
        </div>
      )}

      {normalizeTableExtraction(result) && (
        <TableExtractionPanel
          summary={normalizeTableExtraction(result) as TableExtractionSummary}
        />
      )}

      {/* Result Summary */}
      {hasTerminalOutcome(job) && (
        <div
          style={{
            marginTop: "var(--space-4)",
            padding: "var(--space-3)",
            background: "rgba(34, 197, 94, 0.1)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <div
            style={{
              fontSize: "var(--text-sm)",
              fontWeight: 600,
              marginBottom: "var(--space-2)",
              color: "var(--color-success)",
            }}
          >
            Ingestion Complete
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(90px, 1fr))",
              gap: "var(--space-2)",
            }}
          >
            {resultCountItems(job).map((item) => (
              <div key={item.label}>
                <div
                  style={{
                    fontSize: "var(--text-xs)",
                    color: "var(--color-text-tertiary)",
                  }}
                >
                  {item.label}
                </div>
                <div style={{ fontWeight: 600 }}>{item.value}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function FileUpload() {
  const { tenantId, subjectId } = useTenant();
  return <FileUploadBody key={JSON.stringify([tenantId, subjectId])} />;
}

function FileUploadBody() {
  const {
    uploading: legacyUploading,
    advancedSubmitting,
    error: uploadError,
    advancedError,
    ingestCodeBundle,
    ingestFeed,
    getIngestionCapabilities,
    getJobStatus,
    listJobs,
  } = useIngestion();
  const { tenantId, subjectId } = useTenant();
  const { getConfig } = useConfig();
  const [dragging, setDragging] = useState(false);
  const [jobs, setJobs] = useState<IngestionJob[]>([]);
  const [uploadValidationError, setUploadValidationError] = useState<
    string | null
  >(null);
  const [localUploadError, setLocalUploadError] = useState<string | null>(null);
  const [batchUploading, setBatchUploading] = useState(false);
  const [batchSummary, setBatchSummary] = useState<string | null>(null);
  const [knownBatches, setKnownBatches] = useState<BatchStatusResponse[]>([]);
  const [batchRestoreError, setBatchRestoreError] = useState<string | null>(
    null,
  );
  const [reselectSummary, setReselectSummary] = useState<string | null>(null);
  const [uploadLimits, setUploadLimits] = useState<UploadLimits>(
    DEFAULT_UPLOAD_LIMITS,
  );
  const [capabilities, setCapabilities] =
    useState<IngestionCapabilities | null>(null);
  const [capabilitiesLoaded, setCapabilitiesLoaded] = useState(false);
  const [tablePreserveTablesEnabled, setTablePreserveTablesEnabled] = useState<
    boolean | null
  >(null);
  const [tableConfigLoaded, setTableConfigLoaded] = useState(false);
  const [uploadCollection, setUploadCollection] = useState("general");
  const [codeBundle, setCodeBundle] = useState<File | null>(null);
  const [codeCollection, setCodeCollection] = useState("code");
  const [feedUrl, setFeedUrl] = useState("");
  const [feedCollection, setFeedCollection] = useState("feeds");
  const [feedConfig, setFeedConfig] = useState("");
  const [advancedValidationError, setAdvancedValidationError] = useState<
    string | null
  >(null);
  const pollIntervalRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const directoryInputRef = useRef<HTMLInputElement>(null);
  const uploadAbortControllersRef = useRef<AbortController[]>([]);
  const mountedRef = useRef(true);
  const uploading = legacyUploading || batchUploading;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      uploadAbortControllersRef.current.forEach((controller) =>
        controller.abort(),
      );
      uploadAbortControllersRef.current = [];
      if (pollIntervalRef.current) {
        clearInterval(pollIntervalRef.current);
        pollIntervalRef.current = null;
      }
    };
  }, []);

  // Load jobs on mount
  useEffect(() => {
    void (async () => {
      const jobList = await listJobs();
      if (mountedRef.current) setJobs(jobList);
    })();
  }, [listJobs]);

  useEffect(() => {
    void (async () => {
      const [nextCapabilities, uploadCapabilities] = await Promise.all([
        getIngestionCapabilities(),
        fetch(`${API_BASE}/ingest/capabilities`, {
          credentials: "include",
          headers: tenantRequestHeaders(tenantId, subjectId),
        })
          .then(async (response) =>
            response.ok
              ? readJsonResponse<Record<string, unknown>>(response)
              : undefined,
          )
          .catch(() => undefined),
      ]);
      if (!mountedRef.current) return;
      setCapabilities(nextCapabilities);
      const rawLimits = (
        uploadCapabilities?.limits &&
        typeof uploadCapabilities.limits === "object"
          ? uploadCapabilities.limits
          : uploadCapabilities
      ) as Record<string, unknown> | undefined;
      if (rawLimits) {
        setUploadLimits({
          maxFileBytes: Number(
            rawLimits.max_file_bytes ??
              rawLimits.maxFileBytes ??
              DEFAULT_UPLOAD_LIMITS.maxFileBytes,
          ),
          maxBatchFiles: Number(
            rawLimits.max_batch_files ??
              rawLimits.maxBatchFiles ??
              DEFAULT_UPLOAD_LIMITS.maxBatchFiles,
          ),
          maxBatchBytes: Number(
            rawLimits.max_batch_bytes ??
              rawLimits.maxBatchBytes ??
              DEFAULT_UPLOAD_LIMITS.maxBatchBytes,
          ),
          uploadConcurrency: Number(
            rawLimits.upload_concurrency ??
              rawLimits.uploadConcurrency ??
              DEFAULT_UPLOAD_LIMITS.uploadConcurrency,
          ),
        });
      }
      setCapabilitiesLoaded(true);
    })();
  }, [getIngestionCapabilities, subjectId, tenantId]);

  useEffect(() => {
    void (async () => {
      const data = await getConfig();
      if (!mountedRef.current) return;
      const item = data?.config.rag_semantic_chunking_preserve_tables;
      setTablePreserveTablesEnabled(
        typeof item?.value === "boolean" ? item.value : null,
      );
      setTableConfigLoaded(true);
    })();
  }, [getConfig]);

  const activeJobIds = useMemo(
    () =>
      jobs
        .filter(
          (job) => job.status === "pending" || job.status === "processing",
        )
        .map((job) => job.job_id),
    [jobs],
  );
  const activeJobIdsKey = activeJobIds.join("\u0000");

  // Poll visible non-terminal jobs, including durable jobs loaded after refresh.
  useEffect(() => {
    if (!activeJobIdsKey) return;
    const jobIds = activeJobIdsKey.split("\u0000").filter(Boolean);
    let cancelled = false;

    const scheduleNextPoll = () => {
      if (cancelled || !mountedRef.current) return;
      pollIntervalRef.current = window.setTimeout(() => {
        void pollJobs();
      }, 1000);
    };

    async function pollJobs() {
      const refreshedJobs = await Promise.all(
        jobIds.map(async (jobId) => getJobStatus(jobId)),
      );
      if (cancelled || !mountedRef.current) return;
      const refreshedById = new Map(
        refreshedJobs
          .filter((job): job is IngestionJob => Boolean(job))
          .map((job) => [job.job_id, job]),
      );
      if (refreshedById.size > 0) {
        setJobs((prev) =>
          prev.map((job) => refreshedById.get(job.job_id) ?? job),
        );
      }
      scheduleNextPoll();
    }

    scheduleNextPoll();

    return () => {
      cancelled = true;
      if (pollIntervalRef.current) {
        clearTimeout(pollIntervalRef.current);
        pollIntervalRef.current = null;
      }
    };
  }, [activeJobIdsKey, getJobStatus]);

  const loadJobs = useCallback(async () => {
    const jobList = await listJobs();
    if (mountedRef.current) setJobs(jobList);
  }, [listJobs]);

  const batchStorageKey = useMemo(
    () =>
      `thr-ingestion-batches:${tenantId || "default"}:${subjectId || "default"}`,
    [subjectId, tenantId],
  );

  const loadKnownBatches = useCallback(async () => {
    const ids = JSON.parse(
      window.localStorage.getItem(batchStorageKey) || "[]",
    ) as string[];
    if (ids.length === 0) {
      setKnownBatches([]);
      setBatchRestoreError(null);
      return;
    }
    const responses = await Promise.all(
      ids.map(async (id) => {
        try {
          const response = await fetch(
            resolveApiUrl(`/v1/ingestion/batches/${encodeURIComponent(id)}`),
            {
              credentials: "include",
              headers: tenantRequestHeaders(tenantId, subjectId),
            },
          );
          if (!response.ok) return null;
          return (
            (await readJsonResponse<BatchStatusResponse>(response).catch(
              () => null,
            )) ?? null
          );
        } catch {
          return null;
        }
      }),
    );
    if (mountedRef.current) {
      const batches = responses.filter((item): item is BatchStatusResponse =>
        Boolean(item),
      );
      const failedCount = responses.length - batches.length;
      setKnownBatches(batches);
      setBatchRestoreError(
        failedCount > 0
          ? `${failedCount} stored batch manifest(s) could not be restored for this tenant.`
          : null,
      );
      const restoredJobs = batches.flatMap(jobsFromBatch);
      if (restoredJobs.length > 0) {
        setJobs((prev) => {
          const byId = new Map(prev.map((job) => [job.job_id, job]));
          for (const job of restoredJobs) byId.set(job.job_id, job);
          return Array.from(byId.values());
        });
      }
    }
  }, [batchStorageKey, subjectId, tenantId]);

  useEffect(() => {
    void loadKnownBatches();
  }, [loadKnownBatches]);

  const rememberBatch = useCallback(
    (batchId: string | null) => {
      if (!batchId) return;
      const ids = JSON.parse(
        window.localStorage.getItem(batchStorageKey) || "[]",
      ) as string[];
      const next = [batchId, ...ids.filter((id) => id !== batchId)].slice(
        0,
        10,
      );
      window.localStorage.setItem(batchStorageKey, JSON.stringify(next));
      void loadKnownBatches();
    },
    [batchStorageKey, loadKnownBatches],
  );

  const retryJob = useCallback(
    async (jobId: string) => {
      setLocalUploadError(null);
      const response = await fetch(
        `${API_BASE}/ingest/jobs/${encodeURIComponent(jobId)}/retry`,
        {
          method: "POST",
          credentials: "include",
          headers: tenantRequestHeaders(tenantId, subjectId),
        },
      );
      const body =
        (await readJsonResponse<Record<string, unknown>>(response).catch(
          () => undefined,
        )) ?? {};
      if (!response.ok) {
        setLocalUploadError(
          errorMessage(body, `Retry failed: ${response.status}`),
        );
        return;
      }
      if (body.job && typeof body.job === "object") {
        setJobs((prev) =>
          prev.map((job) =>
            job.job_id === jobId ? (body.job as IngestionJob) : job,
          ),
        );
      } else {
        await loadJobs();
      }
    },
    [loadJobs, subjectId, tenantId],
  );

  const createBatch = useCallback(
    async (
      candidates: ValidatedUploadCandidate[],
      signal: AbortSignal,
    ): Promise<string | null> => {
      if (
        candidates.length <= 1 &&
        !candidates[0]?.relativePath.includes("/")
      ) {
        return null;
      }
      const response = await fetch(resolveApiUrl("/v1/ingestion/batches"), {
        method: "POST",
        credentials: "include",
        headers: (() => {
          const headers = tenantRequestHeaders(tenantId, subjectId);
          headers.set("Content-Type", "application/json");
          return headers;
        })(),
        signal,
        body: JSON.stringify({
          collection: uploadCollection.trim() || "general",
          files: candidates.map((candidate) => ({
            client_file_id: candidate.clientFileId,
            relative_path: candidate.relativePath,
            size: candidate.file.size,
            name: candidate.file.name,
          })),
        }),
      });
      const body =
        (await readJsonResponse<Record<string, unknown>>(response).catch(
          () => undefined,
        )) ?? {};
      if (!response.ok) {
        throw new Error(
          errorMessage(body, `Batch creation failed: ${response.status}`),
        );
      }
      if (typeof (body as BatchCreateResponse).batch_id !== "string") {
        throw new Error("Batch creation response did not include a batch id.");
      }
      return (body as BatchCreateResponse).batch_id;
    },
    [subjectId, tenantId, uploadCollection],
  );

  const uploadOneCandidate = useCallback(
    async (
      candidate: ValidatedUploadCandidate,
      batchId: string | null,
      signal: AbortSignal,
    ): Promise<FileUploadResponse | null> => {
      const formData = new FormData();
      formData.append("file", candidate.file);
      formData.append("collection", uploadCollection.trim() || "general");
      formData.append("client_file_id", candidate.clientFileId);
      formData.append("relative_path", candidate.relativePath);
      if (batchId) formData.append("batch_id", batchId);

      const response = await fetch(`${API_BASE}/ingest/upload`, {
        method: "POST",
        credentials: "include",
        headers: tenantRequestHeaders(tenantId, subjectId),
        body: formData,
        signal,
      });
      const body =
        (await readJsonResponse<Record<string, unknown>>(response).catch(
          () => undefined,
        )) ?? {};
      if (!response.ok) {
        throw new Error(
          errorMessage(
            body,
            `Upload failed for ${candidate.relativePath}: ${response.status}`,
          ),
        );
      }
      if (typeof body.job_id !== "string") {
        throw new Error(
          `Upload response for ${candidate.relativePath} did not include a job id.`,
        );
      }
      return body as FileUploadResponse;
    },
    [subjectId, tenantId, uploadCollection],
  );

  const processUploadCandidates = useCallback(
    async (candidates: UploadCandidate[]) => {
      setUploadValidationError(null);
      setLocalUploadError(null);
      setBatchSummary(null);
      setReselectSummary(null);
      const { valid, issues } = validateUploadCandidates(
        candidates,
        uploadLimits,
      );
      if (issues.length > 0) {
        setUploadValidationError(
          issues
            .slice(0, 5)
            .map((issue) => `${issue.relativePath}: ${issue.message}`)
            .join(" "),
        );
      }
      if (valid.length === 0) return;

      const acceptedIds = new Set(
        knownBatches
          .flatMap(batchAcceptedItems)
          .map((item) => item.client_file_id)
          .filter((id): id is string => Boolean(id)),
      );
      const alreadyAccepted = valid.filter((candidate) =>
        acceptedIds.has(candidate.clientFileId),
      );
      if (alreadyAccepted.length > 0) {
        setReselectSummary(
          `${alreadyAccepted.length}/${valid.length} selected file(s) already exist in accepted batch manifests. The server jobs remain attached to the original tenant; new uploads will reconcile by client_file_id.`,
        );
      }

      const controller = new AbortController();
      uploadAbortControllersRef.current.push(controller);
      setBatchUploading(true);
      setBatchSummary(
        valid.length === 1
          ? `Submitting ${valid[0].relativePath}`
          : `Submitting ${valid.length} files with ${uploadLimits.uploadConcurrency} parallel uploads`,
      );

      try {
        const batchId = await createBatch(valid, controller.signal);
        rememberBatch(batchId);
        let cursor = 0;
        let accepted = 0;
        const acceptedJobs: IngestionJob[] = [];

        async function worker() {
          while (cursor < valid.length) {
            const next = valid[cursor];
            cursor += 1;
            try {
              const response = await uploadOneCandidate(
                next,
                batchId,
                controller.signal,
              );
              if (!response) continue;
              accepted += 1;
              const now = new Date().toISOString();
              acceptedJobs.push(
                response.job ?? {
                  job_id: response.job_id,
                  status: "pending",
                  file_name: next.relativePath,
                  file_type:
                    fileExtension(next.file.name).replace(/^\./, "") ||
                    "unknown",
                  progress: 0,
                  stages: [],
                  created_at: now,
                  updated_at: now,
                },
              );
              if (mountedRef.current) {
                setJobs((prev) => [
                  ...(response.job
                    ? [response.job]
                    : [
                        {
                          job_id: response.job_id,
                          status: "pending" as const,
                          file_name: next.relativePath,
                          file_type:
                            fileExtension(next.file.name).replace(/^\./, "") ||
                            "unknown",
                          progress: 0,
                          stages: [],
                          created_at: now,
                          updated_at: now,
                        },
                      ]),
                  ...prev.filter((job) => job.job_id !== response.job_id),
                ]);
                setBatchSummary(
                  `Accepted ${accepted}/${valid.length} files for ingestion`,
                );
              }
            } catch (err) {
              if (controller.signal.aborted) return;
              const message =
                err instanceof Error ? err.message : "Upload failed";
              if (mountedRef.current) {
                setLocalUploadError(message);
              }
            }
          }
        }

        await Promise.all(
          Array.from(
            { length: Math.min(uploadLimits.uploadConcurrency, valid.length) },
            () => worker(),
          ),
        );
        if (mountedRef.current && acceptedJobs.length > 0) {
          setBatchSummary(
            `Accepted ${acceptedJobs.length}/${valid.length} files. Processing continues in durable jobs.`,
          );
        }
      } catch (err) {
        if (!controller.signal.aborted && mountedRef.current) {
          setLocalUploadError(
            err instanceof Error ? err.message : "Upload failed",
          );
        }
      } finally {
        uploadAbortControllersRef.current =
          uploadAbortControllersRef.current.filter(
            (item) => item !== controller,
          );
        if (mountedRef.current) setBatchUploading(false);
      }
    },
    [
      createBatch,
      knownBatches,
      rememberBatch,
      uploadLimits,
      uploadOneCandidate,
    ],
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
  }, []);

  const handleDrop = useCallback(
    async (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const files = await candidatesFromDataTransfer(e.dataTransfer);
      await processUploadCandidates(files);
    },
    [processUploadCandidates],
  );

  const handleFileSelect = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      await processUploadCandidates(candidatesFromFileList(e.target.files));
      e.target.value = "";
    },
    [processUploadCandidates],
  );

  const refreshJob = async (jobId: string) => {
    const job = await getJobStatus(jobId);
    if (job && mountedRef.current) {
      setJobs((prev) => prev.map((j) => (j.job_id === job.job_id ? job : j)));
    }
  };

  const registerAdvancedJob = useCallback((job: IngestionJob) => {
    if (!mountedRef.current) return;
    setJobs((prev) => [
      job,
      ...prev.filter((existing) => existing.job_id !== job.job_id),
    ]);
  }, []);

  const handleCodeSubmit = useCallback(async () => {
    setAdvancedValidationError(null);
    const disabledReason = capabilityDisabled(capabilities, "code_aware");
    if (disabledReason) {
      setAdvancedValidationError(
        `Code-aware ingestion is unavailable: ${disabledReason}`,
      );
      return;
    }
    if (!codeBundle) {
      setAdvancedValidationError(
        "Select an explicit code bundle before starting code-aware ingestion.",
      );
      return;
    }
    if (!isSupportedCodeBundle(codeBundle.name)) {
      setAdvancedValidationError(
        "Code-aware ingestion accepts explicit .zip, .tar, .tgz, or .tar.gz bundles only.",
      );
      return;
    }
    const response = await ingestCodeBundle(
      codeBundle,
      codeCollection.trim() || "code",
    );
    if (response) {
      registerAdvancedJob(
        jobFromAdvancedResponse(response, {
          fileName: codeBundle.name,
          fileType: "code",
        }),
      );
    }
  }, [
    capabilities,
    codeBundle,
    codeCollection,
    ingestCodeBundle,
    registerAdvancedJob,
  ]);

  const handleFeedSubmit = useCallback(async () => {
    setAdvancedValidationError(null);
    const disabledReason = capabilityDisabled(capabilities, "feed_ingestion");
    if (disabledReason) {
      setAdvancedValidationError(
        `Feed ingestion is unavailable: ${disabledReason}`,
      );
      return;
    }
    const trimmedUrl = feedUrl.trim();
    if (!isAllowedFeedUrl(trimmedUrl)) {
      setAdvancedValidationError(
        "Feed URL must be an explicit http:// or https:// URL.",
      );
      return;
    }
    let config: Record<string, unknown> | undefined;
    if (feedConfig.trim()) {
      try {
        const parsed = JSON.parse(feedConfig) as unknown;
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("Feed config must be a JSON object.");
        }
        config = parsed as Record<string, unknown>;
      } catch (err) {
        setAdvancedValidationError(
          err instanceof Error
            ? err.message
            : "Feed config must be valid JSON.",
        );
        return;
      }
    }
    const response = await ingestFeed({
      url: trimmedUrl,
      collection: feedCollection.trim() || "feeds",
      config,
    });
    if (response) {
      registerAdvancedJob(
        jobFromAdvancedResponse(response, {
          fileName: trimmedUrl,
          fileType: "feed",
        }),
      );
    }
  }, [
    capabilities,
    feedCollection,
    feedConfig,
    feedUrl,
    ingestFeed,
    registerAdvancedJob,
  ]);

  const codeDisabledReason = capabilityDisabled(capabilities, "code_aware");
  const feedDisabledReason = capabilityDisabled(capabilities, "feed_ingestion");

  return (
    <div className="animate-fadeIn">
      <div className="page-header">
        <h2>File Upload</h2>
        <p>Upload documents for multimodal ingestion with OCR support</p>
      </div>

      {/* Supported Formats */}
      <div style={{ marginBottom: "var(--space-6)" }}>
        <div
          style={{
            fontSize: "var(--text-sm)",
            color: "var(--color-text-secondary)",
            marginBottom: "var(--space-2)",
          }}
        >
          Supported formats:
        </div>
        <div
          style={{ display: "flex", gap: "var(--space-2)", flexWrap: "wrap" }}
        >
          {SUPPORTED_FORMATS.map((f) => (
            <span
              key={f.ext}
              style={{
                background: "var(--color-bg-tertiary)",
                padding: "var(--space-1) var(--space-2)",
                borderRadius: "var(--radius-sm)",
                fontSize: "var(--text-xs)",
                color: "var(--color-text-secondary)",
              }}
            >
              {f.ext}
            </span>
          ))}
        </div>
      </div>

      {/* Upload Zone */}
      <div
        className={`upload-zone ${dragging ? "dragging" : ""}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept={SUPPORTED_FORMATS.map((f) => f.ext).join(",")}
          onChange={handleFileSelect}
          style={{ display: "none" }}
        />
        <input
          ref={directoryInputRef}
          type="file"
          multiple
          accept={SUPPORTED_FORMATS.map((f) => f.ext).join(",")}
          onChange={handleFileSelect}
          style={{ display: "none" }}
          {...{ webkitdirectory: "" }}
        />

        {uploading ? (
          <>
            <div
              className="spinner"
              style={{ width: 48, height: 48, margin: "0 auto var(--space-4)" }}
            />
            <p style={{ fontSize: "var(--text-lg)", fontWeight: 500 }}>
              Uploading...
            </p>
            {batchSummary && (
              <p
                style={{
                  fontSize: "var(--text-sm)",
                  color: "var(--color-text-tertiary)",
                }}
              >
                {batchSummary}
              </p>
            )}
          </>
        ) : (
          <>
            <svg
              className="upload-icon"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <p
              style={{
                fontSize: "var(--text-lg)",
                fontWeight: 500,
                marginBottom: "var(--space-2)",
              }}
            >
              Drop files here or click to browse
            </p>
            <p
              style={{
                fontSize: "var(--text-sm)",
                color: "var(--color-text-tertiary)",
              }}
            >
              {SUPPORTED_FORMAT_HELP}
              <br />
              {LEGACY_CONVERSION_HELP}
            </p>
            <button
              type="button"
              className="btn btn-secondary"
              style={{ marginTop: "var(--space-3)" }}
              onClick={(event) => {
                event.stopPropagation();
                directoryInputRef.current?.click();
              }}
            >
              Select directory
            </button>
          </>
        )}
      </div>

      <div className="card" style={{ marginTop: "var(--space-4)" }}>
        <label className="form-label" htmlFor="upload-collection">
          Collection
        </label>
        <input
          id="upload-collection"
          className="form-input"
          value={uploadCollection}
          onChange={(event) => setUploadCollection(event.target.value)}
          disabled={uploading}
        />
        <p
          style={{
            fontSize: "var(--text-xs)",
            color: "var(--color-text-tertiary)",
            marginTop: "var(--space-2)",
          }}
        >
          Limits: {uploadLimits.maxBatchFiles} files and{" "}
          {formatBytes(uploadLimits.maxBatchBytes)} per batch,{" "}
          {formatBytes(uploadLimits.maxFileBytes)} per file,{" "}
          {uploadLimits.uploadConcurrency} parallel uploads.
        </p>
        {batchRestoreError && !uploading && (
          <div
            role="status"
            style={{
              color: "var(--color-warning)",
              fontSize: "var(--text-sm)",
              marginTop: "var(--space-2)",
            }}
          >
            {batchRestoreError}
          </div>
        )}
        {knownBatches.length > 0 && !uploading && (
          <div
            role="status"
            style={{
              color: "var(--color-text-secondary)",
              fontSize: "var(--text-sm)",
              marginTop: "var(--space-2)",
            }}
          >
            Restored {knownBatches.length} accepted batch
            {knownBatches.length > 1 ? "es" : ""} for this tenant with{" "}
            {knownBatches.reduce(
              (total, batch) => total + batchAcceptedItems(batch).length,
              0,
            )}{" "}
            accepted item(s).
          </div>
        )}
        {reselectSummary && !uploading && (
          <div
            role="status"
            style={{
              color: "var(--color-text-secondary)",
              fontSize: "var(--text-sm)",
              marginTop: "var(--space-2)",
            }}
          >
            {reselectSummary}
          </div>
        )}
        {batchSummary && !uploading && (
          <div
            role="status"
            style={{
              color: "var(--color-text-secondary)",
              fontSize: "var(--text-sm)",
              marginTop: "var(--space-2)",
            }}
          >
            {batchSummary}
          </div>
        )}
      </div>

      <div className="card" style={{ marginTop: "var(--space-4)" }}>
        <div className="card-header">
          <div>
            <h3>Table-aware extraction</h3>
            <p style={{ fontSize: "var(--text-sm)" }}>
              Uses tenant configuration key
              rag_semantic_chunking_preserve_tables during the existing
              ingestion pipeline.
            </p>
          </div>
          <span
            className={
              tablePreserveTablesEnabled === false
                ? "badge badge-warning"
                : "badge badge-info"
            }
          >
            {!tableConfigLoaded
              ? "Checking configuration"
              : tablePreserveTablesEnabled === false
                ? "Disabled"
                : tablePreserveTablesEnabled === true
                  ? "Enabled"
                  : "Config unavailable"}
          </span>
        </div>
        {tableConfigLoaded && tablePreserveTablesEnabled === false && (
          <div className="config-alert config-alert-warning">
            Table previews will be skipped until
            rag_semantic_chunking_preserve_tables is enabled for this tenant.
          </div>
        )}
      </div>

      {/* Upload Error */}
      {(uploadValidationError || localUploadError || uploadError) && (
        <div
          style={{
            marginTop: "var(--space-4)",
            padding: "var(--space-4)",
            background: "rgba(239, 68, 68, 0.1)",
            borderRadius: "var(--radius-lg)",
            color: "var(--color-error)",
          }}
        >
          <strong>Upload Error:</strong>{" "}
          {uploadValidationError || localUploadError || uploadError}
        </div>
      )}

      {/* Advanced Sources */}
      <div className="card" style={{ marginTop: "var(--space-6)" }}>
        <div className="card-header">
          <div>
            <h3>Advanced Sources</h3>
            <p style={{ fontSize: "var(--text-sm)" }}>
              Submit explicit code bundles or allowed feed URLs through
              backend-gated ingestion contracts.
            </p>
          </div>
          {!capabilitiesLoaded && (
            <span className="badge badge-info">Checking capabilities</span>
          )}
        </div>

        {!capabilities && capabilitiesLoaded && (
          <div
            className="config-alert config-alert-warning"
            style={{ marginBottom: "var(--space-4)" }}
          >
            Backend capability details are unavailable. Submissions will use the
            backend contract and show any returned feature error.
          </div>
        )}

        {(advancedValidationError || advancedError) && (
          <div
            className="config-alert config-alert-error"
            style={{ marginBottom: "var(--space-4)" }}
          >
            {advancedValidationError || advancedError}
          </div>
        )}

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
            gap: "var(--space-4)",
          }}
        >
          <section
            className="card"
            aria-label="Code-aware ingestion"
            style={{ marginBottom: 0 }}
          >
            <h4 style={{ marginBottom: "var(--space-2)" }}>
              Code-aware bundle
            </h4>
            <p
              style={{
                fontSize: "var(--text-sm)",
                color: "var(--color-text-tertiary)",
                marginBottom: "var(--space-4)",
              }}
            >
              Browser ingestion only accepts an explicit archive bundle. Local
              filesystem paths are not submitted from the frontend.
            </p>
            {codeDisabledReason && (
              <div
                className="config-alert config-alert-warning"
                style={{ marginBottom: "var(--space-3)" }}
              >
                Code-aware ingestion disabled: {codeDisabledReason}
              </div>
            )}
            <label className="form-label" htmlFor="code-collection">
              Collection
            </label>
            <input
              id="code-collection"
              className="form-input"
              value={codeCollection}
              onChange={(event) => setCodeCollection(event.target.value)}
              disabled={Boolean(codeDisabledReason) || advancedSubmitting}
            />
            <label
              className="form-label"
              htmlFor="code-bundle"
              style={{ marginTop: "var(--space-3)" }}
            >
              Bundle file
            </label>
            <input
              id="code-bundle"
              className="form-input"
              type="file"
              accept={CODE_BUNDLE_FORMATS.join(",")}
              onChange={(event) =>
                setCodeBundle(event.target.files?.[0] ?? null)
              }
              disabled={Boolean(codeDisabledReason) || advancedSubmitting}
            />
            {codeBundle && (
              <p
                style={{
                  fontSize: "var(--text-xs)",
                  color: "var(--color-text-tertiary)",
                  marginTop: "var(--space-2)",
                }}
              >
                Selected: {codeBundle.name}
              </p>
            )}
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleCodeSubmit}
              disabled={Boolean(codeDisabledReason) || advancedSubmitting}
              style={{ marginTop: "var(--space-4)" }}
            >
              {advancedSubmitting ? "Submitting..." : "Start code ingestion"}
            </button>
          </section>

          <section
            className="card"
            aria-label="Feed ingestion"
            style={{ marginBottom: 0 }}
          >
            <h4 style={{ marginBottom: "var(--space-2)" }}>Feed URL</h4>
            <p
              style={{
                fontSize: "var(--text-sm)",
                color: "var(--color-text-tertiary)",
                marginBottom: "var(--space-4)",
              }}
            >
              Submit a single allowed RSS/Atom URL with optional JSON config.
              The backend applies network policy and source validation.
            </p>
            {feedDisabledReason && (
              <div
                className="config-alert config-alert-warning"
                style={{ marginBottom: "var(--space-3)" }}
              >
                Feed ingestion disabled: {feedDisabledReason}
              </div>
            )}
            <label className="form-label" htmlFor="feed-url">
              Feed URL
            </label>
            <input
              id="feed-url"
              className="form-input"
              type="url"
              placeholder="https://example.com/feed.xml"
              value={feedUrl}
              onChange={(event) => setFeedUrl(event.target.value)}
              disabled={Boolean(feedDisabledReason) || advancedSubmitting}
            />
            <label
              className="form-label"
              htmlFor="feed-collection"
              style={{ marginTop: "var(--space-3)" }}
            >
              Collection
            </label>
            <input
              id="feed-collection"
              className="form-input"
              value={feedCollection}
              onChange={(event) => setFeedCollection(event.target.value)}
              disabled={Boolean(feedDisabledReason) || advancedSubmitting}
            />
            <label
              className="form-label"
              htmlFor="feed-config"
              style={{ marginTop: "var(--space-3)" }}
            >
              Config JSON (optional)
            </label>
            <textarea
              id="feed-config"
              className="form-input"
              rows={3}
              placeholder={'{"max_items": 10}'}
              value={feedConfig}
              onChange={(event) => setFeedConfig(event.target.value)}
              disabled={Boolean(feedDisabledReason) || advancedSubmitting}
            />
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleFeedSubmit}
              disabled={Boolean(feedDisabledReason) || advancedSubmitting}
              style={{ marginTop: "var(--space-4)" }}
            >
              {advancedSubmitting ? "Submitting..." : "Start feed ingestion"}
            </button>
          </section>
        </div>
      </div>

      {/* Jobs List */}
      {jobs.length > 0 && (
        <div style={{ marginTop: "var(--space-8)" }}>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "var(--space-4)",
            }}
          >
            <h3>Ingestion Jobs</h3>
            <button className="btn btn-secondary" onClick={loadJobs}>
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <polyline points="23 4 23 10 17 10" />
                <polyline points="1 20 1 14 7 14" />
                <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
              </svg>
              Refresh All
            </button>
          </div>

          {jobs.map((job) => (
            <JobCard
              key={job.job_id}
              job={job}
              onRefresh={() => refreshJob(job.job_id)}
              onRetry={() => void retryJob(job.job_id)}
            />
          ))}
        </div>
      )}

      {/* Empty State */}
      {jobs.length === 0 && !uploading && (
        <div className="empty-state" style={{ marginTop: "var(--space-8)" }}>
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
          >
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
            <polyline points="14 2 14 8 20 8" />
          </svg>
          <p>No ingestion jobs yet. Upload a file to get started.</p>
        </div>
      )}
    </div>
  );
}
