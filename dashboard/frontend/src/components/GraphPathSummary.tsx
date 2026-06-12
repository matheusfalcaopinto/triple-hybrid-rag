/**
 * GraphPathSummary — renders structured graph traversal paths as
 * entity → relation → entity chains.
 *
 * Each path is visualised as a horizontal chain of styled entity badges
 * connected by directional relation labels.  Debug raw JSON is hidden
 * behind a collapsible details/summary toggle.
 */

import { useMemo } from 'react';
import type { GraphPath } from '../types';
import { formatScore } from '../utils/formatScore';
import { RedactedText } from './RedactedText';

/* ------------------------------------------------------------------ */
/*  Types                                                              */
/* ------------------------------------------------------------------ */

export interface GraphPathSummaryProps {
  /** Array of graph traversal paths from a retrieval response. */
  graphPaths: GraphPath[];
  /** Maximum number of paths to display before adding a scroll container. */
  maxVisiblePaths?: number;
  /** When true the component shows a "graph search disabled" message
   *  instead of the standard empty state. */
  graphDisabled?: boolean;
}

interface PathStep {
  /** Entity / relation display label. */
  label: string;
  /** Whether this step is a relation (renders as arrow label vs pill). */
  isRelation: boolean;
}

interface ExtractedPath {
  /** Ordered alternating entity & relation steps. */
  steps: PathStep[];
  /** Arbitrary extra metadata from the source dict. */
  meta: Record<string, unknown>;
}

/* ------------------------------------------------------------------ */
/*  Path extraction helpers                                            */
/* ------------------------------------------------------------------ */

/** Max paths to display before adding a scrollable container. */
const DEFAULT_MAX_VISIBLE = 8;

/** Fallback entity label when we cannot derive a name. */
const UNKNOWN_ENTITY = 'Entity';
/** Fallback relation label. */
const UNKNOWN_RELATION = '?';

/**
 * Try to read a string value from an unknown-shaped object.
 * Checks commonly-used keys in order.
 */
function _lookupString(
  obj: Record<string, unknown>,
  keys: string[],
): string | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'string' && v.length > 0) return v;
  }
  return undefined;
}

/**
 * Convert a raw GraphPath dict into one or more ExtractedPath entries.
 *
 * The raw shape comes from the retrieval backend (PuppyGraph / Neo4j / SQL
 * fallback) and varies by provider, so this function is deliberately
 * lenient.  We try several known layouts:
 *
 *  1. `steps` / `segments` array of alternating entity/relation objects.
 *  2. Pairwise `node_ids` + `relation_ids` with an `entity_map` lookup.
 *  3. Single-step fallback using `source_entity` + `relation` + `target_entity`.
 *  4. Bare `path` string.
 */
function extractPaths(raw: GraphPath): ExtractedPath[] {
  const dict = raw as Record<string, unknown>;
  const meta: Record<string, unknown> = {};
  // Collect everything that isn't a known structural key as metadata.
  const structuralKeys = new Set([
    'steps', 'segments', 'path', 'node_ids', 'relation_ids',
    'entity_map', 'source_entity', 'target_entity', 'relation',
    'source', 'score', 'confidence',
  ]);

  for (const [k, v] of Object.entries(dict)) {
    if (!structuralKeys.has(k)) meta[k] = v;
  }

  // 1) steps / segments array
  const stepsArr = (dict.steps ?? dict.segments) as
    | Array<Record<string, unknown>>
    | undefined;
  if (Array.isArray(stepsArr) && stepsArr.length > 0) {
    const steps: PathStep[] = [];
    for (let i = 0; i < stepsArr.length; i++) {
      const s = stepsArr[i];
      const label =
        _lookupString(s, ['name', 'label', 'entity_name', 'relation_type', 'type', 'title']) ??
        (i % 2 === 0 ? UNKNOWN_ENTITY : UNKNOWN_RELATION);
      steps.push({ label, isRelation: i % 2 !== 0 });
    }
    return [{ steps, meta }];
  }

  // 2) Pairwise node_ids / relation_ids with entity_map
  const nodeIds = dict.node_ids as string[] | undefined;
  const relationIds = dict.relation_ids as string[] | undefined;
  const entityMap = dict.entity_map as Record<string, string> | undefined;

  if (Array.isArray(nodeIds) && nodeIds.length > 0) {
    const steps: PathStep[] = [];
    for (let i = 0; i < nodeIds.length; i++) {
      const entityName =
        (entityMap?.[nodeIds[i]]) ??
        _lookupString(dict, [`entity_${i}_name`, `node_${i}_label`]) ??
        nodeIds[i] ??
        UNKNOWN_ENTITY;
      steps.push({ label: entityName, isRelation: false });

      if (
        Array.isArray(relationIds) &&
        i < relationIds.length &&
        i < nodeIds.length - 1
      ) {
        const relName =
          (i < relationIds.length ? relationIds[i] : undefined) ??
          _lookupString(dict, [`relation_${i}_type`, `edge_${i}_label`]) ??
          UNKNOWN_RELATION;
        steps.push({ label: relName, isRelation: true });
      }
    }
    if (steps.length > 0) return [{ steps, meta }];
  }

  // 3) Single-hop: source_entity → [relation] → target_entity
  const source = _lookupString(dict, ['source_entity', 'source', 'from']);
  const target = _lookupString(dict, ['target_entity', 'target', 'to']);
  const relation = _lookupString(dict, ['relation', 'relation_type', 'type', 'label']);

  if (source || target) {
    const steps: PathStep[] = [
      { label: source ?? UNKNOWN_ENTITY, isRelation: false },
    ];
    if (relation) steps.push({ label: relation, isRelation: true });
    if (target) steps.push({ label: target, isRelation: false });
    return [{ steps, meta }];
  }

  // 4) Bare path string (e.g. "A -> B -> C")
  const pathStr = dict.path as string | undefined;
  if (typeof pathStr === 'string' && pathStr.length > 0) {
    const parts = pathStr.split(/\s*->\s*/);
    if (parts.length > 1) {
      const steps: PathStep[] = parts.map((label, i) => ({
        label: label.trim() || (i % 2 === 0 ? UNKNOWN_ENTITY : UNKNOWN_RELATION),
        isRelation: i % 2 !== 0,
      }));
      return [{ steps, meta }];
    }
  }

  // Fallback: render whatever we have as a single-step path.
  const label =
    _lookupString(dict, ['name', 'label', 'entity_name', 'title']) ??
    UNKNOWN_ENTITY;
  return [{ steps: [{ label, isRelation: false }], meta }];
}

/* ------------------------------------------------------------------ */
/*  Small inline SVG arrow                                             */
/* ------------------------------------------------------------------ */

function RelationArrow() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      style={{
        display: 'inline-block',
        verticalAlign: 'middle',
        margin: '0 var(--space-1)',
        flexShrink: 0,
      }}
    >
      <title>relation arrow</title>
      <path
        d="M10 4L14 8L10 12"
        stroke="var(--color-text-tertiary)"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M14 8H3"
        stroke="var(--color-text-tertiary)"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/*  Path metadata snippet                                              */
/* ------------------------------------------------------------------ */

function PathMetaBadge({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 'var(--space-1)',
        fontSize: 'var(--text-xs)',
        color: 'var(--color-text-tertiary)',
        background: 'var(--color-bg-elevated)',
        padding: '0 var(--space-2)',
        borderRadius: 'var(--radius-sm)',
        lineHeight: '1.6',
      }}
    >
      <span style={{ opacity: 0.7 }}>{label}</span>
      <span style={{ fontWeight: 500, color: 'var(--color-text-secondary)' }}>
        {typeof value === 'number' ? formatScore(value) : value}
      </span>
    </span>
  );
}

/* ------------------------------------------------------------------ */
/*  Main component                                                     */
/* ------------------------------------------------------------------ */

export function GraphPathSummary({
  graphPaths,
  maxVisiblePaths = DEFAULT_MAX_VISIBLE,
  graphDisabled = false,
}: GraphPathSummaryProps) {
  const extracted = useMemo(
    () => graphPaths.flatMap((gp) => extractPaths(gp)),
    [graphPaths],
  );

  /* ---- Empty / disabled states ---- */
  if (graphPaths.length === 0) {
    return (
      <div className="card" style={{ marginTop: 'var(--space-4)' }}>
        <div className="card-header">
          <h3 style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
            Graph Paths
          </h3>
        </div>
        <div className="empty-state" style={{ padding: 'var(--space-8)' }}>
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
          >
            <title>Graph paths</title>
            <circle cx="12" cy="12" r="3" />
            <circle cx="5" cy="5" r="1.5" />
            <circle cx="19" cy="5" r="1.5" />
            <circle cx="5" cy="19" r="1.5" />
            <circle cx="19" cy="19" r="1.5" />
            <line x1="12" y1="9" x2="12" y2="5" />
            <line x1="6.5" y1="6.5" x2="8" y2="8" />
            <line x1="17.5" y1="6.5" x2="16" y2="8" />
            <line x1="12" y1="15" x2="12" y2="19" />
            <line x1="6.5" y1="17.5" x2="8" y2="16" />
            <line x1="17.5" y1="17.5" x2="16" y2="16" />
          </svg>
          <p style={{ color: 'var(--color-text-tertiary)' }}>
            {graphDisabled
              ? 'Graph search is disabled. Enable it in configuration to see traversal paths.'
              : 'No graph paths traversed for this query.'}
          </p>
        </div>
      </div>
    );
  }

  const shouldScroll = extracted.length > maxVisiblePaths;

  return (
    <div className="card" style={{ marginTop: 'var(--space-4)' }}>
      <div className="card-header">
        <div>
          <h3 style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
            Graph Paths
          </h3>
          <p style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)' }}>
            {extracted.length} traversal{extracted.length > 1 ? 's' : ''} across{' '}
            {graphPaths.length} result{graphPaths.length > 1 ? 's' : ''}
          </p>
        </div>
      </div>

      <div
        style={
          shouldScroll
            ? {
                maxHeight: 360,
                overflowY: 'auto',
                paddingRight: 'var(--space-2)',
              }
            : undefined
        }
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          {extracted.map((path, pathIdx) => (
            <div
              key={`path-${pathIdx}-${path.steps.map((s) => s.label).join(',')}`.slice(0, 80)}
              style={{
                background: 'var(--color-bg-tertiary)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
                border: '1px solid var(--color-border)',
              }}
            >
              {/* ---- Entity → relation chain ---- */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: 'var(--space-1)',
                  marginBottom: path.meta.score != null || path.meta.source != null
                    ? 'var(--space-3)'
                    : undefined,
                }}
              >
                {path.steps.map((step, sIdx) => (
                  <span key={`step-${pathIdx}-${sIdx}-${step.label}`.slice(0, 60)}>
                    {step.isRelation ? (
                      <span
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 0,
                        }}
                      >
                        <RelationArrow />
                        <span
                          style={{
                            fontSize: 'var(--text-xs)',
                            color: 'var(--color-text-tertiary)',
                            fontStyle: 'italic',
                            background: 'var(--color-bg-elevated)',
                            padding: 'var(--space-1) var(--space-2)',
                            borderRadius: 'var(--radius-md)',
                            lineHeight: 1,
                          }}
                        >
                          <RedactedText text={step.label} maxLength={42} />
                        </span>
                        <RelationArrow />
                      </span>
                    ) : (
                      <span
                        className="badge badge-info"
                        style={{
                          fontSize: 'var(--text-sm)',
                          padding: 'var(--space-1) var(--space-3)',
                          fontWeight: 500,
                        }}
                      >
                        <RedactedText text={step.label} maxLength={48} />
                      </span>
                    )}
                  </span>
                ))}
              </div>

              {/* ---- Metadata: source + score ---- */}
              {(path.meta.score != null ||
                path.meta.confidence != null ||
                path.meta.source != null ||
                path.meta.chunk_id != null) && (
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: 'var(--space-2)',
                    alignItems: 'center',
                  }}
                >
                  {path.meta.score != null && (
                    <PathMetaBadge label="Score" value={path.meta.score as number} />
                  )}
                  {path.meta.confidence != null && (
                    <PathMetaBadge
                      label="Confidence"
                      value={path.meta.confidence as number}
                    />
                  )}
                  {(path.meta.source ?? path.meta.chunk_id ?? path.meta.document_id) != null && (
                    <PathMetaBadge
                      label="Source"
                      value={String(
                        path.meta.source ??
                          path.meta.chunk_id ??
                          path.meta.document_id,
                      ).slice(0, 32)}
                    />
                  )}
                </div>
              )}

              {/* ---- Debug: raw JSON ---- */}
              <details style={{ marginTop: 'var(--space-3)' }}>
                <summary
                  style={{
                    cursor: 'pointer',
                    fontSize: 'var(--text-xs)',
                    color: 'var(--color-text-muted)',
                  }}
                >
                  Debug: raw path data
                </summary>
                <pre
                  style={{
                    marginTop: 'var(--space-2)',
                    padding: 'var(--space-3)',
                    background: 'var(--color-bg-secondary)',
                    borderRadius: 'var(--radius-md)',
                    fontSize: 'var(--text-xs)',
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--color-text-secondary)',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-all',
                    maxHeight: 280,
                    overflowY: 'auto',
                  }}
                >
                  {JSON.stringify(graphPaths[pathIdx] ?? path, null, 2)}
                </pre>
              </details>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
