"use client";

import { useState } from "react";
import CloudLedgeHero from "@/components/ui/cloud-ledge-hero";

type LocalizedLine = {
  line: number;
  text: string;
  signals: string[];
};

type ChangedFile = {
  path: string;
  added_lines: number;
  removed_lines: number;
  defect_likelihood: number | null;
  band: string;
  localized_lines: LocalizedLine[];
};

type Analysis = {
  model: string;
  label_semantics: string;
  warning: string;
  training_metrics: Record<string, number>;
  summary: {
    files_changed: number;
    additions: number;
    deletions: number;
  };
  changed_files: ChangedFile[];
  recommendations: string[];
  history_id: number | null;
};

const sampleDiff = `diff --git a/src/auth/session.c b/src/auth/session.c
index 5ca12..7b9df 100644
--- a/src/auth/session.c
+++ b/src/auth/session.c
@@ -3,4 +3,7 @@
 int create_session(const char *token) {
-    return db_query("SELECT id FROM sessions WHERE token = %s", token);
+    if (token == NULL) return -1;
+    const char *query = "SELECT id FROM sessions WHERE token = ?";
+    return db_query(query, token);
 }`;

const apiBase =
  process.env.NEXT_PUBLIC_API_URL ??
  (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");

export default function Home() {
  const [diff, setDiff] = useState("");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function analyze() {
    setError("");
    setAnalysis(null);
    setLoading(true);
    try {
      if (!apiBase) {
        throw new Error("Set NEXT_PUBLIC_API_URL to the deployed backend URL.");
      }
      const response = await fetch(`${apiBase}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ diff }),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body.detail ?? `Analysis failed (${response.status})`);
      }
      setAnalysis(body as Analysis);
    } catch (reason) {
      setError(
        reason instanceof TypeError
          ? `Could not reach ${apiBase}. Start the FastAPI service and confirm its URL.`
          : reason instanceof Error
            ? reason.message
            : "The analysis request failed.",
      );
    } finally {
      setLoading(false);
    }
  }

  const scoredFiles = analysis?.changed_files.filter(
    (file) => file.defect_likelihood !== null,
  ) ?? [];
  const meanScore = scoredFiles.length
    ? Math.round(
        (scoredFiles.reduce(
          (sum, file) => sum + (file.defect_likelihood ?? 0),
          0,
        ) /
          scoredFiles.length) *
          100,
      )
    : null;

  return (
    <main>
      <CloudLedgeHero />
      <section className="analysis-shell" id="analysis">
        <div className="analysis-intro">
          <p className="eyebrow">Change review workspace</p>
          <h2>Analyze a change</h2>
          <p>Paste a unified diff to explore its code signals.</p>
        </div>
        <div className="grid">
        <section className="card editor">
          <div className="card-heading">
            <div>
              <h2>Pull request diff</h2>
              <p>Paste a unified Git diff</p>
            </div>
            <button className="link-button" onClick={() => setDiff(sampleDiff)} type="button">
              Load sample
            </button>
          </div>
          <label htmlFor="diff">Diff content</label>
          <textarea
            id="diff"
            value={diff}
            onChange={(event) => setDiff(event.target.value)}
            placeholder="Paste diff headers and + / - change lines..."
            spellCheck={false}
          />
          <div className="editor-actions">
            <span>{apiBase ? `Sent only to ${apiBase}` : "Backend URL not configured"}</span>
            <button className="primary" disabled={loading || !diff.trim()} onClick={analyze} type="button">
              {loading ? "Analyzing…" : "Analyze with model"}
            </button>
          </div>
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        <section className="card results" aria-live="polite">
          <div className="card-heading">
            <div>
              <h2>Analysis overview</h2>
              <p>{analysis ? analysis.model : "Waiting for analysis"}</p>
            </div>
          </div>
          {!analysis ? (
            <div className="empty">
              Start the FastAPI service and train or load its CodeBERT model to
              analyze a diff.
            </div>
          ) : (
            <>
              <div className="score-row">
                <div className="score">
                  {meanScore === null ? "—" : meanScore}
                  {meanScore !== null && <small>/100</small>}
                </div>
                <div>
                  <strong>Mean added-snippet output</strong>
                  <p>Function-defect label only; not PR regression probability</p>
                </div>
              </div>
              <div className="stats">
                <div><strong>{analysis.summary.files_changed}</strong><span>FILES</span></div>
                <div><strong>+{analysis.summary.additions} / −{analysis.summary.deletions}</strong><span>ADDED / REMOVED</span></div>
                <div><strong>{scoredFiles.length}</strong><span>SNIPPETS SCORED</span></div>
              </div>
              <section className="result-section">
                <h3>Held-out test metrics</h3>
                <div className="stats model-metrics">
                  {Object.entries(analysis.training_metrics).map(([name, value]) => (
                    <div key={name}><strong>{(value * 100).toFixed(1)}%</strong><span>{name.replaceAll("_", " ").toUpperCase()}</span></div>
                  ))}
                </div>
              </section>
              <section className="result-section">
                <h3>Changed files</h3>
                <div className="file-list">
                  {analysis.changed_files.map((file) => (
                    <article className="file-row" key={file.path}>
                      <div>
                        <strong>{file.path}</strong>
                        <p>
                          +{file.added_lines} / −{file.removed_lines} lines ·{" "}
                          {file.defect_likelihood === null
                            ? "no added code to score"
                            : `${(file.defect_likelihood * 100).toFixed(1)}% function-defect output`}
                        </p>
                        {file.localized_lines.map((line) => (
                          <p className="localized" key={`${file.path}:${line.line}`}>
                            L{line.line}: {line.text} — {line.signals.join(", ")}
                          </p>
                        ))}
                      </div>
                      <span className={`band ${file.band}`}>{file.band}</span>
                    </article>
                  ))}
                </div>
              </section>
              <section className="result-section">
                <h3>Review suggestions</h3>
                <ul>
                  {analysis.recommendations.map((recommendation) => (
                    <li key={recommendation}>{recommendation}</li>
                  ))}
                </ul>
              </section>
              <p className="warning">{analysis.warning}</p>
              {analysis.history_id !== null && (
                <p className="history">Saved analysis #{analysis.history_id}</p>
              )}
            </>
          )}
        </section>
        </div>
      </section>
    </main>
  );
}
