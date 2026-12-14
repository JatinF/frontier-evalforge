import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, OverviewData } from "./api";

type ViewId =
  | "overview"
  | "compare"
  | "heatmap"
  | "datasets"
  | "contamination"
  | "evaluations"
  | "trajectories"
  | "rewards"
  | "training"
  | "responsible_ai"
  | "infrastructure";

const NAV_ITEMS: Array<{ id: ViewId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "compare", label: "Model Comparison" },
  { id: "heatmap", label: "Capability Heatmap" },
  { id: "datasets", label: "Dataset Explorer" },
  { id: "contamination", label: "Contamination Analysis" },
  { id: "evaluations", label: "Evaluation Explorer" },
  { id: "trajectories", label: "Agent Trajectories" },
  { id: "rewards", label: "Reward Analytics" },
  { id: "training", label: "Training Experiments" },
  { id: "responsible_ai", label: "Responsible AI" },
  { id: "infrastructure", label: "Infrastructure" },
];

export function App(): React.ReactElement {
  const [view, setView] = useState<ViewId>("overview");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [compare, setCompare] = useState<Record<string, unknown> | null>(null);
  const [coverage, setCoverage] = useState<Record<string, unknown> | null>(null);
  const [datasets, setDatasets] = useState<Array<Record<string, unknown>>>([]);
  const [findings, setFindings] = useState<Array<Record<string, unknown>>>([]);
  const [results, setResults] = useState<Array<Record<string, unknown>>>([]);
  const [trajectories, setTrajectories] = useState<Array<Record<string, unknown>>>([]);
  const [trainingJobs, setTrainingJobs] = useState<Array<Record<string, unknown>>>([]);
  const [rai, setRai] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [ov, cmp, cov, ds, fnd, evJobs, trJobs, raiSum] = await Promise.all([
          api.getOverview(),
          api.getModelCompare(),
          api.getTaxonomyCoverage(),
          api.getDatasets(),
          api.getContamination(),
          api.getEvalJobs(),
          api.getTrainingJobs(),
          api.getResponsibleAI(),
        ]);
        if (!active) return;
        setOverview(ov);
        setCompare(cmp);
        setCoverage(cov);
        setDatasets(ds);
        setFindings(fnd);
        setTrainingJobs(trJobs);
        setRai(raiSum);
        if (evJobs.length > 0) {
          const [resRows, trajRows] = await Promise.all([
            api.getEvalResults(evJobs[0].id),
            api.getTrajectories(evJobs[0].id),
          ]);
          if (active) {
            setResults(resRows);
            setTrajectories(trajRows);
          }
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to connect to EvalForge API");
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    void load();
    return () => {
      active = false;
    };
  }, []);

  const domainChartData = coverage?.by_domain
    ? Object.entries(coverage.by_domain as Record<string, number>).map(([domain, count]) => ({
        domain,
        count,
      }))
    : [];

  return (
    <div className="layout">
      <aside className="sidebar" aria-label="Primary navigation">
        <div className="brand">FRONTIER EVALFORGE</div>
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`nav-btn ${view === item.id ? "active" : ""}`}
            onClick={() => setView(item.id)}
          >
            {item.label}
          </button>
        ))}
      </aside>

      <main className="main">
        <h1>{NAV_ITEMS.find((i) => i.id === view)?.label}</h1>

        {error && (
          <div className="error-box" role="alert">
            Backend connection notice: {error}
          </div>
        )}

        {loading && <div className="panel">Loading live backend telemetry...</div>}

        {!loading && view === "overview" && overview && (
          <>
            <div className="cards">
              <div className="card">
                <div className="card-label">Registered Models</div>
                <div className="card-value">{overview.counts.models}</div>
              </div>
              <div className="card">
                <div className="card-label">Datasets</div>
                <div className="card-value">{overview.counts.datasets}</div>
              </div>
              <div className="card">
                <div className="card-label">Synthetic Tasks</div>
                <div className="card-value">{overview.counts.tasks}</div>
              </div>
              <div className="card">
                <div className="card-label">Eval Jobs</div>
                <div className="card-value">{overview.counts.evaluation_jobs}</div>
              </div>
              <div className="card">
                <div className="card-label">Avg Pass Rate</div>
                <div className="card-value">
                  {(overview.recent_performance.avg_pass_rate * 100).toFixed(1)}%
                </div>
              </div>
              <div className="card">
                <div className="card-label">Avg Verifiable Reward</div>
                <div className="card-value">
                  {overview.recent_performance.avg_mean_reward.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="panel">
              <h2>Recent Evaluation Runs</h2>
              {overview.recent_jobs.length === 0 ? (
                <p>No evaluation jobs recorded yet. Run `python scripts/run_demo.py` to populate.</p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Job ID</th>
                      <th>Execution Mode</th>
                      <th>Status</th>
                      <th>Tasks</th>
                      <th>Pass Rate</th>
                      <th>Mean Reward</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overview.recent_jobs.map((j) => (
                      <tr key={j.id}>
                        <td>{j.id.slice(0, 8)}</td>
                        <td><span className="badge">{j.execution_mode}</span></td>
                        <td><span className="badge ok">{j.status}</span></td>
                        <td>{j.total_tasks}</td>
                        <td>{(j.pass_rate * 100).toFixed(1)}%</td>
                        <td>{j.mean_reward.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </>
        )}

        {!loading && view === "compare" && (
          <div className="panel">
            <h2>Baseline vs Candidate Comparison</h2>
            {!compare || !compare.comparable ? (
              <p>At least two evaluation jobs are required for comparison.</p>
            ) : (
              <pre>{JSON.stringify(compare, null, 2)}</pre>
            )}
          </div>
        )}

        {!loading && view === "heatmap" && (
          <div className="panel">
            <h2>Taxonomy Domain Distribution</h2>
            {domainChartData.length === 0 ? (
              <p>No taxonomy coverage records yet.</p>
            ) : (
              <div style={{ width: "100%", height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={domainChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#25304d" />
                    <XAxis dataKey="domain" stroke="#93a3c2" />
                    <YAxis stroke="#93a3c2" />
                    <Tooltip />
                    <Bar dataKey="count" fill="#38bdf8" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}

        {!loading && view === "datasets" && (
          <div className="panel">
            <h2>Immutable Versioned Datasets</h2>
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Version</th>
                  <th>Tasks</th>
                  <th>Quality Gate</th>
                  <th>Manifest Hash</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((d) => (
                  <tr key={String(d.id)}>
                    <td>{String(d.name)}</td>
                    <td>{String(d.version)}</td>
                    <td>{String(d.task_count)}</td>
                    <td><span className="badge ok">{String(d.quality_gate_status)}</span></td>
                    <td>{String(d.manifest_hash).slice(0, 12)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {!loading && view === "contamination" && (
          <div className="panel">
            <h2>Contamination &amp; Deduplication Findings ({findings.length})</h2>
            <table>
              <thead>
                <tr>
                  <th>Task ID</th>
                  <th>Matched ID</th>
                  <th>Method</th>
                  <th>Similarity</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {findings.map((f) => (
                  <tr key={String(f.id)}>
                    <td>{String(f.task_id)}</td>
                    <td>{String(f.matched_task_id)}</td>
                    <td><span className="badge">{String(f.detection_method)}</span></td>
                    <td>{Number(f.similarity_score).toFixed(3)}</td>
                    <td><span className="badge err">{String(f.review_status)}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {!loading && view === "evaluations" && (
          <div className="panel">
            <h2>Latest Job Task Outcomes ({results.length})</h2>
            <table>
              <thead>
                <tr>
                  <th>Task</th>
                  <th>Passed</th>
                  <th>Score</th>
                  <th>Reward</th>
                  <th>Worker</th>
                  <th>Failure Category</th>
                </tr>
              </thead>
              <tbody>
                {results.slice(0, 40).map((r) => (
                  <tr key={String(r.id)}>
                    <td>{String(r.task_id)}</td>
                    <td>
                      <span className={`badge ${r.passed ? "ok" : "err"}`}>
                        {r.passed ? "PASS" : "FAIL"}
                      </span>
                    </td>
                    <td>{Number(r.score).toFixed(2)}</td>
                    <td>{Number(r.reward).toFixed(3)}</td>
                    <td>{String(r.worker_id)}</td>
                    <td>{String(r.failure_category ?? "-")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {!loading && view === "trajectories" && (
          <div className="panel">
            <h2>Observable Agent Trajectories ({trajectories.length})</h2>
            <pre>{JSON.stringify(trajectories.slice(0, 5), null, 2)}</pre>
          </div>
        )}

        {!loading && view === "rewards" && (
          <div className="panel">
            <h2>Verifiable Reward Breakdown</h2>
            <pre>{JSON.stringify(results.slice(0, 8).map((r) => ({ task: r.task_id, reward: r.reward, components: r.reward_components })), null, 2)}</pre>
          </div>
        )}

        {!loading && view === "training" && (
          <div className="panel">
            <h2>Post-Training Experiments ({trainingJobs.length})</h2>
            <pre>{JSON.stringify(trainingJobs, null, 2)}</pre>
          </div>
        )}

        {!loading && view === "responsible_ai" && (
          <div className="panel">
            <h2>Responsible AI &amp; Release Gate Summary</h2>
            <pre>{JSON.stringify(rai, null, 2)}</pre>
          </div>
        )}

        {!loading && view === "infrastructure" && overview && (
          <div className="panel">
            <h2>Distributed Worker Telemetry</h2>
            <table>
              <thead>
                <tr>
                  <th>Worker ID</th>
                  <th>Backend</th>
                  <th>Status</th>
                  <th>Completed</th>
                  <th>Failed</th>
                  <th>Avg Latency (ms)</th>
                </tr>
              </thead>
              <tbody>
                {overview.workers.map((w) => (
                  <tr key={w.worker_id}>
                    <td>{w.worker_id}</td>
                    <td>{w.backend}</td>
                    <td><span className="badge ok">{w.status}</span></td>
                    <td>{w.completed_tasks}</td>
                    <td>{w.failed_tasks}</td>
                    <td>{w.avg_latency_ms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </div>
  );
}
export default App;
