const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    throw new Error(`API ${res.status} on ${path}`);
  }
  return (await res.json()) as T;
}

export interface OverviewData {
  counts: {
    models: number;
    datasets: number;
    tasks: number;
    evaluation_jobs: number;
    contamination_findings: number;
    training_jobs: number;
  };
  recent_performance: {
    avg_pass_rate: number;
    avg_mean_reward: number;
  };
  workers: WorkerInfo[];
  recent_jobs: EvalJobSummary[];
}

export interface WorkerInfo {
  worker_id: string;
  backend: string;
  status: string;
  completed_tasks: number;
  failed_tasks: number;
  avg_latency_ms: number;
}

export interface EvalJobSummary {
  id: string;
  model_id: string;
  dataset_id: string;
  execution_mode: string;
  status: string;
  pass_rate: number;
  mean_reward: number;
  total_tasks: number;
  mean_latency_ms?: number;
  summary?: Record<string, unknown>;
}

export const api = {
  getOverview: () => fetchJson<OverviewData>("/api/v1/overview"),
  getModels: () => fetchJson<Array<Record<string, unknown>>>("/api/v1/models"),
  getModelCompare: () => fetchJson<Record<string, unknown>>("/api/v1/models/compare"),
  getTaxonomyCoverage: () => fetchJson<Record<string, unknown>>("/api/v1/taxonomy/coverage"),
  getDatasets: () => fetchJson<Array<Record<string, unknown>>>("/api/v1/datasets"),
  getContamination: () => fetchJson<Array<Record<string, unknown>>>("/api/v1/contamination/findings"),
  getEvalJobs: () => fetchJson<EvalJobSummary[]>("/api/v1/evaluations/jobs"),
  getEvalResults: (jobId: string) =>
    fetchJson<Array<Record<string, unknown>>>(`/api/v1/evaluations/jobs/${jobId}/results`),
  getTrajectories: (jobId: string) =>
    fetchJson<Array<Record<string, unknown>>>(`/api/v1/evaluations/jobs/${jobId}/trajectories`),
  getGaps: () => fetchJson<Array<Record<string, unknown>>>("/api/v1/capabilities/gaps"),
  getTrainingJobs: () => fetchJson<Array<Record<string, unknown>>>("/api/v1/training/jobs"),
  getResponsibleAI: () => fetchJson<Record<string, unknown>>("/api/v1/responsible-ai/summary"),
  getWorkers: () => fetchJson<{ workers: WorkerInfo[]; concurrency_limit: number; ray_enabled: boolean }>("/api/v1/infrastructure/workers"),
};
