import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import App from "./App";

describe("Frontier EvalForge Dashboard", () => {
  it("renders navigation views and handles API responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          counts: {
            models: 2,
            datasets: 1,
            tasks: 60,
            evaluation_jobs: 2,
            contamination_findings: 2,
            training_jobs: 1,
          },
          recent_performance: { avg_pass_rate: 0.78, avg_mean_reward: 0.74 },
          workers: [],
          recent_jobs: [],
        }),
      }))
    );

    render(<App />);
    expect(screen.getByText("FRONTIER EVALFORGE")).toBeTruthy();
    expect(screen.getByText("Model Comparison")).toBeTruthy();
    expect(screen.getByText("Contamination Analysis")).toBeTruthy();
    expect(screen.getByText("Responsible AI")).toBeTruthy();
  });
});
