import type { AnalyzeResponse, PatientsResponse } from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${path}`);
  }
  return res.json() as Promise<T>;
}

export function getPatients() {
  return fetchJson<PatientsResponse>("/api/patients");
}

export function analyzePatient(id: number) {
  return fetchJson<AnalyzeResponse>(`/api/analyze/${id}`);
}

export async function uploadAndAnalyzeScan(
  file: File | null,
  biomarkers: Record<string, number>,
  presetId?: string
): Promise<AnalyzeResponse> {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  }
  if (presetId) {
    formData.append("preset_id", presetId);
    formData.append("preset", presetId);
  }
  formData.append("tabular_json", JSON.stringify(biomarkers));

  const apiKey = process.env.NEXT_PUBLIC_API_KEY || "";
  const headers: Record<string, string> = {};
  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
    headers["X-API-Key"] = apiKey;
  }

  const res = await fetch(`${API_BASE}/api/v2/analyze_scan`, {
    method: "POST",
    headers,
    body: formData,
  });

  if (!res.ok) {
    let errDetail = `Server error (${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson && errJson.detail) {
        errDetail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch {
      // ignore json parse error
    }
    throw new Error(errDetail);
  }

  return res.json() as Promise<AnalyzeResponse>;
}
