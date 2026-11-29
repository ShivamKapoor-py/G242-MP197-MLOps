import type { PredictionInput, PredictionResponse } from "./project-data";

export async function checkApiHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const response = await fetch("/api/health", { cache: "no-store", signal });
    if (!response.ok) return false;
    const body = await response.json();
    return body.status === "ok";
  } catch {
    return false;
  }
}

export async function predictCrowd(input: PredictionInput): Promise<PredictionResponse> {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = "The prediction service could not process this request.";
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Keep the generic error message if the response is not JSON.
    }
    throw new Error(detail);
  }

  return response.json() as Promise<PredictionResponse>;
}
