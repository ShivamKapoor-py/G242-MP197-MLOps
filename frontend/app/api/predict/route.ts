import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function POST(request: NextRequest) {
  const baseUrl = (process.env.MP197_API_BASE_URL || process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

  try {
    const body = await request.json();
    const response = await fetch(`${baseUrl}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
      signal: AbortSignal.timeout(20000),
    });
    const payload = await response.json().catch(() => ({ detail: "The prediction service returned an unreadable response." }));
    return NextResponse.json(payload, { status: response.status });
  } catch (error) {
    const message = error instanceof Error && error.name === "TimeoutError"
      ? "The prediction service took too long to respond."
      : "The MP197 prediction API is not reachable. Start the FastAPI service and try again.";
    return NextResponse.json({ detail: message }, { status: 503 });
  }
}
