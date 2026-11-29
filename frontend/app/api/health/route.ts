import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET() {
  const baseUrl = (process.env.MP197_API_BASE_URL || process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

  try {
    const response = await fetch(`${baseUrl}/health`, { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) return NextResponse.json({ status: "unavailable" }, { status: 502 });
    const payload = await response.json();
    return NextResponse.json(payload, { status: 200 });
  } catch {
    return NextResponse.json({ status: "unavailable", detail: "The MP197 API is not reachable." }, { status: 503 });
  }
}
