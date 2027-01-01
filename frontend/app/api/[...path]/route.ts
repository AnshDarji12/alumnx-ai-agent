import { NextRequest } from "next/server";

type RouteContext = {
  params: Promise<{ path: string[] }>;
};

const requestHeaderNames = [
  "accept",
  "authorization",
  "content-type",
  "origin",
  "x-requested-with",
  "x-resume-filename",
] as const;

const responseHeaderNames = [
  "content-type",
  "retry-after",
  "x-request-id",
] as const;

async function forwardRequest(
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  const internalApiUrl = process.env.ALUMNX_API_INTERNAL_URL?.trim();
  if (!internalApiUrl) {
    return Response.json(
      { detail: "The API proxy is not configured." },
      { status: 503 },
    );
  }

  const { path } = await context.params;
  const target = new URL(
    `/api/${path.map((segment) => encodeURIComponent(segment)).join("/")}`,
    internalApiUrl,
  );
  target.search = request.nextUrl.search;

  const headers = new Headers();
  for (const name of requestHeaderNames) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }

  let upstreamResponse: Response;
  try {
    upstreamResponse = await fetch(target, {
      method: request.method,
      headers,
      body:
        request.method === "GET" || request.method === "HEAD"
          ? undefined
          : await request.arrayBuffer(),
      cache: "no-store",
    });
  } catch (error) {
    console.error("API proxy upstream request failed", {
      errorName: error instanceof Error ? error.name : "UnknownError",
    });
    return Response.json(
      { detail: "The API service is unavailable." },
      { status: 502 },
    );
  }

  const responseHeaders = new Headers({ "cache-control": "no-store" });
  for (const name of responseHeaderNames) {
    const value = upstreamResponse.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }

  return new Response(upstreamResponse.body, {
    status: upstreamResponse.status,
    statusText: upstreamResponse.statusText,
    headers: responseHeaders,
  });
}

export const GET = forwardRequest;
export const POST = forwardRequest;
