import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // All API requests are cleanly handled by frontend/src/app/api/v1/[...path]/route.ts
  // which proxies to the FastAPI backend and provides graceful streaming & demo fallback.
};

export default nextConfig;
