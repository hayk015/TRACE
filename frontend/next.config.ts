import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async headers() {
    return [
      {
        source: "/trace/:path*",
        headers: [{ key: "Cache-Control", value: "public, max-age=0, must-revalidate" }],
      },
    ]
  },
  // All API requests are cleanly handled by frontend/src/app/api/v1/[...path]/route.ts
  // which proxies to the FastAPI backend and provides graceful streaming & demo fallback.
};

export default nextConfig;
