import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // In dev, proxy /api/v1/* to the local FastAPI backend so the static SPA
  // served from public/trace/ can use relative API URLs without CORS friction.
  async rewrites() {
    const backendUrl =
      process.env.NEXT_PUBLIC_API_URL?.replace(/\/api\/v1\/?$/, "") ||
      "http://127.0.0.1:8000";
    return [
      {
        source: "/api/v1/:path*",
        destination: `${backendUrl}/api/v1/:path*`,
      },
    ];
  },
};

export default nextConfig;
