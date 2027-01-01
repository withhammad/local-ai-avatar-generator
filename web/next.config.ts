import type { NextConfig } from "next";

const building = process.env.NODE_ENV === "production";

const config: NextConfig = {
  // The finished app is plain files that the local Python service hands out. Nobody needs Node to run it.
  ...(building
    ? { output: "export" as const }
    : { async rewrites() { return [{ source: "/api/:path*", destination: "http://127.0.0.1:4310/api/:path*" }]; } }),
  images: { unoptimized: true },
  devIndicators: false,
  turbopack: { root: __dirname },
};

export default config;
