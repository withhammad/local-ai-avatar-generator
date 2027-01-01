import type { Metadata } from "next";
import { Suspense } from "react";
import { Library } from "@/components/library";

export const metadata: Metadata = { title: "Videos" };

export default function Page() {
  return <Suspense><Library /></Suspense>;
}
