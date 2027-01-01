import type { Metadata } from "next";
import { Computer } from "@/components/computer";

export const metadata: Metadata = { title: "This computer" };

export default function Page() {
  return <Computer />;
}
