import type { Metadata, Viewport } from "next";
import { GeistPixelSquare } from "geist/font/pixel";
import { GeistSans } from "geist/font/sans";
import { Shell } from "@/components/shell";
import { LiveProvider } from "@/lib/live";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Second Take", template: "%s · Second Take" },
  description: "Train an avatar of yourself on your own computer, type a script, get a talking video.",
};
export const viewport: Viewport = {
  themeColor: [{ media: "(prefers-color-scheme: light)", color: "#eff0f2" }, { media: "(prefers-color-scheme: dark)", color: "#17181b" }],
};

const early = `try{var t=localStorage.getItem("theme");if(t==="dark"||((!t||t==="system")&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistPixelSquare.variable}`} suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: early }} /></head>
      <body className="font-sans"><LiveProvider><Shell>{children}</Shell></LiveProvider></body>
    </html>
  );
}
