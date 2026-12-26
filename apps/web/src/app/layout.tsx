import type { Metadata } from "next";
import { Be_Vietnam_Pro, Playfair, Spline_Sans_Mono } from "next/font/google";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

const playfair = Playfair({
  subsets: ["latin", "vietnamese"],
  weight: ["600", "700"],
  style: ["normal", "italic"],
  variable: "--font-playfair",
  display: "swap",
});

const beVietnamPro = Be_Vietnam_Pro({
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

const splineSansMono = Spline_Sans_Mono({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "vietmedia. — Evidence Studio",
  description: "Vietnamese multimodal media retrieval and grounded visual QA studio.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi" className={`${playfair.variable} ${beVietnamPro.variable} ${splineSansMono.variable}`}>
      <body className="font-body bg-background text-on-background antialiased">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
