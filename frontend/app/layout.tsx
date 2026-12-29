import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Alumnx AI Agent",
  description: "Ask about Alumnx programs or find relevant opportunities.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
