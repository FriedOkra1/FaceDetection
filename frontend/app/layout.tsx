import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Face Detection App",
  description: "Real-time Face Mesh Tracking",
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

