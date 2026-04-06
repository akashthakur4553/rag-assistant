"use client";

import ChatInterface from "@/components/ChatInterface";

export default function Home() {
  return (
    <main
      style={{
        maxWidth: 720,
        margin: "0 auto",
        padding: "40px 20px",
        minHeight: "100vh",
        display: "flex",
        flexDirection: "column",
      }}
    >
      <header style={{ marginBottom: 32 }}>
        <h1
          style={{
            fontSize: 22,
            fontWeight: 600,
            letterSpacing: "-0.02em",
            color: "var(--text)",
          }}
        >
          Knowledge Assistant
        </h1>
        <p
          style={{
            fontSize: 14,
            color: "var(--text-muted)",
            marginTop: 4,
          }}
        >
          Ask questions about your ingested documents. Answers are generated
          locally — nothing leaves your machine.
        </p>
      </header>

      <ChatInterface />
    </main>
  );
}
