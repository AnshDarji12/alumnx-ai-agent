"use client";

import { FormEvent, useState } from "react";

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: string[];
};

const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = question.trim();
    if (!message || sending) return;

    setMessages((current) => [...current, { role: "user", content: message }]);
    setQuestion("");
    setError("");
    setSending(true);

    try {
      const response = await fetch(`${apiBaseUrl}/api/v1/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          ...(conversationId ? { conversation_id: conversationId } : {}),
        }),
      });

      const payload = (await response.json()) as {
        answer?: string;
        conversation_id?: string;
        sources?: string[];
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(payload.detail ?? "The request could not be completed.");
      }
      const answer = payload.answer;
      const responseConversationId = payload.conversation_id;
      if (
        typeof answer !== "string" ||
        !answer.trim() ||
        typeof responseConversationId !== "string"
      ) {
        throw new Error("The agent returned an incomplete response.");
      }
      setConversationId(responseConversationId);
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: answer,
          sources: payload.sources,
        },
      ]);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to reach the agent.",
      );
    } finally {
      setSending(false);
    }
  }

  return (
    <main className="shell">
      <section className="chat" aria-label="Alumnx assistant chat">
        <header className="header">
          <div className="avatar" aria-hidden="true">A</div>
          <div>
            <h1>Alumnx AI Assistant</h1>
            <p>Programs, opportunities, and answers grounded in the KB</p>
          </div>
        </header>

        <div className="messages" aria-live="polite">
          {messages.length === 0 && (
            <p className="welcome">
              Ask about Alumnx AI Labs, or start by sharing what kind of role
              you are looking for.
            </p>
          )}
          {messages.map((message, index) => (
            <div className={`message ${message.role}`} key={`${index}-${message.role}`}>
              <p className={`bubble ${message.role}`}>{message.content}</p>
              {message.sources && message.sources.length > 0 && (
                <small className="sources">Sources: {message.sources.join(", ")}</small>
              )}
            </div>
          ))}
          {sending && <p className="status">Thinking…</p>}
          {error && <p className="error" role="alert">{error}</p>}
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <label className="sr-only" htmlFor="question">Message</label>
          <input
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Type a message"
            maxLength={8000}
          />
          <button type="submit" disabled={sending || !question.trim()}>
            Send
          </button>
        </form>
        <p className="notice">The starter API will show an error until the agent is configured.</p>
      </section>
    </main>
  );
}
