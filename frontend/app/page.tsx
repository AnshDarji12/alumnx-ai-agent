"use client";

import { FormEvent, useEffect, useState } from "react";

type Usage = {
  model: string;
  stage: string;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number | null;
};

type UsageStage = Usage & {
  requests: number;
};

type ConversationUsage = {
  conversation_id: string;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number | null;
  stages: UsageStage[];
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: string[];
  usage?: Usage | null;
};

const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const conversationStorageKey = "alumnx.conversationId";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversationUsage, setConversationUsage] =
    useState<ConversationUsage | null>(null);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const [loadingConversation, setLoadingConversation] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function restoreConversation() {
      await Promise.resolve();
      if (controller.signal.aborted) return;
      try {
        const savedConversationId = window.localStorage.getItem(
          conversationStorageKey,
        );
        if (!savedConversationId) return;
        setConversationId(savedConversationId);
        const response = await fetch(
          `${apiBaseUrl}/api/v1/conversations/${encodeURIComponent(savedConversationId)}`,
          { signal: controller.signal },
        );
        const payload = (await response.json()) as {
          messages?: Message[];
          usage?: ConversationUsage;
          detail?: string;
        };
        if (!response.ok) {
          throw new Error(payload.detail ?? "Conversation history could not be loaded.");
        }
        if (!Array.isArray(payload.messages) || !payload.usage) {
          throw new Error("The agent returned incomplete conversation history.");
        }
        setMessages(payload.messages);
        setConversationUsage(payload.usage);
      } catch (requestError) {
        if (!controller.signal.aborted) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : "Unable to restore the saved conversation.",
          );
        }
      } finally {
        if (!controller.signal.aborted) setLoadingConversation(false);
      }
    }

    void restoreConversation();
    return () => controller.abort();
  }, []);

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = question.trim();
    if (!message || sending || loadingConversation) return;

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
        usage?: Message["usage"];
        conversation_usage?: ConversationUsage | null;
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
      setConversationUsage(payload.conversation_usage ?? null);
      try {
        window.localStorage.setItem(conversationStorageKey, responseConversationId);
      } catch {
        setError(
          "The conversation was saved, but this browser could not remember its ID for the next visit.",
        );
      }
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: answer,
          sources: payload.sources,
          usage: payload.usage,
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

  function startNewConversation() {
    try {
      window.localStorage.removeItem(conversationStorageKey);
    } catch {
      setError("This browser could not clear the saved conversation ID.");
      return;
    }
    setMessages([]);
    setConversationId(null);
    setConversationUsage(null);
    setError("");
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
          <button
            className="new-conversation"
            type="button"
            onClick={startNewConversation}
            disabled={sending || loadingConversation}
          >
            New conversation
          </button>
        </header>

        {conversationUsage && (
          <section className="usage-summary" aria-label="Conversation usage">
            <strong>Reported conversation usage</strong>
            <span>
              {conversationUsage.input_tokens} input /{" "}
              {conversationUsage.output_tokens} output tokens
              {conversationUsage.estimated_cost_usd === null
                ? " · cost unavailable for some requests"
                : ` · $${conversationUsage.estimated_cost_usd.toFixed(6)}`}
            </span>
            <ul>
              {conversationUsage.stages.map((stage) => (
                <li key={`${stage.stage}-${stage.model}`}>
                  {stage.stage}: {stage.requests} request
                  {stage.requests === 1 ? "" : "s"} · {stage.input_tokens} in /{" "}
                  {stage.output_tokens} out · {stage.model}
                </li>
              ))}
            </ul>
            <span>Embedding calls are not included in these token totals.</span>
          </section>
        )}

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
              {message.usage && (
                <small className="usage">
                  {message.usage.model} · {message.usage.stage} ·{" "}
                  {message.usage.input_tokens} in / {message.usage.output_tokens} out
                  {message.usage.estimated_cost_usd === null
                    ? ""
                    : ` · $${message.usage.estimated_cost_usd.toFixed(6)}`}
                </small>
              )}
            </div>
          ))}
          {loadingConversation && <p className="status">Restoring conversation…</p>}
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
            disabled={loadingConversation}
          />
          <button
            type="submit"
            disabled={sending || loadingConversation || !question.trim()}
          >
            Send
          </button>
        </form>
        <p className="notice" role="note">
          This demo sends prompts to the Alumnx FDE Gemini service. Organizers
          can see requests and replies. Conversation content is stored in the
          configured hosted database; this browser stores only the conversation
          ID to resume it. Use public or synthetic information only. Never enter
          personal, confidential, or secret data.
        </p>
      </section>
    </main>
  );
}
