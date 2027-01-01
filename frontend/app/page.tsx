"use client";

import {
  ChangeEvent,
  FormEvent,
  Fragment,
  useEffect,
  useRef,
  useState,
} from "react";
import Script from "next/script";
import {
  clearIdentitySession,
  getGoogleClientId,
  readIdentitySession,
  saveIdentitySession,
  signInWithGoogle,
  type IdentitySession,
} from "../lib/oidc";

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
  attachment?: {
    name: string;
    size: number;
    contentType: string;
  };
};

type ResumeJobCard = {
  title: string;
  company: string;
  overlap: string;
  matchingSkills: string;
  experience: string;
  location: string;
  url: string;
};

type FeedbackRating = "Happy" | "Neutral" | "Not happy";

type FeedbackEvent = {
  id: string;
  conversation_id: string;
  rating: FeedbackRating;
  source: "HUMAN" | "AI_EVALUATED";
  created_at: string | null;
};

type ConversationHistoryPayload = {
  messages?: Message[];
  usage?: ConversationUsage;
  feedback_events?: FeedbackEvent[];
  detail?: string;
};

const feedbackRatings: FeedbackRating[] = ["Happy", "Neutral", "Not happy"];
const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "";
const conversationStorageKey = "alumnx.conversationId";
const docxMimeType =
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

function renderTextWithLinks(content: string, keyPrefix: string) {
  return content.split(/(https:\/\/[^\s]+)/g).map((part, index) => {
    if (!part.startsWith("https://")) return part;
    const urlText = part.replace(/[),.!?]+$/, "");
    const suffix = part.slice(urlText.length);
    try {
      const url = new URL(urlText);
      if (
        url.protocol !== "https:" ||
        !(url.hostname === "alumnx.com" || url.hostname.endsWith(".alumnx.com"))
      ) {
        return part;
      }
      return (
        <span key={`${keyPrefix}-${index}-${urlText}`}>
          <a href={url.href} target="_blank" rel="noopener noreferrer">
            {urlText}
          </a>
          {suffix}
        </span>
      );
    } catch {
      return part;
    }
  });
}

function renderAssistantContent(content: string, sources: string[] = []) {
  const visibleContent = content
    .replace(/\[([^\]\r\n]+)\]/g, (citation, sourceId: string) =>
      sources.includes(sourceId) ? "" : citation,
    )
    .replace(/[ \t]+([.!?,;:])/g, "$1")
    .trim();
  const blocks = visibleContent.split(/\n\s*\n/).filter(Boolean);

  return blocks.map((block, blockIndex) => {
    const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
    const bulletPattern = /^\s*[-*•]\s+/;
    const numberPattern = /^\s*\d+[.)]\s+/;
    const listPattern = lines.every((line) => bulletPattern.test(line))
      ? bulletPattern
      : lines.every((line) => numberPattern.test(line))
        ? numberPattern
        : null;

    if (listPattern) {
      const List = listPattern === bulletPattern ? "ul" : "ol";
      return (
        <List className="assistant-list" key={`block-${blockIndex}`}>
          {lines.map((line, lineIndex) => (
            <li key={`line-${lineIndex}`}>
              {renderTextWithLinks(
                line.replace(listPattern, ""),
                `block-${blockIndex}-line-${lineIndex}`,
              )}
            </li>
          ))}
        </List>
      );
    }

    return (
      <p className="assistant-paragraph" key={`block-${blockIndex}`}>
        {lines.map((line, lineIndex) => (
          <Fragment key={`line-${lineIndex}`}>
            {lineIndex > 0 ? " " : null}
            {renderTextWithLinks(
              line,
              `block-${blockIndex}-line-${lineIndex}`,
            )}
          </Fragment>
        ))}
      </p>
    );
  });
}

function renderResumeRecommendations(content: string) {
  const lines = content.split(/\r?\n/);
  const headingIndex = lines.findIndex((line) =>
    line.startsWith("Top Alumnx Jobs matches"),
  );
  if (headingIndex < 0) return null;

  const cards: ResumeJobCard[] = [];
  let current: ResumeJobCard | null = null;
  for (const line of lines.slice(headingIndex + 1)) {
    const jobHeading = /^\d+\.\s+(.+)$/.exec(line.trim());
    if (jobHeading) {
      if (current) cards.push(current);
      const [title, company = ""] = jobHeading[1].split(/\s+—\s+/, 2);
      current = {
        title,
        company,
        overlap: "",
        matchingSkills: "",
        experience: "",
        location: "",
        url: "",
      };
      continue;
    }
    if (!current) continue;

    const field = /^\s+(Listed-skill overlap|Matching skills|Experience|Location|Apply):\s*(.*)$/.exec(line);
    if (!field) continue;
    const [, label, value] = field;
    if (label === "Listed-skill overlap") current.overlap = value;
    if (label === "Matching skills") current.matchingSkills = value;
    if (label === "Experience") current.experience = value;
    if (label === "Location") current.location = value;
    if (label === "Apply") {
      try {
        const url = new URL(value);
        if (
          url.protocol === "https:" &&
          (url.hostname === "alumnx.com" ||
            url.hostname.endsWith(".alumnx.com"))
        ) {
          current.url = url.href;
        }
      } catch {
        current.url = "";
      }
    }
  }
  if (current) cards.push(current);
  if (cards.length === 0) return null;

  const introduction = lines.slice(0, headingIndex).join("\n");
  return (
    <>
      {introduction && (
        <div className="resume-match-intro">
          {renderAssistantContent(introduction)}
        </div>
      )}
      <p className="resume-match-heading">Top job matches for your profile</p>
      <div className="resume-job-cards">
        {cards.map((job, index) => (
          <article className="resume-job-card" key={`${job.title}-${index}`}>
            <span className="resume-job-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <rect x="3.5" y="7.5" width="17" height="13" rx="2" />
                <path d="M8 7.5V5.75A1.75 1.75 0 0 1 9.75 4h4.5A1.75 1.75 0 0 1 16 5.75V7.5M3.5 12h17M10 12v2h4v-2" />
              </svg>
            </span>
            <div className="resume-job-details">
              <strong>{job.title}</strong>
              <span>
                {job.company || "Alumnx AI Labs"}
                {job.location ? ` · ${job.location}` : ""}
              </span>
              {job.matchingSkills && (
                <small>Matching skills: {job.matchingSkills}</small>
              )}
            </div>
            {job.url ? (
              <a href={job.url} target="_blank" rel="noopener noreferrer">
                View Job <span aria-hidden="true">↗</span>
              </a>
            ) : (
              <span className="resume-job-link-unavailable">Details</span>
            )}
          </article>
        ))}
      </div>
    </>
  );
}

function sourceLabel(sourceId: string, index: number): string {
  const [documentId] = sourceId.split(":");
  const section = /(?:^|:)section-(\d+)(?=:|$)/i.exec(sourceId)?.[1];
  const documentName = documentId
    ? documentId
        .replace(/[-_]/g, " ")
        .replace(/\b\w/g, (character) => character.toUpperCase())
    : `Source ${index + 1}`;
  return section
    ? `${documentName} · Section ${section}`
    : `${documentName} · Knowledge Base`;
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversationUsage, setConversationUsage] =
    useState<ConversationUsage | null>(null);
  const [identity, setIdentity] = useState<IdentitySession | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authConfigured, setAuthConfigured] = useState(false);
  const [question, setQuestion] = useState("");
  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [sending, setSending] = useState(false);
  const [savingFeedback, setSavingFeedback] = useState(false);
  const [feedbackEvents, setFeedbackEvents] = useState<FeedbackEvent[]>([]);
  const [loadingConversation, setLoadingConversation] = useState(true);
  const [error, setError] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, sending]);

  useEffect(() => {
    const controller = new AbortController();
    async function initializeSession() {
      await Promise.resolve();
      if (controller.signal.aborted) return;
      try {
        setAuthConfigured(Boolean(getGoogleClientId()));
        const session = readIdentitySession();
        if (!session) return;
        setIdentity(session);
        const storageKey = `${conversationStorageKey}:${session.subject}`;
        const savedConversationId = window.sessionStorage.getItem(storageKey);
        if (!savedConversationId) return;
        setConversationId(savedConversationId);
        const response = await fetch(
          `${apiBaseUrl}/api/v1/conversations/${encodeURIComponent(savedConversationId)}`,
          {
            signal: controller.signal,
            headers: { Authorization: `Bearer ${session.accessToken}` },
          },
        );
        if (response.status === 401) {
          clearIdentitySession();
          setIdentity(null);
          throw new Error("Your session expired. Sign in again to continue.");
        }
        const payload =
          (await response.json()) as ConversationHistoryPayload;
        if (!response.ok) {
          throw new Error(payload.detail ?? "Conversation history could not be loaded.");
        }
        if (!Array.isArray(payload.messages) || !payload.usage) {
          throw new Error("The agent returned incomplete conversation history.");
        }
        setMessages(payload.messages);
        setConversationUsage(payload.usage);
        setFeedbackEvents(payload.feedback_events ?? []);
      } catch (requestError) {
        if (!controller.signal.aborted) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : "Unable to restore the saved conversation.",
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoadingConversation(false);
          setAuthReady(true);
        }
      }
    }

    void initializeSession();
    return () => controller.abort();
  }, []);

  async function signIn() {
    setError("");
    try {
      const session = await signInWithGoogle();
      saveIdentitySession(session);
      setIdentity(session);
      const savedConversationId = window.sessionStorage.getItem(
        `${conversationStorageKey}:${session.subject}`,
      );
      if (!savedConversationId) return;
      setLoadingConversation(true);
      setConversationId(savedConversationId);
      try {
        const response = await fetch(
          `${apiBaseUrl}/api/v1/conversations/${encodeURIComponent(savedConversationId)}`,
          {
            headers: { Authorization: `Bearer ${session.accessToken}` },
          },
        );
        if (response.status === 401) {
          clearIdentitySession();
          setIdentity(null);
          throw new Error("Your session expired. Sign in again to continue.");
        }
        const payload =
          (await response.json()) as ConversationHistoryPayload;
        if (!response.ok) {
          throw new Error(
            payload.detail ?? "Conversation history could not be loaded.",
          );
        }
        if (!Array.isArray(payload.messages) || !payload.usage) {
          throw new Error("The agent returned incomplete conversation history.");
        }
        setMessages(payload.messages);
        setConversationUsage(payload.usage);
        setFeedbackEvents(payload.feedback_events ?? []);
      } finally {
        setLoadingConversation(false);
      }
    } catch (signInError) {
      setError(
        signInError instanceof Error
          ? signInError.message
          : "Secure sign-in could not be started.",
      );
    }
  }

  async function signOut() {
    clearIdentitySession();
    setIdentity(null);
    setMessages([]);
    setConversationId(null);
    setConversationUsage(null);
    setFeedbackEvents([]);
    setError("");
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = question.trim();
    if (!message || sending || loadingConversation || !identity) return;

    setMessages((current) => [...current, { role: "user", content: message }]);
    setQuestion("");
    setError("");
    setSending(true);

    try {
      const response = await fetch(`${apiBaseUrl}/api/v1/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${identity.accessToken}`,
        },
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
        feedback_event?: FeedbackEvent | null;
        detail?: string;
      };
      if (!response.ok) {
        if (response.status === 401) {
          setIdentity(null);
          clearIdentitySession();
          throw new Error("Your session expired. Sign in again to continue.");
        }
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
      const feedbackEvent = payload.feedback_event;
      if (
        feedbackEvent?.source === "HUMAN" &&
        feedbackEvent.conversation_id === responseConversationId
      ) {
        setFeedbackEvents((current) => [...current, feedbackEvent]);
      }
      try {
        window.sessionStorage.setItem(
          `${conversationStorageKey}:${identity.subject}`,
          responseConversationId,
        );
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

  function chooseResume(event: ChangeEvent<HTMLInputElement>) {
    setResumeFile(event.target.files?.[0] ?? null);
    setError("");
  }

  async function uploadResume() {
    if (!resumeFile || sending || loadingConversation || !identity) return;
    const file = resumeFile;
    const contentType =
      file.type ||
      (file.name.toLowerCase().endsWith(".pdf") ? "application/pdf" : docxMimeType);
    setMessages((current) => [
      ...current,
      {
        role: "user",
        content: "Uploaded a resume for job recommendations.",
        attachment: {
          name: file.name,
          size: file.size,
          contentType,
        },
      },
    ]);
    setError("");
    setSending(true);

    try {
      const endpoint = new URL(
        `${apiBaseUrl}/api/v1/resume/recommendations`,
        window.location.origin,
      );
      if (conversationId) {
        endpoint.searchParams.set("conversation_id", conversationId);
      }
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${identity.accessToken}`,
          "Content-Type": contentType,
          "X-Resume-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
      const payload = (await response.json()) as {
        answer?: string;
        conversation_id?: string;
        conversation_usage?: ConversationUsage | null;
        detail?: string;
      };
      const answer = payload.answer;
      const responseConversationId = payload.conversation_id;
      if (!response.ok) {
        if (response.status === 401) {
          setIdentity(null);
          clearIdentitySession();
          throw new Error("Your session expired. Sign in again to continue.");
        }
        throw new Error(payload.detail ?? "Resume matching could not be completed.");
      }
      if (
        typeof answer !== "string" ||
        !answer.trim() ||
        typeof responseConversationId !== "string"
      ) {
        throw new Error("The agent returned an incomplete resume match.");
      }
      setConversationId(responseConversationId);
      setConversationUsage(payload.conversation_usage ?? null);
      try {
        window.sessionStorage.setItem(
          `${conversationStorageKey}:${identity.subject}`,
          responseConversationId,
        );
      } catch {
        setError(
          "The conversation was saved, but this browser could not remember its ID for the next visit.",
        );
      }
      setMessages((current) => [
        ...current,
        { role: "assistant", content: answer },
      ]);
      setResumeFile(null);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to upload the resume.",
      );
    } finally {
      setSending(false);
    }
  }

  async function submitFeedback(rating: FeedbackRating) {
    if (
      !conversationId ||
      !identity ||
      sending ||
      savingFeedback ||
      loadingConversation
    ) {
      return;
    }
    const humanFeedback = feedbackEvents.filter(
      (event) => event.source === "HUMAN",
    );
    const previousFeedback =
      humanFeedback.length > 0
        ? humanFeedback[humanFeedback.length - 1]
        : null;
    if (previousFeedback?.rating === rating) return;

    setError("");
    setSavingFeedback(true);
    try {
      const response = await fetch(
        `${apiBaseUrl}/api/v1/conversations/${encodeURIComponent(conversationId)}/feedback`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${identity.accessToken}`,
          },
          body: JSON.stringify({ rating }),
        },
      );
      const payload = (await response.json()) as Partial<FeedbackEvent> & {
        detail?: string;
      };
      if (!response.ok) {
        if (response.status === 401) {
          setIdentity(null);
          clearIdentitySession();
          throw new Error("Your session expired. Sign in again to continue.");
        }
        throw new Error(payload.detail ?? "Feedback could not be saved.");
      }
      const eventId = payload.id;
      const eventConversationId = payload.conversation_id;
      const eventRating = payload.rating;
      const eventSource = payload.source;
      const eventCreatedAt = payload.created_at;
      if (
        typeof eventId !== "string" ||
        eventConversationId !== conversationId ||
        eventRating !== rating ||
        eventSource !== "HUMAN" ||
        (typeof eventCreatedAt !== "string" && eventCreatedAt !== null)
      ) {
        throw new Error("The agent returned an incomplete feedback receipt.");
      }
      setFeedbackEvents((current) => [
        ...current,
        {
          id: eventId,
          conversation_id: eventConversationId,
          rating: eventRating,
          source: eventSource,
          created_at: eventCreatedAt,
        },
      ]);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to save feedback.",
      );
    } finally {
      setSavingFeedback(false);
    }
  }

  function startNewConversation() {
    try {
      if (identity) {
        window.sessionStorage.removeItem(
          `${conversationStorageKey}:${identity.subject}`,
        );
      }
    } catch {
      setError("This browser could not clear the saved conversation ID.");
      return;
    }
    setMessages([]);
    setConversationId(null);
    setConversationUsage(null);
    setFeedbackEvents([]);
    setError("");
  }

  const humanFeedback = feedbackEvents.filter(
    (event) => event.source === "HUMAN",
  );
  const latestFeedback =
    humanFeedback.length > 0
      ? humanFeedback[humanFeedback.length - 1]
      : null;

  return (
    <>
    <Script
      src="https://accounts.google.com/gsi/client"
      strategy="afterInteractive"
      onReady={() => setAuthConfigured(Boolean(getGoogleClientId()))}
      onError={() => setError("Google sign-in could not be loaded.")}
    />
    <main className="shell">
      <section className="chat" aria-label="Alumnx assistant chat">
        <header className="header">
          <div className="avatar" aria-hidden="true">A</div>
          <div className="brand-copy">
            <h1>Alumnx AI Labs Assistant</h1>
            <p><span className="online-dot" />Online</p>
          </div>
          {identity && (
            <details className="chat-menu">
              <summary aria-label="Chat options">⋮</summary>
              <div className="chat-menu-items">
                <a href="/analytics">Agent analytics</a>
                <button
                  type="button"
                  onClick={startNewConversation}
                  disabled={sending || loadingConversation}
                >
                  New conversation
                </button>
                <button
                  type="button"
                  onClick={() => void signOut()}
                  disabled={sending}
                >
                  Sign out
                </button>
              </div>
            </details>
          )}
        </header>

        {conversationUsage && (
          <details className="usage-summary">
            <summary>
              Conversation usage
              <span>
                {(
                  conversationUsage.input_tokens +
                  conversationUsage.output_tokens
                ).toLocaleString()}{" "}
                tokens
                {conversationUsage.estimated_cost_usd === null
                  ? " · cost unavailable"
                  : ` · $${conversationUsage.estimated_cost_usd.toFixed(6)}`}
              </span>
            </summary>
            <div className="usage-content">
              <span>
                {conversationUsage.input_tokens.toLocaleString()} input /{" "}
                {conversationUsage.output_tokens.toLocaleString()} output tokens
              </span>
              <ul>
                {conversationUsage.stages.map((stage) => (
                  <li key={`${stage.stage}-${stage.model}`}>
                    {stage.stage}: {stage.requests} request
                    {stage.requests === 1 ? "" : "s"} ·{" "}
                    {stage.input_tokens.toLocaleString()} in /{" "}
                    {stage.output_tokens.toLocaleString()} out · {stage.model}
                  </li>
                ))}
              </ul>
              <span>Embedding calls are not included in these token totals.</span>
            </div>
          </details>
        )}

        <div className="messages" aria-live="polite">
          {identity && messages.length === 0 && (
            <p className="welcome">
              Ask about Alumnx AI Labs, or start by sharing what kind of role
              you are looking for.
            </p>
          )}
          {authReady && !identity && (
            <div className="sign-in-panel">
              <h2>Sign in to continue</h2>
              <p>
                Your conversations are private to your authenticated account.
              </p>
              <button
                className="sign-in"
                type="button"
                onClick={() => void signIn()}
                disabled={!authConfigured}
              >
                Sign in securely
              </button>
              {!authConfigured && (
                <small className="status">
                Configure the Google OAuth client ID to enable sign-in.
                </small>
              )}
            </div>
          )}
          {messages.map((message, index) => (
            <div
              className={`message ${message.role}`}
              key={`${index}-${message.role}`}
            >
              {message.role === "user" &&
              (message.attachment ||
                message.content.startsWith("Uploaded a resume for")) ? (
                <div className="resume-message-card">
                  <span className="resume-file-icon" aria-hidden="true">
                    {!message.attachment
                      ? "FILE"
                      : message.attachment.contentType === "application/pdf" ||
                          message.attachment.name.toLowerCase().endsWith(".pdf")
                        ? "PDF"
                        : "DOC"}
                  </span>
                  <span>
                    <strong>
                      {message.attachment?.name ?? "Resume attached"}
                    </strong>
                    <small>
                      {message.attachment
                        ? `${(message.attachment.size / (1024 * 1024)).toFixed(1)} MB`
                        : "Uploaded securely"}
                    </small>
                  </span>
                </div>
              ) : (
                <div className={`bubble ${message.role}`}>
                  {message.role === "assistant"
                    ? renderResumeRecommendations(message.content) ??
                      renderAssistantContent(message.content, message.sources)
                    : message.content}
                </div>
              )}
              {message.sources && message.sources.length > 0 && (
                <details className="sources">
                  <summary>
                    {message.sources.length} Knowledge Base source
                    {message.sources.length === 1 ? "" : "s"}
                  </summary>
                  <ul>
                    {message.sources.map((source, sourceIndex) => (
                      <li key={source}>
                        {sourceLabel(source, sourceIndex)}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              {message.usage && (
                <details className="usage">
                  <summary>
                    {message.usage.input_tokens.toLocaleString()} in /{" "}
                    {message.usage.output_tokens.toLocaleString()} out
                  </summary>
                  <span>
                    {message.usage.model} · {message.usage.stage}
                    {message.usage.estimated_cost_usd === null
                      ? " · cost unavailable"
                      : ` · $${message.usage.estimated_cost_usd.toFixed(6)}`}
                  </span>
                </details>
              )}
            </div>
          ))}
          {identity && conversationId && messages.length > 0 && (
            <section
              className="feedback-panel"
              aria-label="Conversation feedback"
            >
              <span className="feedback-title">How was this conversation?</span>
              <div className="feedback-options" role="group" aria-label="Rate this conversation">
                {feedbackRatings.map((rating) => (
                  <button
                    className="feedback-option"
                    type="button"
                    key={rating}
                    aria-pressed={latestFeedback?.rating === rating}
                    disabled={sending || savingFeedback || loadingConversation}
                    onClick={() => void submitFeedback(rating)}
                  >
                    {rating}
                  </button>
                ))}
              </div>
              {savingFeedback && (
                <span className="feedback-status" role="status">
                  Saving feedback…
                </span>
              )}
              {latestFeedback && !savingFeedback && (
                <span className="feedback-status" role="status">
                  Saved: {latestFeedback.rating}
                </span>
              )}
            </section>
          )}
          {loadingConversation && <p className="status">Restoring conversation…</p>}
          {sending && (
            <p className="status">
              {resumeFile ? "Analyzing resume and matching jobs…" : "Thinking…"}
            </p>
          )}
          {error && <p className="error" role="alert">{error}</p>}
          <div ref={messagesEndRef} />
        </div>

        {identity && (
          <form className="composer" onSubmit={sendMessage}>
            <div className="composer-main">
              <label className="sr-only" htmlFor="question">Message</label>
              <input
                id="question"
                type="text"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Type a message"
                maxLength={8000}
                disabled={loadingConversation}
              />
              <label className="resume-upload" aria-label="Attach resume">
                <span aria-hidden="true">📎</span>
                <span className="sr-only">Attach resume</span>
                <input
                  type="file"
                  accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                  onChange={chooseResume}
                  disabled={sending || loadingConversation}
                />
              </label>
              <button
                className="send-button"
                type="submit"
                disabled={sending || loadingConversation || !question.trim()}
                aria-label={sending ? "Sending message" : "Send message"}
              >
                {sending ? "…" : "➤"}
              </button>
            </div>
            {resumeFile && (
              <div className="composer-tools">
                <button
                  className="upload-button"
                  type="button"
                  onClick={() => void uploadResume()}
                  disabled={sending || loadingConversation}
                >
                  Find matching jobs
                </button>
              </div>
            )}
          </form>
        )}
        {resumeFile && (
          <p className="resume-file-name" role="status">
            Selected: {resumeFile.name}
          </p>
        )}
        <details className="privacy-note">
          <summary>Privacy &amp; resume safety</summary>
          <p>
            Prompts are sent to the Alumnx FDE Gemini service, where organizers
            may see requests and replies. Resume files are parsed in memory;
            only extracted skills, experience, and qualifications are sent to
            Alumnx Jobs. Use your own or a synthetic resume; never upload
            anyone else’s.
          </p>
        </details>
      </section>
    </main>
    </>
  );
}
