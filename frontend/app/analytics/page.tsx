"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  clearIdentitySession,
  readIdentitySession,
  type IdentitySession,
} from "../../lib/oidc";

type AnalyticsCategory = {
  route: string;
  category: string;
  requests: number;
};

type AnalyticsSentiment = {
  rating: "Happy" | "Neutral" | "Not happy";
  source: "HUMAN" | "AI_EVALUATED";
  count: number;
};

type RetrievalSourceFeedback = {
  source_id: string;
  happy_count: number;
  neutral_count: number;
  not_happy_count: number;
  total_count: number;
};

type RetrievalFeedbackSummary = {
  attributed_events: number;
  unattributed_events: number;
  sources: RetrievalSourceFeedback[];
};

type AnalyticsDailySummary = {
  day: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number | null;
};

type AnalyticsConversation = {
  conversation_id: string;
  first_seen_at: string;
  last_seen_at: string;
  requests: number;
  categories: string[];
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number | null;
  latest_sentiment: AnalyticsSentiment["rating"] | null;
  latest_sentiment_source: AnalyticsSentiment["source"] | null;
};

type AnalyticsDashboard = {
  days: number;
  generated_at: string;
  total_conversations: number;
  total_requests: number;
  total_feedback: number;
  human_feedback_count: number;
  ai_evaluated_count: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number | null;
  unpriced_usage_events: number;
  categories: AnalyticsCategory[];
  sentiment_distribution: AnalyticsSentiment[];
  retrieval_feedback?: RetrievalFeedbackSummary;
  daily: AnalyticsDailySummary[];
  conversations: AnalyticsConversation[];
};

const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "";
const periodOptions = [7, 30, 90];
const ratings: AnalyticsSentiment["rating"][] = [
  "Happy",
  "Neutral",
  "Not happy",
];

function formatCost(value: number | null): string {
  if (value === null) return "Not yet priced";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: value < 0.01 ? 6 : 2,
    maximumFractionDigits: 8,
  }).format(value);
}

function categoryLabel(item: AnalyticsCategory): string {
  if (item.route === "knowledge_base") {
    return item.category.replaceAll("_", " ");
  }
  if (item.route === "job_search") return "Job search";
  if (item.route === "resume") return "Resume matching";
  if (item.route === "greeting") return "Greetings";
  return item.category.replaceAll("_", " ");
}

function sourceLabel(source: AnalyticsSentiment["source"]): string {
  return source === "HUMAN" ? "Human provided" : "AI evaluated";
}

function DailyInteractionsChart({
  daily,
}: {
  daily: AnalyticsDailySummary[];
}) {
  if (daily.length === 0) {
    return <p className="analytics-empty">No activity for this period.</p>;
  }

  const width = 760;
  const height = 250;
  const left = 42;
  const right = 42;
  const top = 20;
  const bottom = 34;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const maximumTokens = Math.max(
    1,
    ...daily.map((item) => item.input_tokens + item.output_tokens),
  );
  const maximumCost = Math.max(
    0.01,
    ...daily.map((item) => item.estimated_cost_usd ?? 0),
  );
  const barWidth = Math.min(18, Math.max(4, plotWidth / daily.length / 2));
  const points = daily.map((item, index) => ({
    item,
    x: left + (daily.length === 1 ? plotWidth / 2 : (index / (daily.length - 1)) * plotWidth),
    y:
      top +
      plotHeight -
      ((item.input_tokens + item.output_tokens) / maximumTokens) * plotHeight,
  }));
  const line = points.map((point) => `${point.x},${point.y}`).join(" ");
  const labelIndexes = new Set(
    [0, 0.25, 0.5, 0.75, 1].map((fraction) =>
      Math.round((daily.length - 1) * fraction),
    ),
  );

  return (
    <div className="activity-chart">
      <div className="chart-summary">
        <span>Tokens (in millions) · estimated cost (USD)</span>
        <strong>{daily.length} days</strong>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Daily token usage and estimated cost for the last ${daily.length} days`}
      >
        <defs>
          <linearGradient id="cost-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#b48af8" stopOpacity="0.75" />
            <stop offset="100%" stopColor="#b48af8" stopOpacity="0.18" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3].map((tick) => {
          const y = top + (plotHeight / 3) * tick;
          const tokenValue = (maximumTokens * (1 - tick / 3)) / 1_000_000;
          const costValue = maximumCost * (1 - tick / 3);
          return (
            <g className="chart-gridline" key={tick}>
              <line x1={left} x2={width - right} y1={y} y2={y} />
              <text x={left - 10} y={y + 4} textAnchor="end">
                {tokenValue.toFixed(1)}
              </text>
              <text x={width - right + 8} y={y + 4} textAnchor="start">
                {costValue.toFixed(1)}
              </text>
            </g>
          );
        })}
        {points.map(({ item, x }) => {
          const barHeight =
            ((item.estimated_cost_usd ?? 0) / maximumCost) * plotHeight;
          return (
            <rect
              className="cost-bar"
              key={`cost-${item.day}`}
              x={x - barWidth / 2}
              y={top + plotHeight - barHeight}
              width={barWidth}
              height={barHeight}
              rx="3"
            >
              <title>
                {new Date(`${item.day}T12:00:00`).toLocaleDateString()}:{" "}
                {item.estimated_cost_usd === null
                  ? "cost unavailable"
                  : formatCost(item.estimated_cost_usd)}
              </title>
            </rect>
          );
        })}
        <polyline className="activity-line" points={line} />
        {points.map(({ item, x, y }) => (
          <circle className="activity-point" key={`tokens-${item.day}`} cx={x} cy={y} r="3.5">
            <title>
              {new Date(`${item.day}T12:00:00`).toLocaleDateString()}:{" "}
              {(
                (item.input_tokens + item.output_tokens) /
                1_000_000
              ).toFixed(2)}{" "}
              million tokens
            </title>
          </circle>
        ))}
        {points.map(({ item, x }, index) =>
          labelIndexes.has(index) ? (
            <text
              className="chart-x-label"
              key={`label-${item.day}`}
              x={x}
              y={height - 10}
              textAnchor="middle"
            >
              {new Date(`${item.day}T12:00:00`).toLocaleDateString(undefined, {
                month: "short",
                day: "numeric",
              })}
            </text>
          ) : null,
        )}
      </svg>
    </div>
  );
}

function SentimentChart({ dashboard }: { dashboard: AnalyticsDashboard }) {
  const values = ratings.map((rating) => ({
    rating,
    count: dashboard.sentiment_distribution
      .filter((item) => item.rating === rating)
      .reduce((sum, item) => sum + item.count, 0),
  }));
  const total = values.reduce((sum, item) => sum + item.count, 0);
  const colors = ["#19a64a", "#f0c400", "#f04444"];
  const radius = 48;
  const circumference = 2 * Math.PI * radius;
  let accumulated = 0;

  return (
    <div className="sentiment-overview">
      <svg
        className="sentiment-donut"
        viewBox="0 0 132 132"
        role="img"
        aria-label={`Sentiment distribution across ${total} feedback responses`}
      >
        <circle className="sentiment-donut-track" cx="66" cy="66" r={radius} />
        {total > 0 &&
          values.map(({ rating, count }, index) => {
            const segment = (count / total) * circumference;
            const offset = accumulated;
            accumulated += segment;
            return (
              <circle
                className="sentiment-donut-segment"
                key={rating}
                cx="66"
                cy="66"
                r={radius}
                stroke={colors[index]}
                strokeDasharray={`${segment} ${circumference - segment}`}
                strokeDashoffset={-offset}
              />
            );
          })}
        <text className="sentiment-donut-total" x="66" y="63" textAnchor="middle">
          {total.toLocaleString()}
        </text>
        <text className="sentiment-donut-caption" x="66" y="79" textAnchor="middle">
          Responses
        </text>
      </svg>
      <div className="sentiment-legend">
        {values.map(({ rating, count }, index) => (
          <div className="sentiment-legend-row" key={rating}>
            <span><i style={{ backgroundColor: colors[index] }} />{rating}</span>
            <strong>{total ? Math.round((count / total) * 100) : 0}%</strong>
          </div>
        ))}
        <p>Human and AI feedback combined</p>
      </div>
    </div>
  );
}

function FeedbackSourceChart({ dashboard }: { dashboard: AnalyticsDashboard }) {
  const sources = [
    { label: "Human provided", count: dashboard.human_feedback_count },
    { label: "AI evaluated", count: dashboard.ai_evaluated_count },
  ];
  const total = sources.reduce((sum, item) => sum + item.count, 0);

  return (
    <div className="feedback-source-chart">
      {sources.map(({ label, count }) => (
        <div className="feedback-source-row" key={label}>
          <div className="feedback-source-heading">
            <span>{label}</span>
            <strong>{total ? Math.round((count / total) * 100) : 0}%</strong>
          </div>
          <div
            className="feedback-source-track"
            role="img"
            aria-label={`${label}: ${count} of ${total} feedback events`}
          >
            <span style={{ width: `${total ? (count / total) * 100 : 0}%` }} />
          </div>
        </div>
      ))}
      <p>{total.toLocaleString()} feedback events</p>
    </div>
  );
}

export default function AnalyticsPage() {
  const [identity, setIdentity] = useState<IdentitySession | null>(null);
  const [dashboard, setDashboard] = useState<AnalyticsDashboard | null>(null);
  const [days, setDays] = useState(30);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function loadDashboard() {
      await Promise.resolve();
      if (controller.signal.aborted) return;
      const session = readIdentitySession();
      setIdentity(session);
      if (!session) {
        setLoading(false);
        return;
      }
      setLoading(true);
      setError("");
      try {
        const response = await fetch(
          `${apiBaseUrl}/api/v1/admin/analytics?days=${days}`,
          {
            signal: controller.signal,
            headers: { Authorization: `Bearer ${session.accessToken}` },
          },
        );
        const payload = (await response.json()) as
          | AnalyticsDashboard
          | { detail?: string };
        if (response.status === 401) {
          clearIdentitySession();
          setIdentity(null);
          throw new Error("Your session expired. Return to chat and sign in again.");
        }
        if (!response.ok) {
          throw new Error(
            "detail" in payload
              ? payload.detail ?? "Analytics could not be loaded."
              : "Analytics could not be loaded.",
          );
        }
        if (!("categories" in payload) || !Array.isArray(payload.categories)) {
          throw new Error("The analytics service returned incomplete data.");
        }
        setDashboard(payload);
      } catch (requestError) {
        if (!controller.signal.aborted) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : "Analytics could not be loaded.",
          );
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }

    void loadDashboard();
    return () => controller.abort();
  }, [days]);

  const maxCategory = Math.max(
    1,
    ...(dashboard?.categories.map((item) => item.requests) ?? []),
  );
  const retrievalFeedback = dashboard?.retrieval_feedback;
  return (
    <main className="analytics-shell">
      <header className="analytics-header">
        <div className="analytics-brand">
          <div className="analytics-mark" aria-hidden="true">A</div>
          <div className="analytics-brand-divider" aria-hidden="true" />
          <div className="analytics-heading-copy">
            <h1>Agent Analytics Dashboard</h1>
            <p>User interactions, feedback, sentiment, token usage, and estimated cost</p>
          </div>
        </div>
        <nav className="analytics-nav" aria-label="Main navigation">
          <Link href="/">Back to chat</Link>
          <label className="analytics-period">
            <span aria-hidden="true">▦</span>
            <span className="sr-only">Analytics time period</span>
            <select
              value={days}
              onChange={(event) => setDays(Number(event.target.value))}
              disabled={loading}
            >
              {periodOptions.map((option) => (
                <option key={option} value={option}>
                  Last {option} days
                </option>
              ))}
            </select>
          </label>
        </nav>
      </header>

      <div className="analytics-content">
        {!identity && (
          <section className="analytics-message">
            <h2>Sign in to view analytics</h2>
            <p>Sign in from the chat app, then return here.</p>
            <Link href="/">Go to chat</Link>
          </section>
        )}

        {identity && error && (
          <section className="analytics-message analytics-error" role="alert">
            <h2>Dashboard unavailable</h2>
            <p>{error}</p>
            <p>
              Access is restricted to configured analytics administrators.
            </p>
          </section>
        )}

        {identity && loading && (
          <p className="analytics-loading" role="status">
            Loading privacy-safe aggregates…
          </p>
        )}

        {identity && dashboard && !error && !loading && (
          <>
            <section className="analytics-metrics" aria-label="Key metrics">
              <article className="analytics-metric">
                <span className="analytics-metric-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24"><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5 8 8 0 0 1-3.6-.85L4 20l1.2-4.1A7.45 7.45 0 0 1 5 12a7.5 7.5 0 1 1 15 0Z" /></svg>
                </span>
                <div><span>Total Conversations</span><strong>{dashboard.total_conversations.toLocaleString()}</strong></div>
                <small>Selected period</small>
              </article>
              <article className="analytics-metric">
                <span className="analytics-metric-icon analytics-icon-queries" aria-hidden="true">
                  <svg viewBox="0 0 24 24"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h10A2.5 2.5 0 0 1 19 5.5v7a2.5 2.5 0 0 1-2.5 2.5H11l-4.5 4v-4.2A2.5 2.5 0 0 1 4 12.5Z" /><path d="M9 8h5M9 11h3" /></svg>
                </span>
                <div><span>Total Queries</span><strong>{dashboard.total_requests.toLocaleString()}</strong></div>
                <small>Categorized requests</small>
              </article>
              <article className="analytics-metric">
                <span className="analytics-metric-icon analytics-icon-tokens" aria-hidden="true">
                  <svg viewBox="0 0 24 24"><path d="m12 2 9 5-9 5-9-5 9-5ZM3 12l9 5 9-5M3 17l9 5 9-5" /></svg>
                </span>
                <div><span>Total Tokens</span><strong>{(dashboard.input_tokens + dashboard.output_tokens).toLocaleString()}</strong></div>
                <small>
                  {dashboard.input_tokens.toLocaleString()} in · {dashboard.output_tokens.toLocaleString()} out
                </small>
              </article>
              <article className="analytics-metric">
                <span className="analytics-metric-icon analytics-icon-cost" aria-hidden="true">$</span>
                <div><span>Estimated Cost</span><strong>{formatCost(dashboard.estimated_cost_usd)}</strong></div>
                <small>
                  {dashboard.unpriced_usage_events
                    ? `${dashboard.unpriced_usage_events} unpriced model calls`
                    : "estimated at configured rates"}
                </small>
              </article>
            </section>

            <section className="analytics-grid">
              <article className="analytics-panel analytics-category-panel">
                <div className="analytics-panel-heading">
                  <h2>Question Types</h2>
                  <span>{dashboard.total_requests.toLocaleString()} queries</span>
                </div>
                {dashboard.categories.length === 0 ? (
                  <p className="analytics-empty">No categorized requests yet.</p>
                ) : (
                  <ul className="analytics-bars">
                    {dashboard.categories.map((item) => (
                      <li key={`${item.route}-${item.category}`}>
                        <div className="analytics-bar-label">
                          <span>{categoryLabel(item)}</span>
                          <strong>
                            {dashboard.total_requests
                              ? Math.round(
                                  (item.requests / dashboard.total_requests) * 100,
                                )
                              : 0}%
                          </strong>
                        </div>
                        <div className="analytics-bar-track">
                          <span
                            style={{
                              width: `${(item.requests / maxCategory) * 100}%`,
                            }}
                          />
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </article>

              <article className="analytics-panel analytics-sentiment-panel">
                <div className="analytics-panel-heading">
                  <h2>Sentiment Distribution</h2>
                </div>
                <SentimentChart dashboard={dashboard} />
              </article>

              <article className="analytics-panel analytics-feedback-panel">
                <div className="analytics-panel-heading">
                  <h2>Feedback Source</h2>
                </div>
                <FeedbackSourceChart dashboard={dashboard} />
              </article>
            </section>

            <section className="analytics-bottom-grid">
              <article className="analytics-panel analytics-daily-panel">
                <div className="analytics-panel-heading">
                  <h2>Token Usage &amp; Cost Trend</h2>
                  <span>Last {dashboard.days} days</span>
                </div>
                <DailyInteractionsChart daily={dashboard.daily} />
                <p className="analytics-legend">
                  Tokens include model input and output. Cost uses configured
                  model rates and is an estimate, not a billed charge.
                </p>
                {dashboard.unpriced_usage_events > 0 && (
                  <p className="analytics-pricing-warning">
                    {dashboard.unpriced_usage_events} usage event
                    {dashboard.unpriced_usage_events === 1 ? "" : "s"} could
                    not be priced for the configured model and rates.
                  </p>
                )}
                <div className="trend-legend">
                  <span><i className="trend-token-key" /> Tokens (in millions)</span>
                  <span><i className="trend-cost-key" /> Estimated Cost (USD)</span>
                </div>
              </article>

              <article className="analytics-panel analytics-conversations">
                <div className="analytics-panel-heading">
                  <h2>Recent Conversations</h2>
                  <span>Latest {dashboard.conversations.length}</span>
                </div>
                {dashboard.conversations.length === 0 ? (
                  <p className="analytics-empty">No conversations in this period.</p>
                ) : (
                  <div className="analytics-table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Conversation category</th>
                          <th>Feedback</th>
                          <th>Source</th>
                          <th>Tokens (in / out)</th>
                          <th>Cost</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dashboard.conversations.map((conversation, index) => (
                          <tr key={conversation.conversation_id}>
                            <td>{index + 1}</td>
                            <td>
                              <span className="recent-conversation-title">
                                {conversation.categories
                                  .map((category) =>
                                    category.replaceAll("_", " "),
                                  )
                                  .join(", ") || "Agent conversation"}
                              </span>
                              <small className="recent-conversation-id">
                                ID …{conversation.conversation_id.slice(-8)}
                              </small>
                            </td>
                            <td>
                              {conversation.latest_sentiment ? (
                                <span
                                  className={`sentiment-badge ${conversation.latest_sentiment === "Happy" ? "human" : "ai"}`}
                                >
                                  {conversation.latest_sentiment}
                                </span>
                              ) : (
                                "Not rated"
                              )}
                            </td>
                            <td>
                              {conversation.latest_sentiment_source
                                ? sourceLabel(conversation.latest_sentiment_source)
                                : "—"}
                            </td>
                            <td>
                              {conversation.input_tokens.toLocaleString()} /{" "}
                              {conversation.output_tokens.toLocaleString()}
                            </td>
                            <td>{formatCost(conversation.estimated_cost_usd)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <p className="analytics-privacy-note">
                  Conversation IDs and metadata only; message content and resume
                  data are not shown.
                </p>
              </article>
            </section>

            <section className="analytics-panel analytics-retrieval-review">
              <div className="analytics-panel-heading">
                <div>
                  <p className="analytics-eyebrow">RETRIEVAL QUALITY LOOP</p>
                  <h2>Knowledge sources to review</h2>
                </div>
                <span>
                  {retrievalFeedback?.attributed_events ?? 0} linked ·{" "}
                  {retrievalFeedback?.unattributed_events ?? 0} without sources
                </span>
              </div>
              <p className="analytics-legend">
                Human ratings are associated with the source IDs cited by the
                latest assistant reply. This review signal contains no message
                text. Check low-rated sources against the Knowledge Base,
                revise the source document, re-index a new version, then verify
                representative questions before changing the active version.
                Changes are not published automatically.
              </p>
              {!retrievalFeedback || retrievalFeedback.sources.length === 0 ? (
                <p className="analytics-empty">
                  {retrievalFeedback
                    ? "No source-linked human ratings for this period yet."
                    : "Source-linked feedback will appear after the API is updated."}
                </p>
              ) : (
                <div className="analytics-table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Knowledge source ID</th>
                        <th>Happy</th>
                        <th>Neutral</th>
                        <th>Not happy</th>
                        <th>Not-happy rate</th>
                        <th>Ratings</th>
                      </tr>
                    </thead>
                    <tbody>
                      {retrievalFeedback.sources.map((source) => (
                        <tr key={source.source_id}>
                          <td>
                            <span className="conversation-id">
                              {source.source_id}
                            </span>
                          </td>
                          <td>{source.happy_count}</td>
                          <td>{source.neutral_count}</td>
                          <td>{source.not_happy_count}</td>
                          <td>
                            {Math.round(
                              (source.not_happy_count / source.total_count) *
                                100,
                            )}
                            %
                          </td>
                          <td>{source.total_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </main>
  );
}
