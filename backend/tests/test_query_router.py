import pytest

from alumnx_agent.agents.query_router import QueryDecision, QueryRouter


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Good morning!", QueryDecision("greeting", "greeting")),
        (
            "What programs does Alumnx offer?",
            QueryDecision("knowledge_base", "programs"),
        ),
        ("Please analyze my resume.", QueryDecision("resume", "resume")),
        (
            "Find AI engineer jobs based on my resume.",
            QueryDecision("job_search", "resume"),
        ),
        (
            "Find jobs and tell me about the next cohort.",
            QueryDecision("knowledge_base", "cohorts"),
        ),
        (
            "Analyze my resume and tell me about Alumnx programs.",
            QueryDecision("knowledge_base", "programs"),
        ),
        ("Feedback: not happy", QueryDecision("feedback", "feedback")),
        (
            "Hi, what cohorts are available?",
            QueryDecision("knowledge_base", "cohorts"),
        ),
        (
            "I am not happy with the course. What cohorts are next?",
            QueryDecision("knowledge_base", "cohorts"),
        ),
        (
            "How do I resume my course after a break?",
            QueryDecision("knowledge_base", "programs"),
        ),
        ("Can you help me?", QueryDecision("knowledge_base", "general")),
    ],
)
def test_query_router_classifies_intent_conservatively(
    message: str,
    expected: QueryDecision,
) -> None:
    assert QueryRouter().route(message) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("hii", QueryDecision("greeting", "greeting")),
        ("Hiii!!!", QueryDecision("greeting", "greeting")),
        ("Heyyy there!", QueryDecision("greeting", "greeting")),
        ("Helloooo", QueryDecision("greeting", "greeting")),
        (
            "Hiii! What programs are available?",
            QueryDecision("knowledge_base", "programs"),
        ),
    ],
)
def test_query_router_handles_conversational_greeting_scenarios(
    message: str,
    expected: QueryDecision,
) -> None:
    assert QueryRouter().route(message) == expected


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("Tell me about founder Vijender.", "founders"),
        ("What are the cohort success stories?", "success_stories"),
        ("What job opportunities are described?", "jobs"),
    ],
)
def test_query_router_assigns_knowledge_analytics_category(
    message: str,
    expected_category: str,
) -> None:
    decision = QueryRouter().route(message)

    assert decision.route == "knowledge_base"
    assert decision.category == expected_category


@pytest.mark.parametrize(
    ("message", "expected_keyword"),
    [
        ("Find AI engineer jobs.", "AI engineer"),
        ("Show me software developer opportunities.", "software developer"),
        ("Find jobs based on my resume.", None),
        ("Can you find jobs?", None),
    ],
)
def test_query_router_extracts_only_the_job_search_keyword(
    message: str,
    expected_keyword: str | None,
) -> None:
    assert QueryRouter.job_keyword(message) == expected_keyword


@pytest.mark.parametrize(
    ("message", "expected_rating"),
    [
        ("Happy", "Happy"),
        ("Feedback: satisfied!", "Happy"),
        ("I am neutral.", "Neutral"),
        ("Feedback: not happy", "Not happy"),
        ("Not satisfied", "Not happy"),
        ("Feedback: maybe", None),
        ("I am not happy with the course. What cohorts are next?", None),
    ],
)
def test_query_router_extracts_only_explicit_feedback_ratings(
    message: str,
    expected_rating: str | None,
) -> None:
    assert QueryRouter.feedback_rating(message) == expected_rating
