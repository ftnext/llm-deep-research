import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from llm.cli import cli


def turn_event(name, *, subagent_id=None, error=None):
    return SimpleNamespace(
        type=f"agent.session.turn.{name}",
        turn=SimpleNamespace(subagent_id=subagent_id, error=error),
    )


@pytest.fixture
def agent_stream(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with patch("llm_deep_research.openai_agents.OpenAI") as openai:
        create = openai.return_value.__enter__.return_value.beta.agents.sessions.create
        events = MagicMock()
        create.return_value.with_result_collection.return_value.__enter__.return_value = events
        yield openai, create, events


def test_research_cli_outputs_progress_and_report(agent_stream):
    openai, create, events = agent_stream
    report = "# Findings\n\nSee [the source](https://example.org)."

    def stream_events():
        yield turn_event("in_progress")
        yield SimpleNamespace(
            type="agent.session.turn.item.added",
            item=SimpleNamespace(type="web_search_call"),
        )
        yield turn_event("completed", subagent_id="child")
        events.get_final_result.assert_not_called()
        progress = sys.stderr.buffer.getvalue().decode("utf-8")
        assert "Research in progress…" in progress
        assert "Searching the web…" in progress
        assert sys.stdout.buffer.getvalue() == b""
        yield turn_event("completed")

    events.__iter__.side_effect = stream_events
    events.get_final_result.return_value.output_text = report

    result = CliRunner().invoke(cli, ["-m", "openai-agents-research", "Research dalmatians"])
    assert result.exit_code == 0, result.output
    assert result.stdout == report + "\n"
    assert result.stderr.splitlines() == [
        "Starting OpenAI Agents research…",
        "Research in progress…",
        "Searching the web…",
    ]
    openai.assert_called_once_with(api_key="test-key", max_retries=0)
    create.assert_called_once()
    request = create.call_args.kwargs
    assert request["agent"]["model"] == "gpt-6.2-sol"
    assert request["agent"]["tools"] == [{"type": "web_search"}]
    assert request["environment"] == {"type": "openai_hosted"}
    assert request["input"] == "Research dalmatians"
    assert request["stream"] is True


@pytest.mark.parametrize(
    "event, error",
    [
        (
            turn_event("failed", error=SimpleNamespace(message="provider error")),
            "provider error",
        ),
        (turn_event("cancelled"), "turn.cancelled"),
        (SimpleNamespace(type="agent.session.environment.failed"), "environment.failed"),
        (SimpleNamespace(type="agent.session.idle"), "ended before research completed"),
        (turn_event("completed"), "empty research report"),
    ],
)
def test_research_cli_does_not_output_incomplete_reports(agent_stream, event, error):
    _, create, events = agent_stream
    events.__iter__.return_value = iter([event])
    events.get_final_result.return_value.output_text = " "

    result = CliRunner().invoke(cli, ["-m", "openai-agents-research", "Research dalmatians"])

    assert result.exit_code != 0
    assert result.stdout == ""
    assert error in str(result.exception) or error in result.stderr
    create.assert_called_once()
