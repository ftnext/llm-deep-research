import logging
from pathlib import Path
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions

from llm_deep_research.adk_deep_search import current_date
from llm_deep_research.adk_deep_search.schemas import Feedback

logger = logging.getLogger(__name__)

research_evaluator_instruction = (
    Path(__file__).parent / "prompts" / "research_evaluator.md"
).read_text()
research_evaluator = LlmAgent(
    model="gemini-3-pro-preview",
    name="research_evaluator",
    description="Critically evaluates research and generates follow-up queries.",
    instruction=research_evaluator_instruction.format(current_date=current_date),
    output_schema=Feedback,
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
    output_key="research_evaluation",
)


class EscalationChecker(BaseAgent):
    """Checks research evaluation and escalates to stop the loop if grade is 'pass'."""

    def __init__(self, name: str):
        super().__init__(name=name)

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        evaluation_result = ctx.session.state.get("research_evaluation")
        if evaluation_result and evaluation_result.get("grade") == "pass":
            logger.info(
                "[%s] Research evaluation passed. Escalating to stop loop.", self.name
            )
            yield Event(author=self.name, actions=EventActions(escalate=True))
        else:
            logger.info(
                "[%s] Research evaluation failed or not found. Loop will continue.",
                self.name,
            )
            # Yielding an event without content or actions just lets the flow continue.
            yield Event(author=self.name)
