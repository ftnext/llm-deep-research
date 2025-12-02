from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.tools import google_search

from llm_deep_research.adk_deep_search import current_date

plan_generator_instruction = (
    Path(__file__).parent / "prompts" / "plan_generator.md"
).read_text()
plan_genarator = LlmAgent(
    model="gemini-3-pro-preview",
    name="plan_generator",
    description="Generates or refine the existing 5 line action-oriented research plan, using minimal search only for topic clarification.",
    instruction=plan_generator_instruction.format(current_date=current_date),
    tools=[google_search],
)

section_planner_instruction = (
    Path(__file__).parent / "prompts" / "section_planner.md"
).read_text()
section_planner = LlmAgent(
    model="gemini-3-pro-preview",
    name="section_planner",
    description="Breaks down the research plan into a structured markdown outline of report sections.",
    instruction=section_planner_instruction,
    output_key="report_sections",
)
