from pathlib import Path

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.planners import BuiltInPlanner
from google.adk.tools import google_search
from google.genai import types as genai_types

from llm_deep_research.adk_deep_search.callbacks import (
    collect_research_sources_callback,
)
from llm_deep_research.adk_deep_search.evaluate import (
    EscalationChecker,
    research_evaluator,
)
from llm_deep_research.adk_deep_search.plan import section_planner
from llm_deep_research.adk_deep_search.report import report_composer

section_researcher_instruction = (
    Path(__file__).parent / "prompts" / "section_researcher.md"
).read_text()
section_researcher = LlmAgent(
    model="gemini-3-pro-preview",
    name="section_researcher",
    description="Performs the crucial first pass of web research.",
    planner=BuiltInPlanner(
        thinking_config=genai_types.ThinkingConfig(include_thoughts=True)
    ),
    instruction=section_researcher_instruction,
    tools=[google_search],
    output_key="section_research_findings",
    after_agent_callback=collect_research_sources_callback,
)

enhanced_search_executor_instruction = (
    Path(__file__).parent / "prompts" / "enhanced_search_executor.md"
).read_text()
enhanced_search_executor = LlmAgent(
    model="gemini-3-pro-preview",
    name="enhanced_search_executor",
    description="Executes follow-up searches and integrates new findings.",
    planner=BuiltInPlanner(
        thinking_config=genai_types.ThinkingConfig(include_thoughts=True)
    ),
    instruction=enhanced_search_executor_instruction,
    tools=[google_search],
    output_key="section_research_findings",
    after_agent_callback=collect_research_sources_callback,
)

research_pipeline = SequentialAgent(
    name="research_pipeline",
    description="Executes a pre-approved research plan. It performs iterative research, evaluation, and composes a final, cited report.",
    sub_agents=[
        section_planner,
        section_researcher,
        LoopAgent(
            name="iterative_refinement_loop",
            max_iterations=5,
            sub_agents=[
                research_evaluator,
                EscalationChecker(name="escalation_checker"),
                enhanced_search_executor,
            ],
        ),
        report_composer,
    ],
)
