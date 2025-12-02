from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.tools import AgentTool

from llm_deep_research.adk_deep_search import current_date
from llm_deep_research.adk_deep_search.plan import plan_genarator
from llm_deep_research.adk_deep_search.research import research_pipeline

interactive_planner_agent_instruction = (
    Path(__file__).parent / "prompts" / "interactive_planner_agent.md"
).read_text()
interactive_planner_agent = LlmAgent(
    name="interactive_planner_agent",
    model="gemini-3-pro-preview",
    description="The primary research assistant. It collaborates with the user to create a research plan, and then executes it upon approval.",
    instruction=interactive_planner_agent_instruction.format(current_date=current_date),
    sub_agents=[research_pipeline],
    tools=[AgentTool(plan_genarator)],
    output_key="research_plan",
)
