from pathlib import Path

from google.adk.agents import LlmAgent

from llm_deep_research.adk_deep_search.callbacks import citation_replacement_callback

report_composer_instruction = (
    Path(__file__).parent / "prompts" / "report_composer.md"
).read_text()
report_composer = LlmAgent(
    model="gemini-3-pro-preview",
    name="report_composer_with_citations",
    include_contents="none",
    description="Transforms research data and a markdown outline into a final, cited report.",
    instruction=report_composer_instruction,
    output_key="final_cited_report",
    after_agent_callback=citation_replacement_callback,
)
