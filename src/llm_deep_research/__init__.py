import llm

from llm_deep_research.genai_processors import (
    GenAIProcessorsAsyncResearch,
    GenAIProcessorsResearch,
)
from llm_deep_research.openai_agents import OpenAIAgentsResearch


@llm.hookimpl
def register_models(register):
    register(GenAIProcessorsResearch(), GenAIProcessorsAsyncResearch())
    register(OpenAIAgentsResearch())
