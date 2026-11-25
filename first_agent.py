"""First NOOA agent: one generation method backed by the deepseek alias."""
import asyncio
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # dummy: 172.17.5.206:8080 has no auth

from nooa import Agent
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("deepseek")


class FeedbackAgent(Agent, llm=llm):
    """You are an agent specializing in analyzing customer feedback."""

    async def analyze_feedback(self, text: str) -> str:
        """Analyze customer feedback for sentiment and key topics in one sentence."""
        ...


async def main():
    try:
        agent = FeedbackAgent()
        print(await agent.analyze_feedback("Great product, but shipping was slow"))
    finally:
        await llm.aclose()


asyncio.run(main())
