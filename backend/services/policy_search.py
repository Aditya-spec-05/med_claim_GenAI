import os
from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv

load_dotenv()

# --- OPENROUTER CONFIGURATION ---
# Using the free tier alias to ensure zero-cost and high availability
gemini_llm = LLM(
    model="openrouter/openrouter/free", 
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

class GlobalPolicySearch:
    def __init__(self):
        # Requires SERPER_API_KEY in .env
        self.search_tool = SerperDevTool()

    def run_search(self, category: str):
        # 1. The Researcher Agent
        researcher = Agent(
            role='Insurance Market Researcher',
            goal=f'Find and compare the top 13 {category} insurance plans in India for 2026',
            backstory='Senior analyst specializing in health insurance data.',
            tools=[self.search_tool],
            llm=gemini_llm,
            verbose=True,
            allow_delegation=False
        )

        # 2. The Research Task (Formatted for a Markdown Table)
        task = Task(
            description=(
                f"Search for '{category}' insurance policies available in 2026. "
                "For each policy, extract: Plan Name, Provider, Monthly Premium, Key Benefit, "
                "and the OFFICIAL WEBSITE URL for that specific plan. "
                "Format the final output as a clean Markdown table."
            ),
            expected_output="A Markdown table with 13 rows. Include a 'Link' column with clickable [Official Website](URL) links.",
            agent=researcher
        )

        # 3. Assemble and Kickoff
        crew = Crew(
            agents=[researcher], 
            tasks=[task],
            verbose=True
        )
        
        # We call .raw here to get the Markdown string directly
        result = crew.kickoff()
        return result.raw