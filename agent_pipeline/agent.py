from google.adk.agents import Agent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.tools import exit_loop

# 1. Worker Agents
researcher_a = Agent(
    name="NewsResearcher",
    model="gemini-3.5-flash",
    instruction="Find recent news on the topic.",
    output_key="news",
)
researcher_b = Agent(
    name="StatsResearcher",
    model="gemini-3.5-flash",
    instruction="Find key statistics on the topic.",
    output_key="stats",
)
writer = Agent(
    name="Writer",
    model="gemini-3.5-flash",
    instruction="Write or revise a summary using {news} and {stats}.",
    output_key="draft",
)
critic = Agent(
    name="Critic",
    model="gemini-3.5-flash",
    tools=[exit_loop],
    instruction=(
        "Review {draft}. Call exit_loop if it is accurate and concise."
    ),
)

# 2. Orchestration
gather_data = ParallelAgent(
    name="GatherData", sub_agents=[researcher_a, researcher_b]
)
refine_draft = LoopAgent(
    name="RefineDraft", sub_agents=[writer, critic], max_iterations=3
)

root_agent = SequentialAgent(
    name="Pipeline", sub_agents=[gather_data, refine_draft]
)