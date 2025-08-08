import art
import asyncio
from dotenv import load_dotenv
from art.skypilot import SkyPilotBackend

load_dotenv()

AGENT_NAME = "agent-001"
PROJECT_NAME = "simplify"
CLUSTER_NAME = "simplify-rl"


async def main():

    backend = await SkyPilotBackend.initialize_cluster(
        cluster_name=CLUSTER_NAME,
        env_path=".env",
        gpu="H100",
    )

    model = art.TrainableModel(
        name=AGENT_NAME,
        project=PROJECT_NAME,
        base_model="Qwen/Qwen2.5-3B-Instruct",
    )
    await model.register(backend)

if __name__ == "__main__":
    asyncio.run(main())
