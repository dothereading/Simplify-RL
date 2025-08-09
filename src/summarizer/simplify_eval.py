import art
import yaml
import random
from pathlib import Path
from openai.types.chat.chat_completion import Choice
from openai.types.chat import ChatCompletionMessage
import art.rewards as art_rewards

# Load reference texts once
REFERENCE_TEXTS_PATH = Path(__file__).parent.parent.parent / "reference_texts.yaml"
with open(REFERENCE_TEXTS_PATH, "r") as f:
    REFERENCE_TEXTS = yaml.safe_load(f)


async def judge_difficulty(
    group: art.TrajectoryGroup, judge_model: str
) -> art.TrajectoryGroup:
    """
    Judges the difficulty of summaries in a trajectory group using RULER.
    It adds reference texts (A2 and B2 level) to the comparison.
    """
    initial_messages = group.trajectories[0].messages()[:-1]

    # Add reference texts as trajectories for ranking
    a2_texts = random.sample(REFERENCE_TEXTS["A2"], 2)
    b2_texts = random.sample(REFERENCE_TEXTS["B2"], 2)

    reference_trajectories = []
    for text in a2_texts + b2_texts:
        ref_traj = art.Trajectory(
            messages_and_choices=[
                *initial_messages,
                Choice(
                    finish_reason="stop",
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content=text),
                ),
            ],
            reward=0.0,
            metrics={"is_reference": True},
        )
        reference_trajectories.append(ref_traj)

    # Combine original and reference trajectories
    full_group = art.TrajectoryGroup(group.trajectories + reference_trajectories)

    rubric = """
Rank the following texts based on their reading difficulty, from easiest to hardest.
- Consider vocabulary, sentence structure, and overall complexity.
- Easiest texts should get the lowest scores, hardest texts the highest.
"""

    judged_group = await art_rewards.ruler_score_group(
        full_group, judge_model, rubric=rubric, swallow_exceptions=True, debug=True
    )

    if not judged_group:
        # Ensure metrics exist even if judging failed (e.g., during tests)
        safe_trajs = []
        for traj in group.trajectories:
            traj.metrics = dict(traj.metrics) if hasattr(traj, "metrics") and traj.metrics else {}
            traj.metrics["difficulty_score"] = 0.0
            traj.metrics["ruler_difficulty_score"] = 0.0
            safe_trajs.append(traj)
        return art.TrajectoryGroup(safe_trajs)

    # Separate original and reference trajectories
    original_trajectories = []
    a2_scores = []
    b2_scores = []

    for i, traj in enumerate(judged_group.trajectories):
        if traj.metrics.get("is_reference"):
            text_content = traj.messages()[-1]["content"]
            if text_content in a2_texts:
                a2_scores.append(traj.reward)
            elif text_content in b2_texts:
                b2_scores.append(traj.reward)
        else:
            original_trajectories.append(traj)

    if not a2_scores or not b2_scores:
        # Not enough reference points to determine a range; still attach metrics.
        for traj in original_trajectories:
            traj.metrics = dict(traj.metrics) if hasattr(traj, "metrics") and traj.metrics else {}
            traj.metrics["difficulty_score"] = 0.0
            traj.metrics["ruler_difficulty_score"] = traj.reward
        return art.TrajectoryGroup(original_trajectories)

    # Determine the difficulty range from reference texts
    min_difficulty = min(a2_scores)
    max_difficulty = max(b2_scores)

    # Reward trajectories that fall within the desired difficulty range
    for traj in original_trajectories:
        if min_difficulty <= traj.reward <= max_difficulty:
            # Positive reward for being in the right complexity band
            final_reward = 1.0
        else:
            # No reward if too simple or too complex
            final_reward = 0.0
        # Preserve the original difficulty score from RULER before thresholding
        ruler_score = traj.reward
        traj.reward = final_reward
        traj.metrics = dict(traj.metrics) if hasattr(traj, "metrics") and traj.metrics else {}
        traj.metrics["difficulty_score"] = final_reward
        traj.metrics["ruler_difficulty_score"] = ruler_score

    return art.TrajectoryGroup(original_trajectories)


if __name__ == "__main__":
    import asyncio
    from unittest.mock import AsyncMock, patch

    async def run_test():
        """
        Test harness for judge_difficulty function.
        Mocks the ruler_score_group to simulate its behavior.
        """
        print("--- Running Test for judge_difficulty ---")

        # 1. Create dummy trajectories to simulate model outputs
        initial_messages = [
            {"role": "system", "content": "Summarize this."},
            {"role": "user", "content": "A long document..."},
        ]

        # Texts of varying difficulty
        simple_text = "The cat sat."
        good_text = "The cat sat on the mat, watching a bird."
        complex_text = "The feline rested upon the woven rug, its gaze fixed upon an avian creature."

        model_trajectories = [
            art.Trajectory(
                messages_and_choices=[
                    *initial_messages,
                    Choice(finish_reason="stop", index=0, message=ChatCompletionMessage(role="assistant", content=simple_text)),
                ],
                reward=1.0, # Initial reward from rollout
            ),
            art.Trajectory(
                messages_and_choices=[
                    *initial_messages,
                    Choice(finish_reason="stop", index=0, message=ChatCompletionMessage(role="assistant", content=good_text)),
                ],
                reward=1.0,
            ),
            art.Trajectory(
                messages_and_choices=[
                    *initial_messages,
                    Choice(finish_reason="stop", index=0, message=ChatCompletionMessage(role="assistant", content=complex_text)),
                ],
                reward=1.0,
            ),
        ]
        
        original_group = art.TrajectoryGroup(model_trajectories)

        # 2. Mock the ruler_score_group function
        async def mock_ruler_scorer(group: art.TrajectoryGroup, *args, **kwargs):
            """
            A mock scorer that assigns scores based on text length,
            simulating a difficulty ranking.
            """
            print("\n--- Mock RULER Scorer Called ---")
            
            # This logic simulates the judge ranking texts by difficulty (here, length is a proxy)
            # It assigns a score from 0.0 to 1.0
            sorted_trajs = sorted(group.trajectories, key=lambda t: len(t.messages()[-1]["content"]))
            
            for i, traj in enumerate(sorted_trajs):
                traj.reward = i / (len(sorted_trajs) - 1) # Assign score from 0.0 to 1.0
                print(f"  - Assigning score {traj.reward:.2f} to text: \"{traj.messages()[-1]['content'][:30]}...\"")

            return art.TrajectoryGroup(sorted_trajs)

        # 3. Run the function with the mock
        # The 'with patch(...)' replaces the real function with our mock
        # We patch 'art.rewards.ruler_score_group' which is where the function is imported from
        with patch("art.rewards.ruler_score_group", new=mock_ruler_scorer):
            final_group = await judge_difficulty(original_group, "mock_model")

        # 4. Print and verify the results
        print("\n--- Test Results ---")
        print("Expected: The 'good_text' should get a reward of 1.0, others 0.0.")
        
        a2_ref_texts = REFERENCE_TEXTS["A2"]
        b2_ref_texts = REFERENCE_TEXTS["B2"]
        
        # Determine the score range of the reference texts from our mock scorer
        all_texts = [simple_text, good_text, complex_text] + a2_ref_texts + b2_ref_texts
        all_texts.sort(key=len)
        
        a2_scores = [all_texts.index(t) / (len(all_texts) - 1) for t in a2_ref_texts]
        b2_scores = [all_texts.index(t) / (len(all_texts) - 1) for t in b2_ref_texts]
        
        print(f"\nReference Score Ranges (based on mock logic):")
        print(f"  - A2 Scores: {[f'{s:.2f}' for s in a2_scores]}")
        print(f"  - B2 Scores: {[f'{s:.2f}' for s in b2_scores]}")
        print(f"  - Target Difficulty Range: [{min(a2_scores):.2f}, {max(b2_scores):.2f}]")


        print("\nFinal Rewards:")
        for traj in final_group.trajectories:
            text = traj.messages()[-1]["content"]
            ruler_score = traj.metrics.get('ruler_difficulty_score', float('nan'))
            final_reward = traj.reward
            status = "Correct" if (text == good_text and final_reward == 1.0) or \
                                  (text != good_text and final_reward == 0.0) else "Incorrect"
            print(f"  - Text: \"{text}\"")
            print(f"    - Ruler Score: {ruler_score:.2f}")
            print(f"    - Final Reward: {final_reward}")
            print(f"    - Status: {status}")

    asyncio.run(run_test())
