import art
import openai
import random
import regex
from pydantic import BaseModel
import time
import os

from summarizer.get_judge_completion import get_judge_completion
from summarizer.load_documents import Document

from openpipe.client import OpenPipe


op_client = OpenPipe()


class SummarizerScenario(BaseModel):
    doc: Document
    step: int = 0
    use_full: bool = False


@art.retry(exceptions=(openai.LengthFinishReasonError,))
async def rollout(model: art.Model, scenario: SummarizerScenario) -> art.Trajectory:
    client = model.openai_client()

    trajectory = art.Trajectory(
        messages_and_choices=[
            {
                "role": "system",
                "content": """
You are a specialized AI assistant that generates concise, informative summaries for documents.
""",
            }
        ],
        reward=0,
        metrics={
            "word_count": 0,
            "len": 0,
            "percent": 0,
            "percent_full": 0,
            "percent_diff": 0,
        },
    )

    summarize_prompt = f"""You are a specialized AI assistant that generates concise, informative summaries for documents.

Here is a document: {scenario.doc.document_text}

Generate a summary that conveys all relevant information in a concise manner."""

    trajectory.messages_and_choices.append(
        {"role": "user", "content": summarize_prompt}
    )

    requested_at = int(time.time() * 1000)

    messages = trajectory.messages()
    completion = await client.chat.completions.create(
        model=model.inference_model_name, messages=messages, max_tokens=1000
    )
    choice = completion.choices[0]
    if scenario.use_full:
        choice.message.content = scenario.doc.document_text
    trajectory.messages_and_choices.append(choice)
    summary = choice.message.content

    total_score = 0
    total_score_full = 0
    total_questions = 0

    for question in scenario.doc.questions:
        total_questions += 1

        # Build shuffled MC options with an added "E. Not enough information"
        base_choices = list(question.choices)
        options = [(text, idx == question.correct_index) for idx, text in enumerate(base_choices)]
        options.append(("Not enough information", False))

        # Use a fresh RNG so we don't inherit any global seed
        rng = random.Random()
        rng.shuffle(options)
        letters = ["A", "B", "C", "D", "E"]

        def render_options(opts):
            return "\n".join(f"{letters[i]}. {t}" for i, (t, _) in enumerate(opts))

        # Determine the correct letter after shuffle
        correct_letter = None
        for i, (_, is_correct) in enumerate(options):
            if is_correct:
                correct_letter = letters[i]
                break

        # Ask using summary (if allowed)
        if not regex.search(r"\p{Han}", summary) and len(summary) <= 3000:
            prompt = (
                f"Here is a document summary: {summary}\n\n"
                f"Answer the multiple-choice question by replying with exactly one letter (A, B, C, or D, or E). Do not include any other text.\n"
                f"Question: {question.q}\n"
                f"Choices:\n{render_options(options)}\n"
                f"Your answer (one letter only):"
            )
            response = await get_judge_completion(prompt)
            # Extract first letter A-E
            m = regex.search(r"[A-E]", (response or "").upper())
            pred_letter = m.group(0) if m else ""
            score = 1 if pred_letter == correct_letter else 0
            total_score += score

        # Ask using full document (reshuffle independently)
        options_full = list(options)
        rng_full = random.Random()
        rng_full.shuffle(options_full)
        correct_letter_full = None
        for i, (_, is_correct) in enumerate(options_full):
            if is_correct:
                correct_letter_full = letters[i]
                break

        prompt_full = (
            f"Here is a document: {scenario.doc.document_text}\n\n"
            f"Answer the multiple-choice question by replying with exactly one letter (A, B, C, or D, or E). Do not include any other text.\n"
            f"Question: {question.q}\n"
            f"Choices:\n{render_options(options_full)}\n"
            f"Your answer (one letter only):"
        )
        response_full = await get_judge_completion(prompt_full)
        m_full = regex.search(r"[A-E]", (response_full or "").upper())
        pred_letter_full = m_full.group(0) if m_full else ""
        score_full = 1 if pred_letter_full == correct_letter_full else 0
        total_score_full += score_full

        if not regex.search(r"\p{Han}", summary) and len(summary) <= 3000:
            if random.random() < 0.05:
                print("Answers:")
                print(summary)
                print("question", question.q)
                print("choices:")
                for i, (t, _) in enumerate(options):
                    print(f"  {letters[i]}. {t}")
                print("golden letter:", correct_letter)
                print("generated:", response)
                print("score:", score)
                print("score-full:", score_full)
                print("generated-full:", response_full)
                print("golden letter (full):", correct_letter_full)
                print("\n\n\n\n\n")

    trajectory.metrics["percent"] = total_score / total_questions
    trajectory.metrics["percent_full"] = total_score_full / total_questions
    trajectory.metrics["percent_diff"] = (
        trajectory.metrics["percent"] - trajectory.metrics["percent_full"]
    )
    trajectory.metrics["word_count"] = len(summary.split())
    trajectory.metrics["len"] = len(summary)
    trajectory.reward = total_score

    if os.getenv("OPENPIPE_API_KEY"):
        try:
            op_client.report(
                requested_at=requested_at,
                received_at=int(time.time() * 1000),
                req_payload={
                    "model": model.name,
                    "messages": messages,
                    "metadata": {
                        "project": "summarize",
                        "step": scenario.step,
                        "percent": trajectory.metrics["percent"],
                        "percent_full": trajectory.metrics["percent_full"],
                        "percent_diff": trajectory.metrics["percent_diff"],
                        "word_count": trajectory.metrics["word_count"],
                        "len": trajectory.metrics["len"],
                    },
                },
                resp_payload=completion,
                status_code=200,
            )
        except Exception as e:
            print(f"Error reporting to OpenPipe: {e}")

    return trajectory
