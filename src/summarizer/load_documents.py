from datasets import load_dataset
import random
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Any


class MCQuestion(BaseModel):
    q: str
    choices: List[str]
    correct_index: int = 0  # First answer is always correct
    a_span: List[int] = Field(default_factory=list)
    d_span: List[int] = Field(default_factory=list)

    # Backward-compat: expose the correct answer text as `.a` so existing code works
    @property
    def a(self) -> str:
        try:
            return self.choices[self.correct_index]
        except Exception:
            return ""


class Document(BaseModel):
    document_text: str
    questions: List[MCQuestion]


def _get_primary_split(ds: Any):
    # Helper to get the primary dataset split from datasets.DatasetDict or similar
    try:
        # DatasetDict-like (e.g., {"train": Dataset})
        keys = list(ds.keys())
        if len(keys) > 0:
            return ds[keys[0]]
    except Exception:
        pass
    # Already a Dataset
    return ds


def load_documents() -> Tuple[List[Document], List[Document]]:
    # Load OneStopQA dataset
    ds = load_dataset("malmaud/onestop_qa")
    split = _get_primary_split(ds)

    # Group by paragraph (title, paragraph_index) for Advanced level only
    documents: Dict[Tuple[str, int], Document] = {}

    for data in split:
        level = data.get("level")
        # Filter Advanced. User specified Adv == 0, but be robust to string labels too.
        if not (level == 0 or level == "Adv" or level == "Advanced"):
            continue

        title = data.get("title", "")
        paragraph_index = int(data.get("paragraph_index", 0))
        paragraph_text = data.get("paragraph", "")
        question_text = data.get("question", "")
        answers = list(data.get("answers", []) or [])
        a_span = list(data.get("a_span", []) or [])
        d_span = list(data.get("d_span", []) or [])

        key = (title, paragraph_index)
        if key not in documents:
            documents[key] = Document(document_text=paragraph_text, questions=[])

        # First answer is correct according to dataset card
        documents[key].questions.append(
            MCQuestion(
                q=question_text,
                choices=answers,
                correct_index=0,
                a_span=a_span,
                d_span=d_span,
            )
        )

    all_documents: List[Document] = list(documents.values())

    # Deterministic shuffle before split
    random.seed(80)
    random.shuffle(all_documents)

    # 80/20 split on paragraphs (documents)
    n = len(all_documents)
    if n == 0:
        raise ValueError("No documents loaded from OneStopQA with level==Advanced (0).")

    val_count = max(1, int(round(n * 0.2)))
    train_count = max(1, n - val_count)

    val_documents = all_documents[:val_count]
    train_documents = all_documents[val_count : val_count + train_count]

    print(f"Loaded {n} documents (paragraphs)")
    print(f"Train set size: {len(train_documents)}")
    print(f"Val set size: {len(val_documents)}")

    return val_documents, train_documents


if __name__ == "__main__":
    val_documents, train_documents = load_documents()
    total = len(train_documents) + len(val_documents)
    print(f"Total documents: {total} (train={len(train_documents)}, val={len(val_documents)})")

    sample = train_documents[0] if train_documents else (val_documents[0] if val_documents else None)
    if sample:
        print("\nSample document preview:")
        preview = sample.document_text[:300].replace("\n", " ")
        print(preview + ("..." if len(sample.document_text) > 300 else ""))

        print(f"\nQuestions: {len(sample.questions)}")
        for i, q in enumerate(sample.questions[:3]):
            print(f"Q{i+1}: {q.q}")
            for j, choice in enumerate(q.choices):
                letter = chr(ord('A') + j)
                print(f"  {letter}. {choice}")
            print(f"Correct answer index: {q.correct_index} ({q.a})\n")

        counts = [len(d.questions) for d in (train_documents + val_documents)]
        if counts:
            print(f"Question count stats across docs: min={min(counts)}, max={max(counts)}, mean={sum(counts)/len(counts):.2f}")
