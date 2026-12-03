import csv
import time
from datetime import datetime

from src.config import EVALUATION_DIR, RESULTS_DIR, TOP_K
from src.rag_core import answer_question, get_saved_store, store_is_empty


QUESTIONS_CSV = EVALUATION_DIR / "questions.csv"
OUTPUT_CSV = RESULTS_DIR / "evaluation_results.csv"


def load_questions():
    questions = []
    with QUESTIONS_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return questions
        if "question" not in reader.fieldnames:
            raise ValueError("The CSV needs a column named 'question'.")

        for row in reader:
            if None in row:
                raise ValueError(f"Line {reader.line_num}: put text containing commas in double quotes.")
            question = (row["question"] or "").strip()
            if not question:
                continue

            source = (row.get("expected_source") or "").strip()
            page_text = (row.get("expected_page") or "").strip()
            page = None
            if page_text:
                if not source or not page_text.isdecimal() or int(page_text) < 1:
                    raise ValueError(f"Line {reader.line_num}: supply a filename and a positive PDF page number.")
                page = int(page_text)

            reference = (row.get("reference_answer") or "").strip()
            questions.append((question, reference, source, page))
    return questions


def reciprocal_rank(rank):
    return round(1 / rank, 4) if rank else 0


def evaluate(question, reference, expected_source, expected_page, store):
    start = time.perf_counter()
    result = answer_question(question, store, k=TOP_K)
    elapsed = time.perf_counter() - start

    sources = result["sources"]
    file_rank = 0
    page_rank = 0
    for position, source in enumerate(sources, start=1):
        if source["source"].casefold() != expected_source.casefold():
            continue
        if file_rank == 0:
            file_rank = position
        if page_rank == 0 and source["page"] == expected_page:
            page_rank = position

    return {
        "question": question,
        "reference_answer": reference,
        "expected_source": expected_source,
        "expected_page": expected_page,
        "retrieved_sources": " | ".join(s["source"] for s in sources),
        "retrieved_pages": " | ".join(
            f"[{s['citation']}] {s['source']} p.{s['page']}" for s in sources
        ),
        "source_hit_at_k": int(file_rank > 0) if expected_source else "",
        "source_reciprocal_rank": reciprocal_rank(file_rank) if expected_source else "",
        "page_hit_at_k": int(page_rank > 0) if expected_page is not None else "",
        "page_reciprocal_rank": reciprocal_rank(page_rank) if expected_page is not None else "",
        "model_answer": result["answer"],
        "latency_seconds": round(elapsed, 2),
        "manual_answer_correct": "",
        "manual_citation_correct": "",
        "manual_notes": "",
    }


def main():
    try:
        questions = load_questions()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Cannot read {QUESTIONS_CSV}: {exc}") from exc

    if not questions:
        print(f"Add evaluation questions to {QUESTIONS_CSV} first.")
        return

    store = get_saved_store()
    if store_is_empty(store):
        print("Index is empty. Run python -m src.ingest first.")
        return

    rows = []
    for number, question_data in enumerate(questions, start=1):
        rows.append(evaluate(*question_data, store=store))
        print(f"Evaluated {number}/{len(questions)}")

    output_path = OUTPUT_CSV
    if output_path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output_path = RESULTS_DIR / f"evaluation_results_{stamp}.csv"

    with output_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    page_scores = [row["page_hit_at_k"] for row in rows if row["expected_page"] is not None]
    if page_scores:
        print(f"Correct file and page in top {TOP_K}: {sum(page_scores)}/{len(page_scores)}")
    print(f"Evaluation saved to {output_path}")


if __name__ == "__main__":
    main()