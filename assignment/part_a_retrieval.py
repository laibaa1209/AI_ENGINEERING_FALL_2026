"""
Assignment Part A: test retrieval, and compare one improvement

    uv run python assignment/part_a_retrieval.py

Builds two in-memory ChromaDB collections from data/documents, with the same
embedding model (intfloat/multilingual-e5-small):

    baseline : one file = one document        (what the starter repo does)
    improved : one section = one chunk, with {"source", "section"} metadata

Every test question has a known right answer, read off the documents by hand
(the file and the section that hold it). For each question the script prints
the top-3 hits of both collections and whether the right one came first.

Last, it shows one case where keyword matching picks the wrong text and
semantic search does not.
"""

import os

os.environ["TQDM_DISABLE"] = "1"

import re

import chromadb

from server.config import CONFIG
from server.indexer import EMBEDDING_FUNCTION, load_text_files, split_into_sections

QUERY_PREFIX, DOCUMENT_PREFIX = "query: ", "passage: "
TOP_K = 3

# (question, expected file, expected section). Read off data/documents by hand.
QUESTIONS = [
    ("What time do you close on Friday?", "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Can I bring my dog?", "faq.txt", "ANIMALS"),
    ("Is the banana bread dairy free?", "allergens.txt", "WITHOUT MILK"),
    ("How much is a flat white?", "menu_drinks.txt", "ESPRESSO BAR"),
    ("Where can I park my car?", "hours_access.txt", "PARKING AND BICYCLES"),
    ("Who started the cafe and why?", "story.txt", "THE OWNER"),
    ("What should staff do when closing up?", "staff_handbook.txt", "CLOSING"),
    ("Is there anything vegan to eat?", "allergens.txt", "WITHOUT ANIMAL PRODUCTS"),
]


def build() -> tuple:
    """Index the files twice: whole files, and section chunks."""
    files = load_text_files(CONFIG["documents_path"])
    client = chromadb.Client()

    whole = client.create_collection("whole_files", embedding_function=EMBEDDING_FUNCTION)
    whole.add(
        ids=[f["filename"] for f in files],
        documents=[DOCUMENT_PREFIX + f["content"] for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )

    chunks = [c for f in files for c in split_into_sections(f["filename"], f["content"])]
    sections = client.create_collection("sections", embedding_function=EMBEDDING_FUNCTION)
    sections.add(
        ids=[c["id"] for c in chunks],
        documents=[DOCUMENT_PREFIX + c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
    )
    print(f"\nbaseline: {whole.count()} documents | improved: {sections.count()} section chunks")
    return whole, sections, chunks


def query(collection, question: str) -> dict:
    """Top-K search, unwrapped from ChromaDB's one-list-per-query nesting."""
    r = collection.query(query_texts=[QUERY_PREFIX + question], n_results=TOP_K)
    return {"ids": r["ids"][0], "distances": r["distances"][0], "documents": r["documents"][0]}


def preview(text: str, n: int = 110) -> str:
    """One-line preview of a hit, with the E5 prefix removed."""
    return " ".join(text.removeprefix(DOCUMENT_PREFIX).split())[:n]


def keyword_search(question: str, chunks: list[dict]) -> dict:
    """Plain keyword matching: the chunk sharing the most words with the question."""
    stop = {"where", "can", "i", "my", "the", "a", "is", "do", "you", "to", "it"}
    words = set(re.findall(r"[a-z]+", question.lower())) - stop
    best = max(chunks, key=lambda c: len(words & set(re.findall(r"[a-z]+", c["text"].lower()))))
    matched = words & set(re.findall(r"[a-z]+", best["text"].lower()))
    return {"id": best["id"], "matched": sorted(matched)}


def main() -> None:
    whole, sections, chunks = build()
    score = {"file_top1": 0, "section_top1": 0, "section_file_top1": 0}
    chars = {"baseline": 0, "improved": 0}

    for n, (question, want_file, want_section) in enumerate(QUESTIONS, 1):
        print("\n" + "=" * 78)
        print(f"Q{n}: {question}")
        print(f"    expected: {want_file} / {want_section}")

        b = query(whole, question)
        print("  baseline (whole files):")
        for i, (doc_id, d) in enumerate(zip(b["ids"], b["distances"]), 1):
            print(f"    [{i}] {d:.3f}  {doc_id}")
        ok_b = b["ids"][0] == want_file
        print(f"    -> top-1 relevant: {ok_b}  (top-1 alone hands the LLM {len(b['documents'][0])} chars)")

        s = query(sections, question)
        print("  improved (section chunks):")
        for i, (doc_id, d, doc) in enumerate(zip(s["ids"], s["distances"], s["documents"]), 1):
            print(f"    [{i}] {d:.3f}  {doc_id}")
            if i == 1:
                print(f"         \"{preview(doc)}...\"")
        ok_s = s["ids"][0] == f"{want_file}#{want_section}"
        ok_sf = s["ids"][0].split("#")[0] == want_file
        print(f"    -> top-1 is the exact section: {ok_s}  (top-1 is {len(s['documents'][0])} chars)")

        score["file_top1"] += ok_b
        score["section_top1"] += ok_s
        score["section_file_top1"] += ok_sf
        chars["baseline"] += sum(len(x) for x in b["documents"])
        chars["improved"] += sum(len(x) for x in s["documents"])

    total = len(QUESTIONS)
    print("\n" + "=" * 78)
    print("COMPARISON (top-3 results per question)")
    print("=" * 78)
    print(f"  baseline: right file at rank 1          {score['file_top1']}/{total}")
    print(f"  improved: right file at rank 1          {score['section_file_top1']}/{total}")
    print(f"  improved: exact right section at rank 1 {score['section_top1']}/{total}")
    print(f"  avg context handed on (top-3), baseline: {chars['baseline'] // total} chars")
    print(f"  avg context handed on (top-3), improved: {chars['improved'] // total} chars")

    # -------------------------------------------------------------------------
    # Semantic search vs. exact keyword matching
    # -------------------------------------------------------------------------
    # The last one is kept on purpose: semantic search is not always right either.
    for question, want in [
        ("I want something warm to drink because it is freezing outside", "menu_drinks.txt"),
        ("Can I bring my pet?", "faq.txt#ANIMALS"),
        ("Where can I charge my laptop?", "faq.txt#POWER OUTLETS"),
    ]:
        print("\n" + "=" * 78)
        print(f"SEMANTIC vs KEYWORD: {question}   (right answer: {want})")
        print("=" * 78)
        kw = keyword_search(question, chunks)
        print(f"  keyword match : {kw['id']}   (shared words: {kw['matched']})")
        s = query(sections, question)
        print("  semantic top-3:")
        for i, (doc_id, d, doc) in enumerate(zip(s["ids"], s["distances"], s["documents"]), 1):
            print(f"    [{i}] {d:.3f}  {doc_id}")
            print(f"         \"{preview(doc, 120)}...\"")


if __name__ == "__main__":
    main()
