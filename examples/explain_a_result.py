"""Why is that photo third? The question you get asked, and how to answer it.

Run it:

    python examples/explain_a_result.py

Nothing here touches the network. The two runs are made up so the output is
stable, but the shape is the shape of a real hybrid query: an image encoder
whose scores are all within a few hundredths of each other, and a text index
with a wide, clean score range and a blind spot.
"""

from __future__ import annotations

from rankfusion import Run, fuse

VISUAL = [
    ("photo-heron", 0.3121),
    ("photo-jetty", 0.3118),
    ("photo-gull", 0.3118),
    ("photo-dawn", 0.3104),
    ("photo-pier", 0.3090),
]

LEXICAL = [
    ("photo-pier", 8.4),
    ("photo-dawn", 6.1),
    ("photo-boat", 2.2),
]

WEIGHTS = {"visual": 0.8, "lexical": 0.2}


def main() -> None:
    runs = {
        "visual": Run.from_scores("visual", VISUAL),
        "lexical": Run.from_scores("lexical", LEXICAL),
    }
    result = fuse(runs, k=60, weights=WEIGHTS, top_k=5)

    print("fused top 5")
    for position, (doc_id, score) in enumerate(result.top(5), 1):
        print(f"  {position}. {doc_id:16s} {score:.4f}")

    print("\nwhere each score came from")
    for doc_id in result.ranked:
        parts = result.contributions(doc_id)
        breakdown = "  ".join(f"{name}={value:.4f}" for name, value in parts.items())
        print(f"  {doc_id:16s} {breakdown}")

    # photo-jetty and photo-gull tie in the visual run at 0.3118. Competition
    # ranking gives them the same rank, so neither can overtake the other
    # because of the order the index happened to return them in.
    print("\n" + result.explain("photo-gull"))
    print(result.explain("photo-jetty"))
    print(result.explain("photo-boat"))


if __name__ == "__main__":
    main()
