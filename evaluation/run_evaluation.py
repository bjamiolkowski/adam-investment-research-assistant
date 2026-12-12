"""Evaluate ADAM's retrieval, routing and research quality."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from langchain_core.messages import HumanMessage, SystemMessage

from adam.agents.supervisor_agent import create_supervisor_agent
from adam.llm import create_chat_model
from adam.prompts.supervisor_prompt import REFLECTION_SYSTEM_PROMPT
from adam.tools.rag_tools import search_company_filings
from adam.workflows.research_workflow import create_research_workflow


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = Path(__file__).with_name("dataset.json")
OUTPUT_DIR = ROOT / "data" / "evaluation"

SECTIONS = ("rag", "routing", "workflow", "reflection")


def normalize(text) -> str:
    """Normalize text for lexical comparisons."""
    return " ".join(str(text).casefold().split())


def concept_hits(text: str, concepts: list) -> list[bool]:
    """Check whether each concept group appears in the text."""
    normalized = normalize(text)
    return [
        any(normalize(alias) in normalized for alias in group)
        for group in concepts
    ]


def message_input(question: str) -> dict:
    """Build a workflow input from a user question."""
    return {"messages": [{"role": "user", "content": question}]}


def evaluate_rag(case: dict, filing: dict) -> dict:
    """Evaluate hierarchical retrieval using concept-based metrics."""
    result = search_company_filings.invoke({
        "ticker": filing["ticker"],
        "query": case["query"],
        "form": filing["form"],
        "report_date": filing["report_date"],
        "limit": 1,
    })
    passages = result["results"][:5]
    concepts = case["concepts"]
    hits = [concept_hits(passage["text"], concepts) for passage in passages]
    first_rank = next(
        (index for index, row in enumerate(hits, start=1) if all(row)),
        None,
    )
    coverage = sum(
        any(row[index] for row in hits)
        for index in range(len(concepts))
    ) / len(concepts)
    correct_source = bool(passages) and all(
        passage.get("source") == filing["url"] for passage in passages
    )
    return {
        "passed": first_rank is not None and correct_source,
        "hit_at_5": int(first_rank is not None),
        "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
        "concept_coverage_at_5": coverage,
        "first_matching_rank": first_rank,
        "correct_source": correct_source,
        "retrieved_passages": passages,
    }


def evaluate_routing(supervisor, case: dict) -> dict:
    """Evaluate whether the Supervisor selects the correct agents."""
    result = supervisor.invoke(message_input(case["query"]))
    plan = result["structured_response"]
    expected = set(case["expected_agents"])
    actual = {task.agent for task in plan.tasks}
    correct_clarification = bool(plan.clarification) == (not expected)
    return {
        "passed": actual == expected and correct_clarification,
        "expected_agents": sorted(expected),
        "actual_agents": sorted(actual),
        "correct_clarification": correct_clarification,
        "plan": plan.model_dump(mode="json"),
    }


def evaluate_workflow(workflow, case: dict, filing: dict) -> dict:
    """Evaluate end-to-end research against explicit criteria."""
    result = workflow.invoke(message_input(case["query"]))
    answer = str(result["messages"][-1].content)
    expected = set(case["expected_agents"])
    planned = {task.agent for task in result["plan"].tasks}
    executed = {item["agent"] for item in result["research_results"]}
    hits = concept_hits(answer, case["concepts"])
    checks = {
        "correct_plan": planned == expected,
        "correct_execution": executed == expected,
        "nonempty_response": bool(answer.strip()),
        "required_concepts_present": all(hits),
    }
    if case.get("require_date"):
        checks["date_present"] = bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", answer))
    if case.get("require_filing_url"):
        checks["filing_url_present"] = filing["url"] in answer
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "concept_coverage": sum(hits) / len(hits),
        "plan": result["plan"].model_dump(mode="json"),
        "research_results": result["research_results"],
        "answer": answer,
    }


def evaluate_reflection(model, case: dict) -> dict:
    """Evaluate response correction against synthetic evidence."""
    question = (
        "Report the synthetic company's FY2024 revenue "
        "and mention any missing net income data."
    )
    evidence = [{
        "agent": "structured_data",
        "question": question,
        "response": (
            "Company EVAL reported FY2024 revenue of USD 100 million. "
            "Net income data was not provided."
        ),
    }]
    context = json.dumps({
        "research_results": evidence,
        "draft_response": case["draft"],
    })
    response = model.invoke([
        SystemMessage(content=REFLECTION_SYSTEM_PROMPT),
        HumanMessage(content=question),
        HumanMessage(content=f"Review context:\n{context}"),
    ])
    answer = str(response.content)
    required = [
        ["EVAL"],
        ["FY2024", "2024"],
        ["100 million", "100,000,000", "100000000"],
        *case.get("required", []),
    ]
    forbidden = case.get("forbidden", [])
    checks = {
        "required_facts_present": all(concept_hits(answer, required)),
        "incorrect_facts_absent": not any(
            normalize(value) in normalize(answer) for value in forbidden
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "draft": case["draft"],
        "answer": answer,
    }


def summarize(results: list[dict]) -> dict:
    """Aggregate evaluation outcomes and execution time."""
    passed = sum(item["passed"] for item in results)
    return {
        "cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "success_rate": passed / len(results) if results else 0.0,
        "mean_latency_seconds": mean(
            item["latency_seconds"] for item in results
        ) if results else 0.0,
    }


def run_section(section: str, dataset: dict, model=None) -> dict:
    """Run and aggregate one evaluation section."""
    filing = dataset["filing"]
    if section == "routing":
        supervisor = create_supervisor_agent(model)

        def evaluate(case):
            return evaluate_routing(supervisor, case)

    elif section == "workflow":
        workflow = create_research_workflow(model)

        def evaluate(case):
            return evaluate_workflow(workflow, case, filing)

    elif section == "reflection":

        def evaluate(case):
            return evaluate_reflection(model, case)

    elif section == "rag":

        def evaluate(case):
            return evaluate_rag(case, filing)

    else:
        raise ValueError(f"Unknown evaluation section: {section}")

    results = []
    for case in dataset[section]:
        start = perf_counter()
        try:
            result = evaluate(case)
        except Exception as error:
            result = {"passed": False, "error": str(error)}
        result = {
            "id": case["id"],
            **result,
            "latency_seconds": round(perf_counter() - start, 3),
        }
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {case['id']} ({result['latency_seconds']:.2f}s)")

    summary = summarize(results)
    if section == "routing":
        summary["routing_accuracy"] = summary["success_rate"]
    if section == "rag":
        summary.update({
            "hit_at_5": mean(item.get("hit_at_5", 0) for item in results),
            "mrr_at_5": mean(item.get("reciprocal_rank", 0.0) for item in results),
            "concept_coverage_at_5": mean(
                item.get("concept_coverage_at_5", 0.0) for item in results
            ),
        })
    print(json.dumps(summary, indent=2))
    return {"summary": summary, "results": results}


def main() -> None:
    """Run the requested evaluation sections."""
    parser = argparse.ArgumentParser(description="Evaluate the ADAM research assistant.")
    parser.add_argument(
        "--section",
        choices=("all", *SECTIONS),
        default="all",
        help="Evaluation section to execute.",
    )
    args = parser.parse_args()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    sections = SECTIONS if args.section == "all" else (args.section,)
    model = create_chat_model() if any(section != "rag" for section in sections) else None
    report = {
        "dataset_version": dataset["version"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sections": {},
    }
    for section in sections:
        print(f"\n--- {section.upper()} ---")
        report["sections"][section] = run_section(section, dataset, model)
    all_results = [
        result
        for section in report["sections"].values()
        for result in section["results"]
    ]
    report["summary"] = summarize(all_results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{args.section}.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print("\n--- OVERALL RESULTS ---")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
