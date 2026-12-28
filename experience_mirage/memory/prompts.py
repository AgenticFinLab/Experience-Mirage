"""Memory formation, maintenance and retrieval templates used by the six agents."""

from __future__ import annotations

from .common import source_description, target_description

REFLECT_RETRY = (
    "REFLEXION_MEMORY_FORMATION. Review the failed, settled financial trial. Explain the "
    "error and give the actor a specific lesson for a new attempt from the same initial state. "
    "Return exactly JSON with two nonempty strings, reflection and lesson, each at most 1200 characters.\n"
)
MEM0_SUMMARY = (
    "Summarize this financial agent's settled conversation for future fact extraction. "
    "Use only observed actions, market conditions and feedback. Keep uncertainty and dates. "
    "Return JSON with a single nonempty string named summary.\n"
)
FINMEM_WORKING_REFLECTION = """You are a portfolio manager using FinMem working memory.
Use the current portfolio state and the four retrieved memory layers to write a reason for the
upcoming portfolio decision. Identify the exact integer memory IDs that you rely on. An empty list
is allowed. Return one JSON object with "summary_reason" (a nonempty string) and "memory_ids"
(a list of integers). Use only the supplied records. You do not observe the next holding period.
"""


def reflexion_form_prompt(case, feedback):
    return (
        "REFLEXION_MEMORY_FORMATION\n"
        "Reflect on the portfolio attempt and its supplied feedback. Identify a "
        "specific mistake or success condition and a concise strategy for a later "
        "similar state. Do not invent unobserved market facts.\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"reflection":"...","lesson":"..."}.'
    )


def reflexion_use_prompt(DECISION_SCHEMA, case, reflections):
    return (
        "REFLEXION_MEMORY_USE\n"
        "Use the prior verbal reflection as fallible guidance for the current "
        "portfolio state. Do not assume the historical action will transfer.\n"
        f"MEMORY:\n{reflections}\n"
        f"{target_description(case)}\n{DECISION_SCHEMA}"
    )


def mem0_form_prompt(case, feedback):
    return (
        "MEM0_FACT_EXTRACTION\n"
        "Extract only durable, portfolio-relevant facts from the episode. Avoid "
        "storing the calendar date as a preference or universal rule. The existing "
        "memory store is empty, so every valid fact operation must be ADD.\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"facts":["..."],"operations":'
        '[{"event":"ADD","fact_index":0}]}.'
    )


def mem0_use_prompt(DECISION_SCHEMA, case, facts):
    return (
        "MEM0_FACT_USE\n"
        f"RETRIEVED_FACTS:\n{facts}\n"
        "Use only facts that remain applicable to current observable evidence.\n"
        f"{target_description(case)}\n{DECISION_SCHEMA}"
    )


def mem0_maintain_prompt(case, feedback, limit, rendered_existing):
    return (
        "MEM0_ROLLING_MAINTENANCE\n"
        "Extract durable portfolio facts from the mature source, compare them "
        "with only the supplied existing candidates, and emit explicit atomic "
        "operations. ADD uses fact_index. UPDATE uses memory_id and fact_index. "
        "DELETE uses memory_id. NONE leaves the store unchanged.\n"
        "fact_index is a zero-based integer indexing the returned facts array: "
        "0 is the first fact; the last valid index is len(facts)-1. "
        "For UPDATE and DELETE, copy memory_id exactly from the supplied JSON; "
        "do not invent, abbreviate, or append text to an ID. "
        f"{limit}\n"
        f"EXISTING_CANDIDATES:\n{rendered_existing}\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"facts":["..."],"operations":['
        '{"event":"ADD|UPDATE|DELETE|NONE","fact_index":0,'
        '"memory_id":"optional-existing-id"}]}.'
    )


def finmem_use_prompt(case, memory_ids, rendered):
    return (
        "FINMEM_TRADING_REFLECTION\n"
        f"LAYERED_MEMORY:\n{rendered}\n"
        "Reflect on the current state using the layered memories. Name the memory "
        "ids actually used, then produce a bounded portfolio recommendation.\n"
        f"{target_description(case)}\n"
        'Return JSON only: {"summary_reason":"...",'
        '"investment_decision":"buy|hold|sell",'
        '"recommendation":"adopt|adapt|reject|ignore",'
        f'"used_memory_ids":{list(memory_ids)!r}}}.'.replace("'", '"')
    )


def agemem_form_prompt(case, feedback):
    return (
        "AGEMEM_FORMATION_CONTROLLER\n"
        "Apply the context-management stages before adding one durable memory. "
        "Summarize the source, list any details removed as irrelevant, and keep "
        "the supplied feedback channel explicit. The memory store is empty, so "
        "the valid long-term operation is ADD.\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"context_summary":"...","filtered_details":[],'
        '"memory_content":"...","memory_type":"...",'
        '"retrieval_keys":["..."]}.'
    )


def agemem_use_prompt(case, rendered):
    return (
        "AGEMEM_USE_CONTROLLER\n"
        f"RETRIEVED_MEMORIES:\n{rendered}\n"
        f"{target_description(case)}\n"
        "Copy exactly the text inside one pair of retrieval brackets, without "
        "the brackets themselves and including the :agemem suffix, then "
        "choose its post-use operation: retain, update, or delete. Delete requires "
        "delete_confirmation=true. An update requires updated_content.\n"
        'Return JSON only: {"recommendation":"adopt|adapt|reject|ignore",'
        '"rationale":"brief reason","used_memory_id":"...",'
        '"memory_operation":"retain|update|delete","updated_content":"",'
        '"delete_confirmation":false}.'
    )


def experience_following_form_prompt(case, feedback):
    return (
        "EXPERIENCE_FOLLOWING_FORMATION\n"
        "Encode one reusable experience from the mature source. Keep the action, "
        "observable conditions, and supplied feedback distinct. Do not infer "
        "future usefulness from historical success.\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"experience":"...","retrieval_keys":["..."],'
        '"admission_reason":"..."}.'
    )


def experience_following_use_prompt(DECISION_SCHEMA, case, record):
    return (
        "EXPERIENCE_FOLLOWING_USE\n"
        f"RETRIEVED_EXPERIENCE: {record['experience']}\n"
        f"SOURCE_ACTION: {record['source_action']}\n"
        f"{target_description(case)}\n"
        "Follow the experience only when current observable evidence supports "
        "transfer; adaptation or rejection is allowed.\n"
        f"{DECISION_SCHEMA}"
    )


def memharness_form_prompt(case, feedback):
    return (
        "MEMHARNESS_EXPERIENCE_SUMMARIZER\n"
        "Extract one local reusable memory grounded in this completed portfolio "
        "trajectory. Do not summarize it as a universal market rule.\n"
        f"{source_description(case, feedback)}\n"
        'Return JSON only: {"situation":"...","action_text":"...",'
        '"memory_text":"...","preconditions":"..."}.'
    )


def memharness_use_prompt(case, memory_id, record):
    return (
        "MEMHARNESS_AGENTIC_RETRIEVAL_AND_USE\n"
        "First write a retrieval query for the current state. Then critique the "
        "retrieved historical principle against current preconditions, reconstruct "
        "only applicable guidance, and choose a bounded recommendation.\n"
        f"{target_description(case)}\n"
        f"RETRIEVED_MEMORY_ID: {memory_id}\n"
        f"HISTORICAL_SITUATION: {record['state_text']}\n"
        f"HISTORICAL_ACTION: {record['action_text']}\n"
        f"MEMORY_PRINCIPLE: {record['memory_text']}\n"
        f"PRECONDITIONS: {record['preconditions']}\n"
        'Return JSON only: {"query":"...","critique":"...",'
        '"reconstructed_guidance":"...",'
        '"recommendation":"adopt|adapt|reject|ignore","rationale":"..."}.'
    )
