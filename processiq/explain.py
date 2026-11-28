"""
explain.py — where words and numbers meet.

The AI is NEVER allowed to do math. MATLAB/Python computes every number;
this module hands those finished numbers to LLaMA and asks it to explain
them in plain English for a shift lead. If Ollama isn't available, we fall
back to a plain template so the app still works.
"""
from .rag import get_llm

EXPLAIN_PROMPT = """You are ProcessIQ, writing a short update for a production shift lead.
Use ONLY the facts below. Copy every number exactly as written, WITH its unit
("parts", "kWh", or "$"). Parts are production output; kWh and $ are electricity.
Never describe parts as electricity or electricity as parts. Do not invent numbers.
The diagnosis gives the MOST LIKELY cause, so say "likely", not "confirmed".
Write 4-6 sentences in plain English covering: what went wrong, what maintenance
should do (summarize the diagnosis), and what the new production plan means for
output and electricity cost.

FACTS:
{facts}

DIAGNOSIS FROM THE MANUALS:
{diagnosis}

UPDATE:"""


def facts_text(f: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in f.items())


def template_summary(f: dict) -> str:
    """No-AI fallback: fill in the blanks."""
    return (f"{f['Machine']} showed abnormal behavior starting {f['Problem detected at']} "
            f"(alarm {f['Alarm code']}). It is planned offline {f['Planned downtime']}. "
            f"The re-optimized plan still produces {f['Parts produced (new plan)']} "
            f"(target {f['Production target (parts)']}) at an electricity cost of "
            f"{f['Electricity cost (new plan)']}, versus "
            f"{f['Electricity cost (normal day, optimized)']} on a normal day "
            f"({f['Extra electricity cost caused by the breakdown']} extra).")


def explain_reschedule(facts: dict, diagnosis: str, llm=None) -> tuple[str, bool]:
    """Returns (text, used_ai)."""
    try:
        llm = llm or get_llm()
        out = llm.complete(EXPLAIN_PROMPT.format(facts=facts_text(facts), diagnosis=diagnosis))
        return str(out).strip(), True
    except Exception:
        return template_summary(facts), False
