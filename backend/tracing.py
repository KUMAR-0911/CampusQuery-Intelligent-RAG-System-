"""Metadata-only LangSmith tracing for synchronous backend operations."""
from functools import wraps
import logging
import os

from langsmith import trace


def traced(name, kind="chain"):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if (os.getenv("LANGSMITH_TRACING", "").lower() != "true"
                    or not os.getenv("LANGSMITH_API_KEY")):
                return fn(*args, **kwargs)

            started = False
            failure = None
            try:
                with trace(name, run_type=kind, inputs={},
                           project_name=os.getenv("LANGSMITH_PROJECT") or "campusquery-backend") as run:
                    started = True
                    try:
                        result = fn(*args, **kwargs)
                    except Exception as exc:
                        # Keep provider error bodies and tracebacks out of LangSmith.
                        failure = exc
                        run.end(error=type(exc).__name__)
                    else:
                        summary = {}
                        if isinstance(result, dict):
                            summary = {k: result[k] for k in (
                                "allowed", "guardrail_decision", "count"
                            ) if k in result}
                            if "sources" in result:
                                summary["source_count"] = len(result["sources"])
                        elif isinstance(result, list):
                            summary["count"] = len(result)
                        elif name == "Guardrail":
                            summary["decision"] = result
                        elif isinstance(result, str):
                            summary["characters"] = len(result)
                        run.end(outputs=summary)
            except Exception:
                logging.getLogger(__name__).warning("Tracing unavailable for %s", name)
                if not started:
                    return fn(*args, **kwargs)
            if failure is not None:
                raise failure
            return result
        return wrapped
    return decorate
