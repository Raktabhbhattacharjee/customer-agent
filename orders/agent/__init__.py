"""SupportDesk agent package.

Exports the public runtime entry point and logging singletons.
"""

from .logger import get_agent_log_store, get_agent_logger
from .runner import run_agent

__all__ = [
    "run_agent",
    "get_agent_log_store",
    "get_agent_logger",
]
