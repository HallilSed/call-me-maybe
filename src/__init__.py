from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    Small_LLM_Model = Any
else:
    from llm_sdk import Small_LLM_Model

__all__ = ["Small_LLM_Model"]
