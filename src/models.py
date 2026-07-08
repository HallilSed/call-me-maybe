from pydantic import BaseModel
from typing import Dict, Any, Literal


class Parameter(BaseModel):
    """Represents the expected data type schema for a single variable.

    Used to validate both tool input arguments and function return types.
    """

    type: Literal["integer", "number", "string", "boolean", "array"]


class FunctionDefinition(BaseModel):
    """Defines the structural blueprint and capabilities of an available tool.

    Acts as the master schema for generating constrained decoding prefixes and
    few-shot prompt context for the Large Language Model.
    """
    name: str
    description: str
    parameters: Dict[str, Parameter]
    returns: Parameter


class TestPrompt(BaseModel):
    """A data wrapper representing a single user evaluation instruction.

    Attributes:
        prompt (str): Unparsed natural language command (e.g., "Fix vowels").
    """
    prompt: str


class ResultItem(BaseModel):
    """The finalized execution payload ready for output serialization.

    Combines the original input instruction with the LLM's force-decoded tool
    choice and extracted semantic parameters.

    Attributes:
        prompt (str): The original natural language instruction evaluated.
        name (str): The validated tool name selected via logit masking.
        parameters (Dict[str, Any]): Parsed arguments mapped to live values.
    """
    prompt: str
    name: str
    parameters: Dict[str, Any]
