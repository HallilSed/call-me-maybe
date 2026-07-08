import json
from src.models import FunctionDefinition, TestPrompt
import sys
from typing import Dict, List, Optional, Any, cast


class Loader:

    """
    A secure factory class for deserializing JSON configurations into models.

    Handles the loading and validation of raw JSON files, converting them into
    structured data models while providing defensive fallback error handling.
    """

    def __init__(self, path: str, prompt: str) -> None:
        """init the Loader with configuration file path"""

        self.path = path
        self.prompt = prompt

    def load_json_file(self) -> Optional[List[Dict[str, Any]]]:
        """Load and parse a JSON configuration file from disk.

        Returns:
            A list of dictionaries containing the parsed JSON data if loading
            and parsing succeed. Returns None when no valid data can be loaded.
        """

        try:
            with open(self.path, "r") as f:
                return cast(List[Dict[str, Any]], json.load(f))

        except FileNotFoundError as e:
            print(e)
            return None

        except json.JSONDecodeError as e:
            print("[Error]: Invalid json file ", e)
            return None

    def load_functions(self) -> Optional[List[FunctionDefinition]]:
        """Load function definitions from the configured JSON source.

        Deserializes raw JSON schema entries into 'FunctionDefinition'
        instances.

        Returns:
            A list of ``FunctionDefinition`` instances if loading and
            deserialization succeed. Returns None if the source cannot
            be loaded, contains invalid data, or cannot be converted
            into valid function definitions.
        """

        try:
            raw = self.load_json_file()
            if raw is None:
                return None
            if any(item.get("name") == "" for item in raw):
                print("[Error]: Empty name detected.", end=" ")
                print("we can not call an empty function name")
                return None

            seen = set()
            for item in raw:
                name = item.get("name")
                if name in seen:
                    print("[Error]: Duplicated name detected")
                    return None
                seen.add(name)

            return [FunctionDefinition(**items) for items in raw]

        except SystemExit:
            raise
        except Exception as e:
            print(f"[Error]: {e}")
            sys.exit()

    def load_prompt(self) -> Optional[List[TestPrompt]]:
        """Load evaluation prompts from the configured JSON source.

        Reads and deserializes raw prompt entries into ``TestPrompt`` model
        instances.

        Returns:
            A list of ``TestPrompt`` instances if loading and deserialization
            succeed. Returns None if the source cannot be loaded, contains
            invalid data, or cannot be converted into valid prompt models.
        """

        try:
            with open(self.prompt, "r") as f:
                prompt = json.load(f)
            if prompt is None:
                return None
            if any(item.get("prompt") == "" for item in prompt):
                print("[Error]: Empty prompt detected.")
                return None
            return [TestPrompt(**items) for items in prompt]

        except SystemExit:
            raise
        except Exception as e:
            print(f"[Error]: {e}")
            return None
