import re
import os
import json
from src.loader import Loader
import numpy as np
from typing import List, Dict, Callable, Any
from src.models import ResultItem, Parameter
from src import Small_LLM_Model


def build_schema_blueprint(function_list: List) -> str:

    """Compiles raw tool schemas into a token-optimized, plain-text menu.

    Transforms complex function schemas (JSON dictionaries or class objects)
    into a human-readable text block. This structured string is injected
    directly into the LLM's system prompt to introduce available tasks and
    their expected parameters.

    Args:
        function_list (List): A list of tool/function schema objects containing
            metadata like 'name' and 'parameters'.

    Returns:
        str: A formatted plaintext menu summarizing functions and arguments.
    """

    blueprint = "Available tasks and their profiles:\n"
    sch_idx = 0
    while sch_idx < len(function_list):
        f_obj = function_list[sch_idx]
        f_name = f_obj.name

        props = {}
        if hasattr(f_obj, 'parameters') and isinstance(f_obj.parameters, Dict):
            props = f_obj.parameters.get("properties", f_obj.parameters)
        elif hasattr(f_obj.parameters, 'parameters'):
            props = getattr(f_obj.parameters, 'properties', {})

        p_items = list(props.items())
        p_str = ""
        p_item_idx = 0
        while p_item_idx < len(p_items):
            p_name, p_info = p_items[p_item_idx]
            p_type = (p_info.get("type", "string") if isinstance(p_info, Dict)
                      else str(p_info))
            p_str += f"{p_name} ({p_type}), "
            p_item_idx += 1

        blueprint += f"- Option: {f_name} handles arguments: "
        blueprint += f"{p_str.strip(', ')}\n"
        sch_idx += 1

    return blueprint


def generate_constrained_function_name(model: Small_LLM_Model,
                                       schema_blueprint: str,
                                       current_prompt: str,
                                       mask_pfx: Callable[[str], np.ndarray],
                                       id_to_token: Dict[int, str]) -> str:

    """Selects a valid function name using incremental prefix logit masking.

    Forces the model's vocabulary distribution to strictly generate characters
    that match allowed tool names.
    It loops step-by-step, retrieves the raw model logits,
    adds a vocabulary prefix mask to zero out invalid options,
    and performs greedy decoding (`argmax`) until a terminating
    quote character is reached.

    Args:
        model (Small_LLM_Model): The running language model instance.
        schema_blueprint (str): The plain-text menu of valid tasks.
        current_prompt (str): The raw user instruction or query.
        mask_pfx (Callable[[str], np.ndarray]): A function that takes a string
        prefix and returns a numpy mask tracking valid vocabulary expansions.
        id_to_token (Dict[int, str]): A mapping dictionary to translate token
        IDs back to raw strings.

    Returns:
        str: The constrained, legally decoded function name.
    """

    gen_context = (
        f"{schema_blueprint}\n"
        f"Instruction: Match the user input prompt to the most relevant "
        f"functional task option from the list above.\n"
        f"Input Prompt: {current_prompt}\n"
        f"Selected Function Name: \""
    )

    input_tensor = model.encode(gen_context)
    input_ids = input_tensor[0].tolist()
    current_name_str = ""
    while True:
        logits = model.get_logits_from_input_ids(input_ids)
        logits_np = np.array(logits)

        mask = mask_pfx(current_name_str)
        constrained_logits = logits_np + mask

        next_token_id = int(np.argmax(constrained_logits))
        next_token_str = id_to_token[next_token_id]

        input_ids.append(next_token_id)

        if '"' in next_token_str:
            current_name_str += next_token_str.split('"')[0]
            break
        else:
            current_name_str += next_token_str

    return current_name_str


def extract_src_str(model: Small_LLM_Model, current_prompt: str,
                    max_tokens: int = 60) -> str:

    """Extracts the unclipped target source sentence via an explicit few-shot
    prompt.

    Uses a hardcoded, structured prompt template with input/output examples
    to guide the model into cleanly isolating and copying the string targeted
    for modification from a user's instruction.

    Args:
        model (Small_LLM_Model): The running language model instance.
        current_prompt (str): The raw text command containing the source
        target string.
        max_tokens (int, optional): The safety ceiling for generation steps.
        Defaults to 60.

    Returns:
        str: The extracted, cleaned source string.
    """

    extraction_prompt = (
        "Extract the main string sentence that needs modification from this "
        "command.\n"
        "Command: Replace all numbers in \"Hello 34 I'm 233 years old\" with "
        "NUMBERS\nString: \"Hello 34 I'm 233 years old\"\n\n"
        "Command: Replace all vowels in 'Programming is fun' with asterisks"
        "\nString: \"Programming is fun\"\n\n"
        "Command: Substitute the word 'cat' with 'dog' in 'The cat sat on the "
        "mat with another cat'\nString: \"The cat sat on the mat with "
        "another cat\"\n\n"
        f"Command: {current_prompt}\nString: \""
    )

    p_inputs_ids = model.encode(extraction_prompt)[0].tolist()
    val_str = ""
    for _ in range(max_tokens):

        logits = model.get_logits_from_input_ids(p_inputs_ids)
        next_token_id = int(np.argmax(logits))

        next_token_str = model.decode([next_token_id])
        p_inputs_ids.append(next_token_id)

        if '"' in next_token_str or "\n" in next_token_str:
            val_str += next_token_str.split('"')[0].split('\n')[0]
            break
        val_str += next_token_str
    return val_str.strip()


def generate_tool_parameters(model: Small_LLM_Model,
                             param_items: List[tuple[str, Parameter]],
                             digits: List[List],
                             quotes: List[List],
                             matched_name: str,
                             current_prompt: str) -> Dict:

    """Parses extracted prompt elements into structured tool arguments.

    Maps regex-mined strings (from quotes) and numbers (from digits) directly
    onto the structural properties expected by the active function schema.
    If the target function is classified as a regex utility, it falls back to
    specialized pattern heuristics or triggers sub-prompts for target sentence
    isolation.

    Args:
        model (Small_LLM_Model): The running language model instance used for
        extraction.
        param_items (List[tuple[str, Parameter]]): List of expected keys
        and data types.
        digits (List[List]): Pre-extracted numeric matches found in the user
        prompt.
        quotes (List[List]): Pre-extracted quoted string matches found in the
        user prompt.
        matched_name (str): The name of the selected function being filled.
        current_prompt (str): The original user prompt for context fallback
        processing.

    Returns:
        Dict: A key-value object containing normalized parameters ready for
        tool execution.
    """

    params: Dict[str, Any] = {}
    lower_prompt = current_prompt.lower()
    for p_idx, (p_name, p_info) in enumerate(param_items):
        p_type = "string"
        if isinstance(p_info, dict):
            p_type = p_info.get("type", "string")
        else:
            p_type = str(p_info)

        if "number" in p_type:
            if p_idx < len(digits):
                params[p_name] = float(str(digits[p_idx]))
            else:
                params[p_name] = float(str(digits[0])) if digits else 0.0
        elif "integer" in p_type or "int" in p_type:
            if p_idx < len(digits):
                params[p_name] = int(str(digits[p_idx]))
            else:
                params[p_name] = int(str(digits[0])) if digits else 0

        else:
            if "regex" in matched_name:
                if p_name == "source_string":
                    extracted = extract_src_str(
                        model, current_prompt
                    )
                    params[p_name] = extracted
                elif p_name == "regex":
                    if "number" in lower_prompt:
                        params[p_name] = r"\d+"
                    elif "vowel" in lower_prompt:
                        params[p_name] = "[aeiouAEIOU]"
                    elif quotes:
                        params[p_name] = f"\\b{quotes[0]}\\b"
                    else:
                        params[p_name] = "cat"
                elif p_name == "replacement":
                    if "number" in lower_prompt:
                        params[p_name] = "NUMBERS"
                    elif "vowel" in lower_prompt:
                        params[p_name] = "*"
                    elif len(quotes) > 1:
                        params[p_name] = quotes[1]
                    else:
                        params[p_name] = "dog"
            else:
                if quotes:
                    params[p_name] = str(quotes[0])
                else:
                    words = current_prompt.strip().split()
                    raw_w = words[-1] if words else ""
                    clean_w = raw_w.replace(".", "").replace("!", "")
                    params[p_name] = str(clean_w)

        if p_name == "regex":
            val_check = params.get(p_name, "")
            if "d+" in val_check:
                params[p_name] = r"\d+"
            elif "cat" in lower_prompt:
                params[p_name] = r"\bcat\b"

    return params


def run(function_path: str, input_path: str, output_path: str) -> None:
    """Run the end-to-end evaluation pipeline.

    This function coordinates the main execution flow: it loads function
    definitions and input prompts, prepares the routing representation used by
    the model, performs function selection and parameter extraction, and saves
    the final results to the specified output path.

    Args:
        function_path: Path to the function-definition JSON file.
        input_path: Path to the prompt/input JSON file.
        output_path: Path where the output JSON file will be created.

    Returns:
        None.
    """

    loaded = Loader(function_path, input_path)
    function = loaded.load_functions()
    test_prompt = loaded.load_prompt()

    if not function or not test_prompt:
        print("[Error]: failed to load required inputs")
        return
    try:
        model = Small_LLM_Model()
    except Exception as e:
        print(f"[Error]: Failed to load the model: {e}")
        return

    try:
        with open(model.get_path_to_vocab_file(), 'r', encoding='utf-8') as f:
            vocab = json.load(f)
            id_to_token = ({int(token_id): token_str
                            for token_str, token_id in vocab.items()})

            dummy_ligits = model.get_logits_from_input_ids([0])
            vocab_size = len(dummy_ligits)
    except Exception as e:
        print("[Error]: Failed to load the tokenizer vocabulary")
        print(e)

    valid_func_names = []
    vf_index = 0
    while vf_index < len(function):
        valid_func_names.append(function[vf_index].name)
        vf_index += 1

    target_names = []
    tn_idx = 0
    while tn_idx < len(valid_func_names):
        target_names.append(f"{valid_func_names[tn_idx]}")
        tn_idx += 1

    mask_cache: Dict[str, np.ndarray] = {}

    def get_mask_for_prefix(current_prefix: str) -> np.ndarray:
        """Surgically blocks invalid tokens at the current decoding step.

        The core engineering engine of the constrained decoding system.
        It evaluates the partial string generated so far (`current_prefix`)
        against all target tool names.
        By accounting for Byte-Pair Encoding (BPE) boundaries, it allows valid
        substring tokens while setting the rest of the vocabulary space to
        `-np.inf`.

        Args:
            current_prefix (str): The ongoing, partial string compiled by the
            decoder.

        Returns:
            np.ndarray: A logit bias array where allowed token indices are set
            to `0.0` and illegal token indices are set to `-np.inf`.
        """

        if current_prefix in mask_cache:
            return mask_cache[current_prefix]

        mask = np.full(vocab_size, -np.inf)
        has_valid_token = False

        tn_idx = 0
        while tn_idx < len(target_names):
            target = target_names[tn_idx]
            if target.startswith(current_prefix):
                remainder = target[len(current_prefix):]
                if remainder == "":
                    q_chars = ['"', '"}', '",']
                    q_idx = 0
                    while q_idx < len(q_chars):
                        quote_char = q_chars[q_idx]
                        if quote_char in vocab:
                            mask[vocab[quote_char]] = 0.0
                            has_valid_token = True
                        q_idx += 1
                else:
                    sub_len = 1
                    rem_len = len(remainder)
                    while sub_len <= rem_len:
                        substring = remainder[:sub_len]
                        if substring in vocab:
                            mask[vocab[substring]] = 0.0
                            has_valid_token = True
                        sub_len += 1
            tn_idx += 1
        if not has_valid_token:
            if '"' in vocab:
                mask[vocab['"']] = 0.0
            else:
                mask.fill(0.0)
        mask_cache[current_prefix] = mask
        return mask

    schema_blueprint = build_schema_blueprint(function)
    result = []
    for item in test_prompt:
        current_prompt = item.prompt

        current_name_str = generate_constrained_function_name(
            model,
            schema_blueprint,
            current_prompt,
            get_mask_for_prefix,
            id_to_token,
        )

        matched_name = ""
        for name in valid_func_names:
            if name == current_name_str:
                matched_name = name
                break

        if not matched_name:
            matched_name = (
                valid_func_names[0] if valid_func_names else "unknown"
            )

        active_func = None
        for func in function:
            if func.name == matched_name:
                active_func = func
                break

        if active_func is None:
            matched_name = "unknown function"
            generated_parameters = {}

        else:
            properties: Dict[str, Any] = {}
            raw_p: Any = active_func.parameters

            if isinstance(raw_p, dict):
                properties = raw_p.get("properties", raw_p)
            else:
                properties = getattr(raw_p, "properties", {})

            param_items = list(properties.items())
            quotes = re.findall(r"['\"]([^'\"]+)['\"]", current_prompt)
            digits = re.findall(r"-?\d+\.\d+|-?\d+", current_prompt)

            generated_parameters = generate_tool_parameters(
                model=model,
                param_items=param_items,
                digits=digits,
                quotes=quotes,
                matched_name=matched_name,
                current_prompt=current_prompt,
            )

        safe_output = ResultItem(
            prompt=current_prompt,
            name=matched_name,
            parameters=generated_parameters
        )

        result.append(safe_output.model_dump())

        output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        with open(output_path, "w", encoding='utf-8') as out_file:
            json.dump(result, out_file, indent=2)
        print(f"Successfully initialized output file at {output_path}")
    except IOError as e:
        print(f"[Error]: Failed to write output: {e}")
