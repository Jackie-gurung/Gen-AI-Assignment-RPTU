import os
import json
import time
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# Initialize DeepSeek client using OpenAI-compatible SDK
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"
)

MODEL_NAME = "deepseek-flash"
MAX_TOKENS = 8000
REQUIRED_KEYS = ["conflicting_claim", "conflict_type", "explanation"]

# Conflict types table definitions required by the prompt templates

CONFLICT_TYPE_DEFINITIONS = {
    "contradictory_results": "The studies report opposing findings for the same question.",
    "methodological_disagreement": "Differences in methods, data, or experimental setups lead to different conclusions.",
    "replication_failure": "A later study cannot reproduce a result reported by an earlier study.",
    "definition_scope_mismatch": "The apparent conflict comes from different definitions, populations, or conditions.",
    "effect_size_disagreement": "Both studies find an effect in the same direction but estimate very different magnitudes.",
    "outdated_information": "A claim from an earlier paper is challenged by more recent evidence.",
}


def load_paper_text(filepath):
    """Reads the abstract or section text from a file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()


def call_model(prompt):
    """
    Calls the model with 3 attempts and exponential backoff.
    Validates that the output is valid JSON and contains all required keys.
    Returns the parsed dictionary.
    """
    attempts = 3
    backoff_factor = 2

    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )
            raw_content = response.choices[0].message.content

            # Parse and validate JSON structure
            parsed_obj = json.loads(raw_content)
            for key in REQUIRED_KEYS:
                if key not in parsed_obj:
                    raise ValueError(f"Missing required key in JSON response: '{key}'")

            return parsed_obj

        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt == attempts:
                raise RuntimeError(
                    f"Failed to get valid JSON response after {attempts} attempts."
                ) from e
            sleep_time = backoff_factor ** (attempt - 1)
            time.sleep(sleep_time)


def build_prompt(template_path, text_a, text_b):
    """Loads a prompt template file and populates the placeholder tags."""
    template_content = load_paper_text(template_path)

    # Convert the dictionary into a formatted string block
    definitions_str = "\n".join(
        f"- {key}: {desc}" for key, desc in CONFLICT_TYPE_DEFINITIONS.items()
    )

    # Replace placeholders defined in the prompt files
    prompt = template_content.replace("<<TYPE_DEFINITIONS>>", definitions_str)
    prompt = prompt.replace("<<PAPER_A>>", text_a)
    prompt = prompt.replace("<<PAPER_B>>", text_b)

    return prompt


def run_evaluation():
    # Ensure root-level outputs directory exists
    os.makedirs("outputs", exist_ok=True)

    pairs = ["pair1", "pair2", "pair3"]
    strat1_template = os.path.join(
        "prompts", "strategy1.txt"
    )  # few-shot instruction prompt
    strat2_template = os.path.join(
        "prompts", "strategy2.txt"
    )  # zero-shot instruction prompt

    for pair in pairs:
        path_a = os.path.join("data", "papers", f"{pair}_a.txt")
        path_b = os.path.join("data", "papers", f"{pair}_b.txt")

        if not os.path.exists(path_a) or not os.path.exists(path_b):
            print(f"Skipping {pair}: Text files not found in data/papers/")
            continue

        print(f"Processing {pair}...")
        text_a = load_paper_text(path_a)
        text_b = load_paper_text(path_b)

        # --- Run Strategy 1 ---
        try:
            prompt1 = build_prompt(strat1_template, text_a, text_b)
            parsed_obj_1 = call_model(prompt1)
            out_path_1 = os.path.join("outputs", f"{pair}_strat1.json")
            with open(out_path_1, "w", encoding="utf-8") as f:
                json.dump(parsed_obj_1, f, indent=2, ensure_ascii=False)
            print(f"Saved {out_path_1}")
        except Exception as e:
            print(f"Error in Strategy 1 for {pair}: {e}")

        # --- Run Strategy 2 ---
        try:
            prompt2 = build_prompt(strat2_template, text_a, text_b)
            parsed_obj_2 = call_model(prompt2)
            out_path_2 = os.path.join("outputs", f"{pair}_strat2.json")
            with open(out_path_2, "w", encoding="utf-8") as f:
                json.dump(parsed_obj_2, f, indent=2, ensure_ascii=False)
            print(f"Saved {out_path_2}")
        except Exception as e:
            print(f"Error in Strategy 2 for {pair}: {e}")

    print("All prompting strategies executed successfully and saved to outputs/!")


if __name__ == "__main__":
    run_evaluation()
