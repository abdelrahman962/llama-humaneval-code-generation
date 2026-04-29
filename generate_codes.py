import os
import difflib
import pandas as pd
import requests

MODEL_NAME = "llama3.1:8b"
DATASET_PATH = "humaneval.csv"
OUTPUT_DIR = "generated"
RESULTS_PATH = "results.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# function generate_code to Send the prompt to the local Llama model via Ollama API
# Then generate python cod
def generate_code(prompt_text):
    # Local Ollama API endpoint
    url = "http://localhost:11434/api/generate"

    # Prompt template sent to the LLM
    full_prompt = (
        "You are a Python coding assistant.\n"
        "Complete the function exactly as specified.\n"
        "Return only valid Python code.\n"
        "Do not add explanations.\n"
        "Do not add markdown fences.\n"
        "Do not change the function name or signature.\n\n"
        + prompt_text
    )
    # Data sent to the Ollama API
    payload = {
        "model": MODEL_NAME,
        "prompt": full_prompt,
        "stream": False
    }

    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()
    # Return the generated text from the model
    return response.json()["response"]

# Remove extra(Markdown) formatting  that the LLM might produce.
# For Example:
# ```python
# def add(a,b):
#     return a+b
# ```
# This function removes the ``` markers.
def remove_extra_formatting(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

        text = "\n".join(lines)

    return text.strip()

# Run the HumanEval test cases on the generated function
# then determine whether it passes or fails.
def run_test(generated_code, test_code, entry_point):
    # acts like a temporary Python environment
    temp_environment = {}

    try:
        # Load test code
        exec(generated_code, temp_environment)
        # Load test code
        exec(test_code, temp_environment)
        # If the expected function name does not exist → fail
        if entry_point not in temp_environment:
            return "fail"
        
        # If the test function is missing → fail
        if "check" not in temp_environment:
            return "fail"
        
        # Run the test function:
        temp_environment["check"](temp_environment[entry_point])

        return "pass"

    except Exception:
        return "fail"


def main():
    df = pd.read_csv(DATASET_PATH)
    # Selct random problems(10 problems)
    selected = df.sample(n=10, random_state=42)
    print("Task IDs:", selected["task_id"].tolist())

    results = []

    for _, row in selected.iterrows():
        task_id = row["task_id"]
        prompt = row["prompt"]
        reference = row["canonical_solution"]
        test_code = row["test"]
        entry_point = row["entry_point"]

        print("Generating:", task_id)

        generated_code = generate_code(prompt)
        generated_code = remove_extra_formatting(generated_code)

        safe_task_id = str(task_id).replace("/", "_").replace("\\", "_")
        file_path = f"{OUTPUT_DIR}/llm_{safe_task_id}.py"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(generated_code)

        score = difflib.SequenceMatcher(None, reference, generated_code).ratio()
        status = run_test(generated_code, test_code, entry_point)

        results.append({
            "task_id": task_id,
            "similarity_score": score,
            "pass_fail": status
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nFinal results:")
    print(results_df)


if __name__ == "__main__":
    main()