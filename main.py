import os

from datetime import datetime

from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OllamaModel(
    "qwen3:4b",
    provider=OllamaProvider(base_url="http://localhost:11434/v1"),
)

def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    if not set(expression) <= set("0123456789+-*/(). "):    
        return "Invalid expression"
    try:
        return str(eval(expression))
    except Exception:
        return "Invalid expression"


def list_files(path: str = ".") -> list[str]:
    """List files in a directory."""
    return os.listdir(path)


def read_file(path: str) -> str:
    """Read the contents of a text file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_note(text: str, filename: str = "notes.txt") -> str:
    """Save a note to a text file."""
    with open(filename, "a", encoding="utf-8") as f:
        f.write(text + "\n")

    return f"Saved note to {filename}"

agent = Agent(
    model=model,
    tools=[get_current_time, calculate, list_files, read_file, save_note],
    instructions=("You are a helpful assistant. Answer the user's questions as best as you can."
                  " Your answers should be short and friendly."
                  " Use tools if needed.")

)

def main():
    print("Enter your prompt: ")
    message_history = []
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        result = agent.run_sync(user_input, message_history=message_history)
        message_history = result.all_messages()
        print(f"AI: {result.output}")

if __name__ == "__main__":
    main()