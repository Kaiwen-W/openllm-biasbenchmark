import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ELM_API_KEY = os.getenv("ELM_API_KEY")

client = OpenAI(base_url="https://elm.edina.ac.uk/api/v1", api_key=ELM_API_KEY)
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": "Write a python script which calculates the nth fibonacci number.",
        }
    ],
    stream=False,
)


print(f"Model: {response.model}")
print(f"Response: {response.choices[0].message.content}")

if response.usage:
    print(f"Tokens used: {response.usage.prompt_tokens} prompt + ")
    f"{response.usage.completion_tokens} completion = "
    f"{response.usage.total_tokens} total"
