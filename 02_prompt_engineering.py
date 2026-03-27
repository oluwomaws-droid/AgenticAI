"""
LESSON 2: Prompt Engineering — Shaping AI behavior
====================================================

The same LLM can act completely differently based on HOW you ask.
This is "prompt engineering" — crafting instructions to get the output you want.

Two key concepts:
  - SYSTEM prompt: Sets the AI's personality/role (invisible to the "user")
  - USER prompt: The actual question or task

Think of it like hiring someone:
  - System prompt = the job description
  - User prompt = the task you give them

    System: "You are a pirate"  +  User: "Tell me about Python"
    → "Arrr, Python be a fine language for codin' on the high seas!"
"""

import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def call_llm(user_prompt: str, system_prompt: str = None) -> str:
    """Now with an optional system prompt to control behavior."""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": user_prompt}],
    }

    # System prompt is separate — it's the AI's "instructions"
    if system_prompt:
        body["system"] = system_prompt

    response = bedrock.invoke_model(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    result = json.loads(response["body"].read())
    return result["content"][0]["text"]


if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 2: Prompt Engineering")
    print("=" * 60)

    question = "Explain what a variable is in programming."

    # --- Same question, different system prompts ---

    # 1. No system prompt (default behavior)
    print("\n🔹 No system prompt (default):")
    print(call_llm(question))

    print(f"\n{'—' * 40}")

    # 2. Expert teacher
    print("\n🔹 System: 'You are a teacher for 5-year-olds. Use simple analogies.'")
    print(call_llm(question, "You are a teacher for 5-year-olds. Use simple analogies. Keep it to 2 sentences."))

    print(f"\n{'—' * 40}")

    # 3. Sarcastic developer
    print("\n🔹 System: 'You are a sarcastic senior developer. Be brief.'")
    print(call_llm(question, "You are a sarcastic senior developer. Be brief. Max 2 sentences."))

    print(f"\n{'—' * 40}")

    # 4. This is how real apps work — the system prompt is the "secret sauce"
    print("\n🔹 System: 'You are a support case analyst. Only discuss support metrics.'")
    answer = call_llm(
        "What's a good recipe for pasta?",
        "You are a support case analyst. You ONLY discuss support case metrics and trends. "
        "If asked about anything else, politely decline. One sentence max."
    )
    print(answer)
    print("\n👆 The system prompt constrained the AI to stay on topic.")

    print(f"\n{'—' * 40}")
    print("\n✅ KEY TAKEAWAY: System prompts are how you build AI 'characters' or 'roles'.")
    print("   Every AI chatbot, copilot, and agent starts with a carefully crafted system prompt.")
    print("   Next lesson: Getting structured data back (not just free text) →")
