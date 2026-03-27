"""
LESSON 1: What is an LLM? Making your first AI call
=====================================================

An LLM (Large Language Model) is just a program that predicts the next words
given some input text. Think of it like autocomplete on steroids.

You send it text (a "prompt"), it sends back text (a "completion").
That's it. No magic. Just very sophisticated pattern matching.

    You  →  "What is Python?"  →  [LLM]  →  "Python is a programming language..."

We'll use Amazon Bedrock to call Claude, but the concept is the same
for any LLM (GPT, Llama, Gemini, etc.)
"""

import json
import boto3

# Create a Bedrock client — this is how we talk to the AI
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def call_llm(prompt: str) -> str:
    """Send a prompt to the LLM and get a response back. That's all AI is at its core."""

    response = bedrock.invoke_model(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "messages": [
                {"role": "user", "content": prompt}  # ← Your question goes here
            ],
        }),
    )

    result = json.loads(response["body"].read())
    return result["content"][0]["text"]


# --- Try it out ---
if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 1: Your first LLM call")
    print("=" * 60)

    # Simple question
    answer = call_llm("In one sentence, what is artificial intelligence?")
    print(f"\nQ: What is AI?")
    print(f"A: {answer}")

    # The LLM doesn't "know" things — it predicts likely text
    # Ask it something it can't know:
    print(f"\n{'—' * 40}")
    answer2 = call_llm("What will the weather be tomorrow in Seattle?")
    print(f"\nQ: What will the weather be tomorrow?")
    print(f"A: {answer2}")
    print("\n👆 Notice: It can't actually check the weather. It just generates plausible text.")
    print("   This limitation is exactly why we need TOOLS (Lesson 5).")

    print(f"\n{'—' * 40}")
    print("\n✅ KEY TAKEAWAY: An LLM is a text-in, text-out function.")
    print("   It's powerful but has no access to real-time data or actions.")
    print("   Next lesson: How to control its behavior with prompts →")
