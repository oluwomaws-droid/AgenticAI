"""
LESSON 4: Memory — Giving AI conversation history
===================================================

By default, each LLM call is STATELESS. The AI has no memory.
If you ask "What's my name?" it has no idea — every call starts fresh.

To create a "conversation", YOU manage the history by sending all
previous messages with each new call:

    Call 1: messages = [{user: "I'm Alice"}]
    Call 2: messages = [{user: "I'm Alice"}, {assistant: "Hi Alice!"}, {user: "What's my name?"}]

The AI doesn't "remember" — you're just giving it the full script each time.
This is how ChatGPT, and every AI chatbot works.

    ┌─────────────────────────────────────┐
    │  Your code manages the history      │
    │  [msg1, msg2, msg3, ...] → LLM      │
    │  LLM sees ALL messages each time    │
    └─────────────────────────────────────┘
"""

import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


class Conversation:
    """A simple conversation manager — this IS the 'memory'."""

    def __init__(self, system_prompt: str = None):
        self.system = system_prompt
        self.messages = []  # ← This list IS the memory

    def say(self, user_message: str) -> str:
        # Add the user's message to history
        self.messages.append({"role": "user", "content": user_message})

        # Send the ENTIRE history to the LLM
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "messages": self.messages,  # ← All messages, every time
        }
        if self.system:
            body["system"] = self.system

        response = bedrock.invoke_model(
            modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        result = json.loads(response["body"].read())
        assistant_reply = result["content"][0]["text"]

        # Add the AI's reply to history too
        self.messages.append({"role": "assistant", "content": assistant_reply})

        return assistant_reply


if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 4: Conversation Memory")
    print("=" * 60)

    # --- Demo 1: WITHOUT memory (each call is isolated) ---
    print("\n🔴 WITHOUT memory (separate calls):")
    from lesson_helpers import call_llm_simple
    print(f"  Call 1: {call_llm_simple('My favorite color is blue. Remember that.')}")
    print(f"  Call 2: {call_llm_simple('What is my favorite color?')}")
    print("  👆 It doesn't know! Each call is independent.\n")

    # --- Demo 2: WITH memory (conversation history) ---
    print("🟢 WITH memory (conversation history):")
    chat = Conversation("You are a helpful assistant. Keep responses to 1 sentence.")

    exchanges = [
        "My name is Alex and I work on the cloud infrastructure team.",
        "My team handles about 30 support cases per month.",
        "What's my name and what does my team do?",  # ← Can it remember?
        "How many cases did I say we handle?",        # ← And this?
    ]

    for msg in exchanges:
        reply = chat.say(msg)
        print(f"  You: {msg}")
        print(f"  AI:  {reply}\n")

    print(f"{'—' * 40}")
    print(f"\n📊 Messages in history: {len(chat.messages)}")
    print("   Each call sent ALL previous messages to the LLM.")

    print(f"\n{'—' * 40}")
    print("\n✅ KEY TAKEAWAY: AI has no built-in memory. YOU manage it as a message list.")
    print("   Longer conversations = more tokens = more cost and latency.")
    print("   Next lesson: The big one — giving AI the ability to use TOOLS →")
