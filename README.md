# Learn Agentic AI by Building One — A Hands-On Guide

You've probably heard the term "agentic AI" thrown around a lot lately. AI agents that can reason, use tools, and take actions autonomously. It sounds complex, but the core ideas are surprisingly simple once you see them in code.

This guide breaks down agentic AI into 7 progressive lessons, each one a runnable Python script. No frameworks, no abstractions — just raw API calls so you can see exactly what's happening under the hood. By the end, you'll have built a working AI agent from scratch and understood every piece of the stack.

## Who is this for?

Anyone curious about how AI agents actually work. You don't need ML experience. If you can read Python and have used an API before, you're good.

## What you'll build

Starting from a single API call, you'll progressively layer on concepts until you have a fully autonomous agent that can reason through multi-step problems, call tools, and maintain conversation context — the same patterns used by tools like Kiro, GitHub Copilot, and enterprise AI assistants.

## Prerequisites

```bash
pip install boto3
```

You'll need AWS credentials configured with access to Amazon Bedrock (Claude). The scripts use `us-east-1` by default.

## The Lessons

| # | File | What you'll learn |
|---|------|-------------------|
| 1 | `01_basic_llm_call.py` | An LLM is just a text-in, text-out function. Make your first call and see what it can and can't do. |
| 2 | `02_prompt_engineering.py` | The same model behaves completely differently based on how you ask. System prompts are the secret sauce behind every AI product. |
| 3 | `03_structured_output.py` | AI doesn't have to return paragraphs. Teach it to return JSON so you can use it as a smart function inside your code. |
| 4 | `04_memory_conversation.py` | LLMs are stateless — they forget everything between calls. "Memory" is just you sending the full conversation history each time. |
| 5 | `05_tools_concept.py` | The big unlock. Describe your functions to the AI, and it decides when to call them. The AI never runs code — it asks you to. |
| 6 | `06_agent_loop.py` | The agent loop: Think → Act → Observe → Repeat. This is the pattern that turns a chatbot into an agent. |
| 7 | `07_multi_tool_agent.py` | Put it all together. A real agent with multiple tools, conversation memory, and autonomous multi-step reasoning. |

## How to use this

Run them in order. Each script is self-contained with detailed comments explaining every concept:

```bash
cd learn-agentic-ai
python 01_basic_llm_call.py
```

Read the code, run it, tweak it. The comments are written to be read top-to-bottom like an article — the code is the explanation.

## The big picture

Every AI agent in the world — from simple chatbots to autonomous coding assistants — is built from the same five building blocks:

```
┌─────────────────────────────────────────────────┐
│              THE AGENTIC AI STACK                │
│                                                 │
│  PERSONA    →  System prompt shapes behavior    │
│  MEMORY     →  Conversation history as context  │
│  STRUCTURE  →  JSON output for app integration  │
│  TOOLS      →  Functions the AI can request     │
│  LOOP       →  Think → Act → Observe → Repeat   │
│                                                 │
│  Combine them all = an AGENT                    │
└─────────────────────────────────────────────────┘
```

The difference between products is just the tools, the prompts, and the scale. The patterns are the same. Once you see them, you can't unsee them.
