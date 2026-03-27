"""
LESSON 5: Tools — Letting AI call functions
=============================================

This is where it gets interesting. Remember Lesson 1?
The AI couldn't check the weather because it's just a text predictor.

TOOLS solve this. Here's the idea:

  1. You DESCRIBE functions to the AI (name, parameters, what they do)
  2. The AI decides WHEN to call them based on the user's question
  3. The AI outputs a "tool call" instead of text
  4. YOUR CODE executes the function and sends the result back
  5. The AI uses the result to form its final answer

    User: "How many urgent cases do we have?"
         ↓
    AI thinks: "I need the get_case_stats tool"
         ↓
    AI outputs: tool_call(name="get_case_stats", args={"severity": "Urgent"})
         ↓
    YOUR CODE runs get_case_stats("Urgent") → returns 5
         ↓
    AI receives result → "You have 5 urgent cases."

The AI NEVER runs code. It just ASKS you to run it. You're the executor.
"""

import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

# ============================================================
# STEP 1: Define real functions the AI can use
# ============================================================

# Fake data simulating our support cases
CASES_DB = [
    {"id": 1, "subject": "EC2 Instance Rebooted", "severity": "Urgent", "service": "EC2", "days_to_resolve": 10},
    {"id": 2, "subject": "RDS Connection Timeout", "severity": "Urgent", "service": "RDS", "days_to_resolve": 68},
    {"id": 3, "subject": "S3 Permission Denied", "severity": "High", "service": "S3", "days_to_resolve": 1},
    {"id": 4, "subject": "Lambda Memory Limit", "severity": "Low", "service": "Lambda", "days_to_resolve": 12},
    {"id": 5, "subject": "EFS Throughput Issue", "severity": "High", "service": "EFS", "days_to_resolve": 20},
    {"id": 6, "subject": "EKS Pods Failing", "severity": "Normal", "service": "EKS", "days_to_resolve": 11},
]


def get_case_count(severity: str = None) -> str:
    """Count cases, optionally filtered by severity."""
    if severity:
        count = sum(1 for c in CASES_DB if c["severity"].lower() == severity.lower())
        return f"{count} cases with severity '{severity}'"
    return f"{len(CASES_DB)} total cases"


def get_avg_resolution(service: str = None, severity: str = None) -> str:
    """Get average resolution time in days."""
    cases = CASES_DB
    if service:
        cases = [c for c in cases if c["service"].lower() == service.lower()]
    if severity:
        cases = [c for c in cases if c["severity"].lower() == severity.lower()]
    if not cases:
        return f"No matching cases found"
    avg = sum(c["days_to_resolve"] for c in cases) / len(cases)
    parts = [f"service={service}" if service else None, f"severity={severity}" if severity else None]
    label = " for " + ", ".join(p for p in parts if p) if any(parts) else ""
    return f"{avg:.1f} days average resolution{label}"


def list_cases(severity: str = None) -> str:
    """List case subjects, optionally filtered."""
    cases = CASES_DB
    if severity:
        cases = [c for c in cases if c["severity"].lower() == severity.lower()]
    return json.dumps([{"subject": c["subject"], "severity": c["severity"], "service": c["service"]} for c in cases])


# Map function names to actual functions
TOOL_FUNCTIONS = {
    "get_case_count": get_case_count,
    "get_avg_resolution": get_avg_resolution,
    "list_cases": list_cases,
}

# ============================================================
# STEP 2: Describe the tools to the AI (this is the "menu")
# ============================================================

TOOLS = [
    {
        "name": "get_case_count",
        "description": "Count support cases, optionally filtered by severity level",
        "input_schema": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "description": "Filter by: Urgent, High, Normal, or Low", "enum": ["Urgent", "High", "Normal", "Low"]}
            },
            "required": [],
        },
    },
    {
        "name": "get_avg_resolution",
        "description": "Get the average resolution time in days, optionally filtered by service and/or severity",
        "input_schema": {
            "type": "object",
            "properties": {
                "service": {"type": "string", "description": "AWS service name like EC2, RDS, S3, Lambda, EFS, EKS"},
                "severity": {"type": "string", "description": "Filter by severity level", "enum": ["Urgent", "High", "Normal", "Low"]}
            },
            "required": [],
        },
    },
    {
        "name": "list_cases",
        "description": "List support cases with their details, optionally filtered by severity",
        "input_schema": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "description": "Filter by severity level"}
            },
            "required": [],
        },
    },
]


# ============================================================
# STEP 3: Send a question and handle tool calls
# ============================================================

def ask_with_tools(question: str) -> str:
    """Ask a question. If the AI wants to use a tool, execute it and return the final answer."""

    print(f"\n🧑 User: {question}")

    # First call — AI decides if it needs a tool
    response = bedrock.invoke_model(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "system": "You are a support case analyst. Use the provided tools to answer questions about support cases. Be concise.",
            "tools": TOOLS,  # ← Give the AI the "menu" of available tools
            "messages": [{"role": "user", "content": question}],
        }),
    )
    result = json.loads(response["body"].read())

    # Check if the AI wants to use a tool
    if result["stop_reason"] == "tool_use":
        # Find the tool call in the response
        tool_block = next(b for b in result["content"] if b["type"] == "tool_use")
        tool_name = tool_block["name"]
        tool_args = tool_block["input"]

        print(f"   🔧 AI wants to call: {tool_name}({tool_args})")

        # YOUR CODE executes the function — not the AI!
        func = TOOL_FUNCTIONS[tool_name]
        tool_result = func(**tool_args)

        print(f"   📊 Tool returned: {tool_result}")

        # Send the result back to the AI for a final answer
        response2 = bedrock.invoke_model(
            modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1024,
                "system": "You are a support case analyst. Be concise.",
                "tools": TOOLS,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": result["content"]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_block["id"], "content": tool_result}]},
                ],
            }),
        )
        result2 = json.loads(response2["body"].read())
        final = next(b["text"] for b in result2["content"] if b["type"] == "text")
    else:
        # AI answered directly without tools
        final = next(b["text"] for b in result["content"] if b["type"] == "text")

    print(f"   🤖 AI: {final}")
    return final


if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 5: Tools — AI calling your functions")
    print("=" * 60)

    # Questions that need tools
    ask_with_tools("How many urgent cases do we have?")
    ask_with_tools("What's the average resolution time for RDS cases?")
    ask_with_tools("List all high severity cases")

    # Question that doesn't need tools
    ask_with_tools("What does SLA stand for?")

    print(f"\n{'—' * 40}")
    print("\n✅ KEY TAKEAWAY: Tools let AI interact with the real world through YOUR functions.")
    print("   The AI decides WHAT to call. Your code decides HOW to execute it.")
    print("   Next lesson: The agent loop — chaining multiple tool calls automatically →")
