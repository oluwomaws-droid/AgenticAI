"""
LESSON 7: A Real Agent — Multiple tools, reasoning, and autonomy
==================================================================

Now let's put it all together into a proper agent that:
  - Has multiple diverse tools (data, math, time)
  - Chains tool calls to solve complex questions
  - Maintains conversation memory
  - Shows its reasoning

This is essentially how tools like Kiro, GitHub Copilot agents,
and enterprise AI assistants work under the hood.

    ┌─────────────────────────────────────────────────┐
    │              THE AGENTIC AI STACK               │
    │                                                 │
    │  ┌───────────┐  System prompt = personality     │
    │  │  PERSONA  │  (Lesson 2)                      │
    │  └─────┬─────┘                                  │
    │        ↓                                        │
    │  ┌───────────┐  Message history = context       │
    │  │  MEMORY   │  (Lesson 4)                      │
    │  └─────┬─────┘                                  │
    │        ↓                                        │
    │  ┌───────────┐  Functions the AI can call       │
    │  │  TOOLS    │  (Lesson 5)                      │
    │  └─────┬─────┘                                  │
    │        ↓                                        │
    │  ┌───────────┐  Think → Act → Observe → Repeat  │
    │  │  LOOP     │  (Lesson 6)                      │
    │  └─────┬─────┘                                  │
    │        ↓                                        │
    │     AGENT                                       │
    └─────────────────────────────────────────────────┘
"""

import json
import datetime
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

# ============================================================
# TOOLS: A realistic set of capabilities
# ============================================================

CASES_DB = [
    {"id": "CASE-001", "subject": "EC2 Instance Rebooted", "severity": "Urgent", "service": "EC2", "account": "account1-production", "created": "2025-12-31", "resolved": "2026-01-10", "owner": "engineer1"},
    {"id": "CASE-002", "subject": "RDS Connection Timeout", "severity": "Urgent", "service": "RDS Proxy", "account": "account2-production", "created": "2025-12-30", "resolved": "2026-03-08", "owner": "engineer1"},
    {"id": "CASE-003", "subject": "EFS Throughput High", "severity": "Urgent", "service": "EFS", "account": "account3-production", "created": "2025-12-30", "resolved": "2026-01-09", "owner": "engineert2"},
    {"id": "CASE-004", "subject": "S3 GuardDuty Finding", "severity": "High", "service": "S3", "account": "account4-production", "created": "2025-12-16", "resolved": "2025-12-20", "owner": "engineer2"},
    {"id": "CASE-005", "subject": "Lambda Memory Limit", "severity": "Low", "service": "Lambda", "account": "account5-innovation", "created": "2025-12-16", "resolved": "2025-12-28", "owner": "engineer3"},
    {"id": "CASE-006", "subject": "EKS Pods Failing", "severity": "Normal", "service": "EKS", "account": "account3-innovation", "created": "2025-12-30", "resolved": "2026-01-10", "owner": "engineer3"},
    {"id": "CASE-007", "subject": "MSK Cluster Stuck in Upgrade", "severity": "Low", "service": "MSK", "account": "account2-non-production", "created": "2025-12-22", "resolved": "2026-01-07", "owner": "engineer4"},
    {"id": "CASE-008", "subject": "Aurora Failover RCA", "severity": "Low", "service": "Aurora", "account": "account2-production", "created": "2025-12-19", "resolved": "2026-01-23", "owner": "engineer4"},
    {"id": "CASE-009", "subject": "IAM Access Key Investigation", "severity": "High", "service": "IAM", "account": "account4-production", "created": "2025-12-16", "resolved": "2025-12-26", "owner": "engineer5"},
    {"id": "CASE-010", "subject": "Bedrock CloudWatch Metrics Missing", "severity": "Normal", "service": "Bedrock", "account": "account3-innovation", "created": "2025-12-16", "resolved": "2026-01-01", "owner": "engineer5"},
]


def search_cases(severity: str = None, service: str = None, account: str = None) -> str:
    """Search and filter support cases."""
    cases = CASES_DB
    if severity:
        cases = [c for c in cases if c["severity"].lower() == severity.lower()]
    if service:
        cases = [c for c in cases if service.lower() in c["service"].lower()]
    if account:
        cases = [c for c in cases if account.lower() in c["account"].lower()]
    return json.dumps(cases, indent=2)


def get_statistics(field: str) -> str:
    """Get aggregated statistics: count by severity, service, account, or owner."""
    counts = {}
    for c in CASES_DB:
        key = c.get(field, "unknown")
        counts[key] = counts.get(key, 0) + 1
    sorted_counts = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
    return json.dumps(sorted_counts, indent=2)


def calculate_resolution_time(case_id: str = None, service: str = None, severity: str = None) -> str:
    """Calculate resolution time in days for a specific case or average by service/severity."""
    if case_id:
        case = next((c for c in CASES_DB if c["id"] == case_id), None)
        if not case:
            return f"Case {case_id} not found"
        days = (datetime.date.fromisoformat(case["resolved"]) - datetime.date.fromisoformat(case["created"])).days
        return f"Case {case_id}: {days} days to resolve"

    cases = CASES_DB
    if service:
        cases = [c for c in cases if service.lower() in c["service"].lower()]
    if severity:
        cases = [c for c in cases if c["severity"].lower() == severity.lower()]
    if not cases:
        return "No matching cases"

    times = [(datetime.date.fromisoformat(c["resolved"]) - datetime.date.fromisoformat(c["created"])).days for c in cases]
    return json.dumps({"avg_days": round(sum(times)/len(times), 1), "min_days": min(times), "max_days": max(times), "case_count": len(times)})


def get_current_date() -> str:
    """Get today's date."""
    return datetime.date.today().isoformat()


TOOL_FUNCTIONS = {
    "search_cases": search_cases,
    "get_statistics": get_statistics,
    "calculate_resolution_time": calculate_resolution_time,
    "get_current_date": get_current_date,
}

TOOLS = [
    {"name": "search_cases", "description": "Search support cases. Filter by severity, service, or account name.", "input_schema": {"type": "object", "properties": {"severity": {"type": "string"}, "service": {"type": "string"}, "account": {"type": "string"}}, "required": []}},
    {"name": "get_statistics", "description": "Get case counts grouped by a field: severity, service, account, or owner", "input_schema": {"type": "object", "properties": {"field": {"type": "string", "enum": ["severity","service","account","owner"]}}, "required": ["field"]}},
    {"name": "calculate_resolution_time", "description": "Calculate resolution time. Provide case_id for one case, or filter by service and/or severity for averages.", "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}, "service": {"type": "string"}, "severity": {"type": "string", "enum": ["Urgent","High","Normal","Low"]}}, "required": []}},
    {"name": "get_current_date", "description": "Get today's date", "input_schema": {"type": "object", "properties": {}, "required": []}},
]

SYSTEM_PROMPT = """You are an expert support operations analyst agent. You help teams understand their support case data.

You have tools to search cases, get statistics, and calculate resolution times. Use them to give accurate, data-driven answers.

When answering:
- Always use tools to get real data — never guess
- If a question needs multiple data points, call multiple tools
- Show your reasoning briefly
- Be concise and actionable"""


# ============================================================
# THE FULL AGENT
# ============================================================

class Agent:
    """A complete agent with memory, tools, and an autonomous loop."""

    def __init__(self):
        self.messages = []  # Conversation memory

    def run(self, user_input: str) -> str:
        print(f"\n{'=' * 55}")
        print(f"🧑 You: {user_input}")
        print(f"{'=' * 55}")

        self.messages.append({"role": "user", "content": user_input})
        step = 0

        while step < 10:
            step += 1

            response = bedrock.invoke_model(
                modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 2048,
                    "system": SYSTEM_PROMPT,
                    "tools": TOOLS,
                    "messages": self.messages,
                }),
            )
            result = json.loads(response["body"].read())

            # Done — extract final answer
            if result["stop_reason"] == "end_turn":
                text_parts = [b["text"] for b in result["content"] if b["type"] == "text"]
                final = "\n".join(text_parts)
                self.messages.append({"role": "assistant", "content": result["content"]})
                print(f"\n🤖 Agent ({step} step{'s' if step > 1 else ''}):\n{final}")
                return final

            # Tool calls needed
            self.messages.append({"role": "assistant", "content": result["content"]})
            tool_results = []

            for block in result["content"]:
                if block["type"] == "tool_use":
                    name, args = block["name"], block["input"]
                    print(f"   🔧 Step {step}: {name}({json.dumps(args)})")
                    output = TOOL_FUNCTIONS[name](**args)
                    print(f"      → {output[:120]}{'...' if len(output) > 120 else ''}")
                    tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": output})

            self.messages.append({"role": "user", "content": tool_results})

        return "Reached max steps."


if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 7: The Full Agent")
    print("=" * 60)
    print("\nThis agent has memory, tools, and autonomous reasoning.")
    print("Watch how it chains multiple tool calls to answer complex questions.\n")

    agent = Agent()

    # Progressively harder questions
    agent.run("Give me a quick overview of our case distribution by severity.")

    agent.run("Which service takes the longest to resolve? Show me the numbers.")

    # This one requires the agent to remember the previous context
    agent.run("For that slowest service, show me the actual cases.")

    # Complex multi-step reasoning
    agent.run("Compare production vs non-production accounts. Which has more urgent cases and worse resolution times?")

    print(f"\n{'=' * 60}")
    print("🎓 CONGRATULATIONS! You've learned the core concepts of Agentic AI:")
    print(f"{'=' * 60}")
    print("""
    Lesson 1: LLMs are text-in, text-out functions
    Lesson 2: System prompts control AI behavior
    Lesson 3: AI can return structured data (JSON)
    Lesson 4: Memory = you managing a message list
    Lesson 5: Tools = AI requesting YOUR code to run
    Lesson 6: Agent loop = Think → Act → Observe → Repeat
    Lesson 7: Put it all together = a real agent

    Every AI agent (Kiro, Copilot, custom agents) uses these same patterns.
    The difference is just the tools, prompts, and scale.
    """)
