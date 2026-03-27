"""
LESSON 3: Structured Output — Getting JSON from AI
====================================================

Free text is great for chatting, but apps need structured data.
If you want the AI to fill a form, update a database, or drive UI —
you need it to return JSON, not paragraphs.

The trick: Tell the AI exactly what format you want in the prompt.

    "Return JSON with keys: sentiment, confidence, summary"
    → {"sentiment": "positive", "confidence": 0.92, "summary": "..."}

This is the bridge between "AI as a chatbot" and "AI as a backend service."
"""

import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def call_llm(user_prompt: str, system_prompt: str = None) -> str:
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": user_prompt}],
    }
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


def analyze_case(case_subject: str) -> dict:
    """Use AI to analyze a support case and return structured data."""

    system = """You are a support case classifier. Given a case subject, return ONLY valid JSON:
{
  "category": "one of: compute, database, storage, networking, security, ai_ml, other",
  "urgency": "one of: critical, high, medium, low",
  "likely_root_cause": "brief one-line guess",
  "recommended_team": "which team should handle this"
}
Return ONLY the JSON object. No other text."""

    response = call_llm(f"Classify this support case: {case_subject}", system)

    # Parse the JSON from the AI's response
    # Strip markdown code fences if present
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]

    return json.loads(cleaned)


if __name__ == "__main__":
    print("=" * 60)
    print("LESSON 3: Structured Output")
    print("=" * 60)

    # Real case subjects from our dashboard data
    test_cases = [
        "Issue with EC2 Instance - Rebooted",
        "RDS Timed-out waiting to acquire database connection",
        "EFS Throughput Utilization is high",
        "GuardDuty - S3 Finding - Exfiltration:S3/AnomalousBehavior",
    ]

    for subject in test_cases:
        print(f"\n📋 Case: {subject}")
        result = analyze_case(subject)
        print(f"   Category:    {result['category']}")
        print(f"   Urgency:     {result['urgency']}")
        print(f"   Root cause:  {result['likely_root_cause']}")
        print(f"   Team:        {result['recommended_team']}")

    print(f"\n{'—' * 40}")
    print("\n✅ KEY TAKEAWAY: AI can return structured data, not just chat text.")
    print("   This lets you use AI as a 'smart function' inside your code.")
    print("   Next lesson: Giving AI memory so it remembers the conversation →")
