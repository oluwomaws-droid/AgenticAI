"""Shared helper used across lessons."""

import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def call_llm_simple(prompt: str) -> str:
    response = bedrock.invoke_model(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": prompt}],
        }),
    )
    result = json.loads(response["body"].read())
    return result["content"][0]["text"]
