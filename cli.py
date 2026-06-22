#!/usr/bin/env python
"""CloudSync AI Support Agent — Command Line Interface"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from src.agent import SupportAgent


def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  CloudSync AI Support Agent — CLI Mode")
    print("=" * 60)
    print("Type your message and press Enter. Type 'quit' to exit.\n")

    agent = SupportAgent(api_key=api_key)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        try:
            result = agent.chat(user_input)
        except Exception as exc:
            print(f"Error: {exc}\n")
            continue

        print(f"\nAgent [{result['persona_label']} | {result['sentiment_label']} | "
              f"Confidence: {result['confidence_scores']['label']}]:")
        print(result["response"])

        if result.get("escalated"):
            print(f"\n⚠️  ESCALATED: {result['escalation_reason']}")

        print()


if __name__ == "__main__":
    main()
