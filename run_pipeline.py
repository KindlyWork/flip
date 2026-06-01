#!/usr/bin/env python3
"""
Traffic Demand Prediction System
Gridlock Hackathon 2.0 — Flipkart

Run: python run_pipeline.py
"""

from src.insights import generate_insights
from src.predict import run


def main() -> None:
    print("=" * 60)
    print("Traffic Demand Prediction System")
    print("=" * 60)
    generate_insights()
    run()
    print("Done.")


if __name__ == "__main__":
    main()
