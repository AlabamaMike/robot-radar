"""
Command-line interface for Robot Radar
"""

import argparse
import sys
from pathlib import Path
from .detector import LLMDetector


def format_output(result: dict, verbose: bool = False) -> str:
    """Format the analysis result for display."""
    if 'error' in result:
        return f"❌ Error: {result['error']}"

    output = []
    output.append("=" * 60)
    output.append("🤖 Robot Radar - LLM Detection Analysis")
    output.append("=" * 60)
    output.append("")

    # Main results
    probability = result['probability']
    verdict = result['verdict']
    confidence = result['confidence']

    # Color coding based on probability
    if probability < 40:
        indicator = "🟢"
    elif probability < 60:
        indicator = "🟡"
    else:
        indicator = "🔴"

    output.append(f"{indicator} AI Probability: {probability}%")
    output.append(f"   Verdict: {verdict.replace('_', ' ')}")
    output.append(f"   Confidence: {confidence}")
    output.append("")

    # Text statistics
    output.append(f"📊 Text Statistics:")
    output.append(f"   Total characters: {result['text_length']:,}")
    output.append(f"   Total words: {result['word_count']:,}")
    output.append("")

    # Interpretation
    output.append("💡 Interpretation:")
    if probability < 20:
        output.append("   This text appears to be human-written.")
    elif probability < 40:
        output.append("   This text likely has human characteristics.")
    elif probability < 60:
        output.append("   This text shows mixed characteristics - unclear origin.")
    elif probability < 80:
        output.append("   This text likely has AI-generated characteristics.")
    else:
        output.append("   This text appears to be AI-generated.")
    output.append("")

    # Detailed metrics if verbose
    if verbose and 'metrics' in result:
        output.append("🔍 Detailed Metrics:")
        for metric, score in result['metrics'].items():
            bar_length = int(score / 5)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            output.append(f"   {metric:20s}: {bar} {score:.1f}%")
        output.append("")

    output.append("=" * 60)
    output.append("⚠️  Note: This is a probabilistic assessment, not a definitive")
    output.append("   determination. Results should be interpreted with caution.")
    output.append("=" * 60)

    return "\n".join(output)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Robot Radar - Detect AI-generated text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s analyze --text "Your text here..."
  %(prog)s analyze path/to/file.txt
  %(prog)s analyze path/to/file.txt --verbose
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze text for AI generation')
    analyze_parser.add_argument(
        'input',
        nargs='?',
        help='Path to text file (if not using --text)'
    )
    analyze_parser.add_argument(
        '--text',
        type=str,
        help='Text to analyze directly'
    )
    analyze_parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show detailed metrics'
    )

    # Version command
    parser.add_argument(
        '--version',
        action='version',
        version='Robot Radar 0.1.0'
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    if args.command == 'analyze':
        # Get text from either file or direct input
        text = None

        if args.text:
            text = args.text
        elif args.input:
            file_path = Path(args.input)
            if not file_path.exists():
                print(f"❌ Error: File not found: {args.input}", file=sys.stderr)
                return 1

            try:
                text = file_path.read_text(encoding='utf-8')
            except Exception as e:
                print(f"❌ Error reading file: {e}", file=sys.stderr)
                return 1
        else:
            print("❌ Error: Please provide either --text or a file path", file=sys.stderr)
            analyze_parser.print_help()
            return 1

        # Analyze the text
        detector = LLMDetector()
        result = detector.analyze(text, verbose=args.verbose)

        # Display results
        output = format_output(result, verbose=args.verbose)
        print(output)

        return 0

    return 0


if __name__ == '__main__':
    sys.exit(main())
