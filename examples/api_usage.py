"""
Example usage of Robot Radar API
"""

from robot_radar import LLMDetector


def main():
    # Initialize the detector
    detector = LLMDetector()

    # Example 1: Analyzing typical AI-generated text
    print("=" * 60)
    print("Example 1: Typical AI-Generated Text")
    print("=" * 60)

    ai_text = """
    The implementation of artificial intelligence in modern society presents
    numerous opportunities and challenges. Machine learning algorithms have
    demonstrated remarkable capabilities across various domains. Furthermore,
    the integration of AI systems requires careful consideration of ethical
    implications. Organizations must develop comprehensive frameworks to ensure
    responsible deployment of these technologies. Additionally, collaboration
    between stakeholders is essential for achieving optimal outcomes.
    """

    result = detector.analyze(ai_text, verbose=True)
    print(f"\nAI Probability: {result['probability']}%")
    print(f"Verdict: {result['verdict']}")
    print(f"Confidence: {result['confidence']}")

    if 'metrics' in result:
        print("\nDetailed Metrics:")
        for metric, score in result['metrics'].items():
            print(f"  {metric}: {score:.2f}%")

    # Example 2: Analyzing human-written text with more variation
    print("\n" + "=" * 60)
    print("Example 2: Human-Written Text")
    print("=" * 60)

    human_text = """
    So I was thinking... maybe we should grab coffee sometime? I know this
    great place downtown. They make killer espresso! Anyway, I've been super
    busy with work lately - deadlines, meetings, the usual chaos. My boss is
    driving me nuts lol. But hey, at least it's Friday tomorrow! Got any plans
    for the weekend? I might just binge-watch that new show everyone's talking
    about. Or sleep. Probably sleep haha.
    """

    result = detector.analyze(human_text, verbose=True)
    print(f"\nAI Probability: {result['probability']}%")
    print(f"Verdict: {result['verdict']}")
    print(f"Confidence: {result['confidence']}")

    if 'metrics' in result:
        print("\nDetailed Metrics:")
        for metric, score in result['metrics'].items():
            print(f"  {metric}: {score:.2f}%")

    # Example 3: Analyzing technical content
    print("\n" + "=" * 60)
    print("Example 3: Technical Content")
    print("=" * 60)

    technical_text = """
    The algorithm operates in O(n log n) time complexity by utilizing a divide
    and conquer approach. First, we partition the array into two halves.
    Then we recursively sort each half. Finally, we merge the sorted halves
    back together. The space complexity is O(n) due to the temporary array
    used during the merge step. This implementation is stable and efficient
    for large datasets.
    """

    result = detector.analyze(technical_text, verbose=True)
    print(f"\nAI Probability: {result['probability']}%")
    print(f"Verdict: {result['verdict']}")
    print(f"Confidence: {result['confidence']}")

    if 'metrics' in result:
        print("\nDetailed Metrics:")
        for metric, score in result['metrics'].items():
            print(f"  {metric}: {score:.2f}%")


if __name__ == "__main__":
    main()
