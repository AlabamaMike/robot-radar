# Robot Radar 🤖📡

A sophisticated tool for detecting AI-generated text using multiple statistical and linguistic heuristics.

## Features

- **Multi-heuristic Analysis**: Uses multiple techniques to detect LLM-generated content
  - Perplexity analysis (text predictability)
  - Burstiness detection (sentence length variation)
  - Vocabulary diversity metrics
  - Repetition pattern analysis
  - N-gram frequency analysis
  - Punctuation and capitalization patterns

- **Probability Scoring**: Provides a probability score (0-100%) indicating likelihood of AI generation

- **Detailed Reports**: Shows individual metric scores and overall assessment

- **CLI Interface**: Easy-to-use command-line interface

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line

```bash
# Analyze text from a file
python -m robot_radar analyze path/to/file.txt

# Analyze text directly
python -m robot_radar analyze --text "Your text here..."

# Get detailed output
python -m robot_radar analyze --text "Your text here..." --verbose
```

### Python API

```python
from robot_radar import LLMDetector

detector = LLMDetector()
result = detector.analyze("Your text here...")

print(f"AI Probability: {result['probability']:.2f}%")
print(f"Verdict: {result['verdict']}")
print(f"Confidence: {result['confidence']}")
```

## How It Works

Robot Radar uses multiple statistical and linguistic features to detect AI-generated text:

1. **Perplexity**: AI text tends to be more predictable with lower perplexity
2. **Burstiness**: Human writing has more variation in sentence length
3. **Vocabulary Diversity**: Measures lexical richness and repetition
4. **N-gram Patterns**: Analyzes common phrase patterns
5. **Punctuation**: AI often has distinct punctuation usage patterns

## Detection Metrics

- **Very Low (0-20%)**: Almost certainly human-written
- **Low (20-40%)**: Likely human-written
- **Moderate (40-60%)**: Unclear, could be either
- **High (60-80%)**: Likely AI-generated
- **Very High (80-100%)**: Almost certainly AI-generated

## Limitations

- No detection method is 100% accurate
- Results are probabilistic, not definitive
- Works best with longer text passages (100+ words)
- May be less accurate with technical or specialized content
- Continuously evolving as LLMs improve

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License
