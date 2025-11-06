"""
Core LLM detection module using multiple heuristics
"""

import re
import math
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np


class LLMDetector:
    """
    Detects AI-generated text using multiple statistical and linguistic heuristics.
    """

    def __init__(self):
        self.weights = {
            'perplexity': 0.25,
            'burstiness': 0.20,
            'vocabulary_diversity': 0.20,
            'repetition': 0.15,
            'punctuation': 0.10,
            'ngram_entropy': 0.10
        }

    def analyze(self, text: str, verbose: bool = False) -> Dict:
        """
        Analyze text and return probability of being LLM-generated.

        Args:
            text: The text to analyze
            verbose: If True, include detailed metrics

        Returns:
            Dictionary with probability, verdict, and optionally detailed metrics
        """
        if not text or len(text.strip()) < 10:
            return {
                'error': 'Text too short for analysis (minimum 10 characters)',
                'probability': None,
                'verdict': 'INSUFFICIENT_DATA'
            }

        # Calculate individual metrics
        metrics = {
            'perplexity': self._calculate_perplexity_score(text),
            'burstiness': self._calculate_burstiness_score(text),
            'vocabulary_diversity': self._calculate_vocabulary_score(text),
            'repetition': self._calculate_repetition_score(text),
            'punctuation': self._calculate_punctuation_score(text),
            'ngram_entropy': self._calculate_ngram_entropy_score(text)
        }

        # Calculate weighted probability
        probability = sum(
            metrics[key] * self.weights[key]
            for key in self.weights
        )

        # Determine verdict and confidence
        verdict, confidence = self._determine_verdict(probability)

        result = {
            'probability': round(probability, 2),
            'verdict': verdict,
            'confidence': confidence,
            'text_length': len(text),
            'word_count': len(text.split())
        }

        if verbose:
            result['metrics'] = {
                key: round(value, 2)
                for key, value in metrics.items()
            }
            result['weights'] = self.weights

        return result

    def _calculate_perplexity_score(self, text: str) -> float:
        """
        Calculate perplexity-based score. Lower perplexity suggests AI text.
        AI-generated text tends to be more predictable.
        """
        words = text.lower().split()
        if len(words) < 2:
            return 50.0

        # Calculate bigram probabilities
        bigrams = list(zip(words[:-1], words[1:]))
        word_freq = Counter(words)
        bigram_freq = Counter(bigrams)

        # Simple perplexity approximation
        total_entropy = 0
        for bigram in bigrams:
            prob = bigram_freq[bigram] / word_freq[bigram[0]]
            if prob > 0:
                total_entropy += -math.log2(prob)

        avg_entropy = total_entropy / len(bigrams) if bigrams else 0

        # Normalize: lower entropy (more predictable) = higher AI probability
        # Typical range: 2-10 for entropy
        score = max(0, min(100, (10 - avg_entropy) * 10))
        return score

    def _calculate_burstiness_score(self, text: str) -> float:
        """
        Calculate burstiness (variation in sentence length).
        AI text tends to have more uniform sentence lengths.
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) < 2:
            return 50.0

        # Calculate sentence lengths
        lengths = [len(s.split()) for s in sentences]

        if not lengths:
            return 50.0

        # Calculate coefficient of variation
        mean_length = np.mean(lengths)
        std_length = np.std(lengths)

        if mean_length == 0:
            return 50.0

        cv = std_length / mean_length

        # Lower variation (cv < 0.5) suggests AI, higher variation suggests human
        # Typical human cv: 0.5-1.5, AI cv: 0.2-0.6
        if cv < 0.3:
            score = 80
        elif cv < 0.5:
            score = 60
        elif cv < 0.7:
            score = 40
        elif cv < 1.0:
            score = 25
        else:
            score = 10

        return score

    def _calculate_vocabulary_score(self, text: str) -> float:
        """
        Calculate vocabulary diversity. AI often uses more varied vocabulary
        but with specific patterns.
        """
        words = re.findall(r'\b\w+\b', text.lower())

        if len(words) < 10:
            return 50.0

        unique_words = len(set(words))
        total_words = len(words)

        # Type-Token Ratio (TTR)
        ttr = unique_words / total_words

        # Calculate word frequency distribution
        word_freq = Counter(words)

        # AI often has very specific TTR ranges and frequency distributions
        # Typical human: TTR 0.5-0.7, AI: TTR 0.6-0.8

        # Check for overly perfect distribution (AI characteristic)
        freq_values = list(word_freq.values())
        freq_std = np.std(freq_values)
        freq_mean = np.mean(freq_values)

        freq_cv = freq_std / freq_mean if freq_mean > 0 else 0

        # Low frequency variation + high TTR = likely AI
        score = 0
        if ttr > 0.75:
            score += 30
        elif ttr > 0.65:
            score += 20
        elif ttr < 0.45:
            score += 20

        if freq_cv < 1.5:
            score += 40
        elif freq_cv < 2.5:
            score += 20

        return min(100, score)

    def _calculate_repetition_score(self, text: str) -> float:
        """
        Detect repetitive patterns. AI often has subtle repetitive structures.
        """
        # Check for repeated phrases
        words = text.lower().split()

        if len(words) < 10:
            return 50.0

        # Look for 3-gram and 4-gram repetitions
        trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
        fourgrams = [' '.join(words[i:i+4]) for i in range(len(words)-3)]

        trigram_freq = Counter(trigrams)
        fourgram_freq = Counter(fourgrams)

        # Count repetitions
        trigram_repeats = sum(1 for count in trigram_freq.values() if count > 1)
        fourgram_repeats = sum(1 for count in fourgram_freq.values() if count > 1)

        # Calculate repetition rate
        total_ngrams = len(trigrams) + len(fourgrams)
        total_repeats = trigram_repeats + fourgram_repeats

        if total_ngrams == 0:
            return 50.0

        repeat_rate = total_repeats / total_ngrams

        # Some repetition is normal, but AI has specific patterns
        # Too much or too little can indicate AI
        if repeat_rate < 0.05:  # Very little repetition
            score = 60
        elif repeat_rate < 0.15:  # Normal range
            score = 30
        elif repeat_rate < 0.25:  # Moderate repetition
            score = 50
        else:  # High repetition
            score = 70

        return score

    def _calculate_punctuation_score(self, text: str) -> float:
        """
        Analyze punctuation patterns. AI tends to use punctuation very consistently.
        """
        # Count different punctuation types
        commas = text.count(',')
        periods = text.count('.')
        exclamations = text.count('!')
        questions = text.count('?')
        semicolons = text.count(';')
        colons = text.count(':')
        dashes = text.count('--') + text.count('—')

        total_chars = len(text)

        if total_chars < 50:
            return 50.0

        # Calculate punctuation density
        punct_density = (commas + periods + exclamations + questions) / total_chars

        # AI typically has punctuation density between 0.03-0.06
        # Too perfect = likely AI
        if 0.035 <= punct_density <= 0.055:
            score = 70
        elif 0.025 <= punct_density <= 0.065:
            score = 50
        else:
            score = 30

        # Check for lack of variety (AI often doesn't use semicolons, em-dashes)
        if semicolons == 0 and colons == 0 and dashes == 0 and total_chars > 200:
            score += 20

        return min(100, score)

    def _calculate_ngram_entropy_score(self, text: str) -> float:
        """
        Calculate entropy of n-grams. AI text often has specific entropy signatures.
        """
        words = text.lower().split()

        if len(words) < 5:
            return 50.0

        # Calculate bigram entropy
        bigrams = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
        bigram_freq = Counter(bigrams)

        total_bigrams = len(bigrams)
        entropy = 0

        for count in bigram_freq.values():
            prob = count / total_bigrams
            entropy += -prob * math.log2(prob)

        # Normalize entropy
        # Higher entropy = more random (human-like)
        # Lower entropy = more predictable (AI-like)
        # Typical range: 3-8
        max_possible_entropy = math.log2(total_bigrams)
        normalized_entropy = entropy / max_possible_entropy if max_possible_entropy > 0 else 0

        # Convert to AI probability score
        # Lower entropy (0.3-0.6) suggests AI
        # Higher entropy (0.7-0.95) suggests human
        if normalized_entropy < 0.5:
            score = 75
        elif normalized_entropy < 0.65:
            score = 60
        elif normalized_entropy < 0.75:
            score = 40
        elif normalized_entropy < 0.85:
            score = 25
        else:
            score = 15

        return score

    def _determine_verdict(self, probability: float) -> Tuple[str, str]:
        """
        Determine verdict based on probability score.

        Returns:
            Tuple of (verdict, confidence_level)
        """
        if probability < 20:
            return "LIKELY_HUMAN", "HIGH"
        elif probability < 40:
            return "POSSIBLY_HUMAN", "MODERATE"
        elif probability < 60:
            return "UNCERTAIN", "LOW"
        elif probability < 80:
            return "POSSIBLY_AI", "MODERATE"
        else:
            return "LIKELY_AI", "HIGH"
