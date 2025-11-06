"""
Basic tests for the LLMDetector
"""

import unittest
from robot_radar import LLMDetector


class TestLLMDetector(unittest.TestCase):
    """Test cases for LLMDetector"""

    def setUp(self):
        """Initialize detector before each test"""
        self.detector = LLMDetector()

    def test_basic_analysis(self):
        """Test basic text analysis"""
        text = "This is a simple test. It contains a few sentences. Nothing too complex."
        result = self.detector.analyze(text)

        self.assertIn('probability', result)
        self.assertIn('verdict', result)
        self.assertIn('confidence', result)
        self.assertIsInstance(result['probability'], (int, float))
        self.assertGreaterEqual(result['probability'], 0)
        self.assertLessEqual(result['probability'], 100)

    def test_short_text_error(self):
        """Test that very short text returns an error"""
        text = "Hi"
        result = self.detector.analyze(text)

        self.assertIn('error', result)
        self.assertIsNone(result['probability'])

    def test_empty_text_error(self):
        """Test that empty text returns an error"""
        text = ""
        result = self.detector.analyze(text)

        self.assertIn('error', result)
        self.assertIsNone(result['probability'])

    def test_verbose_mode(self):
        """Test that verbose mode includes detailed metrics"""
        text = "This is a test sentence with enough words to analyze properly. " * 5
        result = self.detector.analyze(text, verbose=True)

        self.assertIn('metrics', result)
        self.assertIn('weights', result)
        self.assertIsInstance(result['metrics'], dict)

        # Check that all expected metrics are present
        expected_metrics = [
            'perplexity', 'burstiness', 'vocabulary_diversity',
            'repetition', 'punctuation', 'ngram_entropy'
        ]
        for metric in expected_metrics:
            self.assertIn(metric, result['metrics'])

    def test_ai_like_text(self):
        """Test detection of AI-like text characteristics"""
        # Text with AI-like characteristics: uniform, formal, structured
        ai_text = """
        The implementation of machine learning algorithms requires careful
        consideration of various factors. Data preprocessing is essential for
        optimal model performance. Furthermore, feature engineering significantly
        impacts prediction accuracy. Additionally, hyperparameter tuning enables
        fine-tuned optimization of model behavior.
        """

        result = self.detector.analyze(ai_text)
        # Should lean towards AI detection (though not guaranteed)
        self.assertIsNotNone(result['probability'])

    def test_human_like_text(self):
        """Test detection of human-like text characteristics"""
        # Text with human-like characteristics: varied, informal, spontaneous
        human_text = """
        So I was thinking about this whole ML thing... it's actually pretty
        complicated! Like, you've got to clean your data - that's a pain. And
        then feature engineering? Don't even get me started lol. Oh! And
        tuning all those parameters... takes forever. But hey, when it works,
        it's kinda cool I guess.
        """

        result = self.detector.analyze(human_text)
        # Should lean towards human detection (though not guaranteed)
        self.assertIsNotNone(result['probability'])

    def test_verdict_categories(self):
        """Test that verdict categories are valid"""
        text = "This is a test sentence. " * 20
        result = self.detector.analyze(text)

        valid_verdicts = [
            'LIKELY_HUMAN', 'POSSIBLY_HUMAN', 'UNCERTAIN',
            'POSSIBLY_AI', 'LIKELY_AI', 'INSUFFICIENT_DATA'
        ]
        self.assertIn(result['verdict'], valid_verdicts)

    def test_confidence_levels(self):
        """Test that confidence levels are valid"""
        text = "This is a test sentence. " * 20
        result = self.detector.analyze(text)

        if result['verdict'] != 'INSUFFICIENT_DATA':
            valid_confidence = ['LOW', 'MODERATE', 'HIGH']
            self.assertIn(result['confidence'], valid_confidence)

    def test_text_statistics(self):
        """Test that text statistics are calculated correctly"""
        text = "Hello world! This is a test."
        result = self.detector.analyze(text)

        self.assertIn('text_length', result)
        self.assertIn('word_count', result)
        self.assertEqual(result['text_length'], len(text))
        self.assertEqual(result['word_count'], len(text.split()))


if __name__ == '__main__':
    unittest.main()
