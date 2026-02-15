"""
Feature extraction module for reclamation slur detection.
Handles linguistic, sentiment, hate speech, pronoun, LGBTQ context, and rhetorical features.
"""

import pandas as pd
import numpy as np
import spacy
import re
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline
from tqdm.auto import tqdm
import torch

from .config import SPACY_MODELS


class FeatureExtractor:
    """Feature extraction pipeline for reclamation slur detection"""

    def __init__(self):
        """Initialize and load all external models"""
        print("="*80)
        print("INITIALIZING FEATURE EXTRACTOR")
        print("="*80)

        # Load spaCy large models
        print("\nLoading spaCy large models...")
        self.nlp_models = {}
        for lang, model_name in SPACY_MODELS.items():
            try:
                self.nlp_models[lang] = spacy.load(model_name)
                print(f"  ✓ {lang.upper()}: {model_name} loaded")
            except OSError:
                print(f"  ✗ {lang.upper()}: {model_name} not found. Please run:")
                print(f"     python -m spacy download {model_name}")
                raise

        # Load sentiment pipelines
        print("\nLoading sentiment analysis models...")

        # XLM-RoBERTa Twitter Sentiment (cardiffnlp)
        try:
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                tokenizer="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                device=0 if torch.cuda.is_available() else -1
            )
            print("  ✓ XLM-RoBERTa sentiment (cardiffnlp) loaded")
        except Exception as e:
            print(f"  ✗ Could not load XLM-RoBERTa sentiment: {e}")
            print("  Will use VADER + TextBlob only")
            self.sentiment_pipeline = None

        # VADER (backup/additional)
        self.vader_analyzer = SentimentIntensityAnalyzer()
        print("  ✓ VADER sentiment analyzer loaded")

        print("  ✓ TextBlob sentiment analyzer loaded (built-in)")

        # Load hate speech detection model
        print("\nLoading hate speech detection model...")
        try:
            self.hate_speech_pipeline = pipeline(
                "text-classification",
                model="facebook/roberta-hate-speech-dynabench-r4-target",
                device=0 if torch.cuda.is_available() else -1
            )
            print("  ✓ RoBERTa hate speech detection loaded")
        except Exception as e:
            print(f"  ✗ Could not load hate speech model: {e}")
            self.hate_speech_pipeline = None

        print("\n" + "="*80)
        print("FEATURE EXTRACTOR READY")
        print("="*80 + "\n")

    def extract_linguistic_features(self, text, nlp_model):
        """
        Extract linguistic features using spaCy LARGE models
        Features: POS tags, dependency parsing, text statistics
        """
        doc = nlp_model(text[:1000000])  # Process with spaCy lg

        # Basic text statistics
        features = {
            'text_length': len(text),
            'char_count': len(text),
            'word_count': len(doc),
            'avg_word_length': np.mean([len(token.text) for token in doc]) if len(doc) > 0 else 0,
            'sentence_count': len(list(doc.sents)),
            'avg_sentence_length': len(doc) / max(len(list(doc.sents)), 1),
            'unique_words_ratio': len(set([token.text.lower() for token in doc])) / max(len(doc), 1)
        }

        # POS tag distribution
        pos_tags = [token.pos_ for token in doc]
        pos_counts = Counter(pos_tags)
        total_tokens = max(len(pos_tags), 1)

        for pos in ['NOUN', 'VERB', 'ADJ', 'ADV', 'PRON', 'DET', 'ADP', 'CONJ']:
            features[f'pos_{pos}'] = pos_counts.get(pos, 0) / total_tokens

        # Dependency parsing
        dep_tags = [token.dep_ for token in doc]
        dep_counts = Counter(dep_tags)

        for dep in ['nsubj', 'dobj', 'root', 'compound', 'amod', 'advmod']:
            features[f'dep_{dep}'] = dep_counts.get(dep, 0) / total_tokens

        return features

    def extract_sentiment_features(self, text, lang, xlmr_pipeline=None):
        """
        Extract sentiment features using XLM-RoBERTa + VADER + TextBlob
        """
        features = {}

        # XLM-RoBERTa sentiment (cardiffnlp - Twitter trained)
        if xlmr_pipeline is not None:
            try:
                result = xlmr_pipeline(text[:512])[0]  # Truncate for model
                label = result['label'].lower()
                score = result['score']

                # Map to numeric score: negative=-1, neutral=0, positive=1
                label_map = {'negative': -1, 'neutral': 0, 'positive': 1}
                if label in label_map:
                    features['xlmr_sentiment_score'] = label_map[label]
                    features['xlmr_sentiment_confidence'] = score
                else:
                    # Handle different label formats
                    if 'neg' in label:
                        features['xlmr_sentiment_score'] = -1
                    elif 'pos' in label:
                        features['xlmr_sentiment_score'] = 1
                    else:
                        features['xlmr_sentiment_score'] = 0
                    features['xlmr_sentiment_confidence'] = score
            except Exception as e:
                features['xlmr_sentiment_score'] = 0
                features['xlmr_sentiment_confidence'] = 0
        else:
            features['xlmr_sentiment_score'] = 0
            features['xlmr_sentiment_confidence'] = 0

        # VADER sentiment
        vader_scores = self.vader_analyzer.polarity_scores(text)
        features['vader_compound'] = vader_scores['compound']
        features['vader_pos'] = vader_scores['pos']
        features['vader_neg'] = vader_scores['neg']
        features['vader_neu'] = vader_scores['neu']

        # TextBlob sentiment
        try:
            blob = TextBlob(text)
            features['textblob_polarity'] = blob.sentiment.polarity
            features['textblob_subjectivity'] = blob.sentiment.subjectivity
        except:
            features['textblob_polarity'] = 0
            features['textblob_subjectivity'] = 0

        return features

    def extract_hate_speech_features(self, text, hate_pipeline=None):
        """
        Extract hate speech detection features
        """
        features = {}

        if hate_pipeline is not None:
            try:
                result = hate_pipeline(text[:512])[0]
                label = result['label'].lower()
                score = result['score']

                # Map to hate score (0 = no hate, 1 = hate)
                if 'hate' in label or 'offensive' in label:
                    features['hate_speech_score'] = score
                    features['hate_speech_label'] = 1
                else:
                    features['hate_speech_score'] = 1 - score
                    features['hate_speech_label'] = 0
            except Exception as e:
                features['hate_speech_score'] = 0
                features['hate_speech_label'] = 0
        else:
            features['hate_speech_score'] = 0
            features['hate_speech_label'] = 0

        return features

    def extract_pronoun_features(self, text, lang):
        """
        Extract pronoun usage features (self-reference indicators)
        """
        text_lower = text.lower()
        words = text_lower.split()

        # Language-specific pronoun lists
        pronouns = {
            'en': {
                'first': ['i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves'],
                'second': ['you', 'your', 'yours', 'yourself', 'yourselves'],
                'third': ['he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'they', 'them', 'their', 'theirs', 'themselves']
            },
            'es': {
                'first': ['yo', 'me', 'mi', 'mí', 'mio', 'mía', 'nosotros', 'nosotras', 'nos', 'nuestro', 'nuestra'],
                'second': ['tú', 'tu', 'te', 'ti', 'usted', 'ustedes', 'vos', 'vosotros', 'vosotras'],
                'third': ['él', 'ella', 'ellos', 'ellas', 'le', 'les', 'lo', 'la', 'los', 'las', 'su', 'sus']
            },
            'it': {
                'first': ['io', 'mi', 'me', 'mio', 'mia', 'noi', 'ci', 'nostro', 'nostra'],
                'second': ['tu', 'ti', 'te', 'tuo', 'tua', 'voi', 'vi', 'vostro', 'vostra', 'lei'],
                'third': ['lui', 'lei', 'loro', 'gli', 'le', 'lo', 'la', 'li', 'suo', 'sua']
            }
        }

        lang_pronouns = pronouns.get(lang, pronouns['en'])

        first_count = sum(1 for word in words if word in lang_pronouns['first'])
        second_count = sum(1 for word in words if word in lang_pronouns['second'])
        third_count = sum(1 for word in words if word in lang_pronouns['third'])
        total_pronouns = first_count + second_count + third_count

        features = {
            'first_person_count': first_count,
            'second_person_count': second_count,
            'third_person_count': third_count,
            'first_person_ratio': first_count / max(total_pronouns, 1),
            'second_person_ratio': second_count / max(total_pronouns, 1),
            'third_person_ratio': third_count / max(total_pronouns, 1),
            'self_reference_ratio': first_count / max(second_count + third_count, 1),
            'pronoun_diversity': len(set([w for w in words if w in lang_pronouns['first'] + lang_pronouns['second'] + lang_pronouns['third']]))
        }

        return features

    def extract_lgbtq_context_features(self, text, lang):
        """
        Extract LGBTQ+ context and empowerment features
        """
        text_lower = text.lower()

        # LGBTQ+ related keywords (language-specific)
        lgbtq_terms = {
            'en': ['gay', 'lesbian', 'bisexual', 'transgender', 'queer', 'lgbt', 'lgbtq', 'pride', 'homosexual'],
            'es': ['gay', 'lesbiana', 'bisexual', 'transgénero', 'queer', 'lgbt', 'orgullo', 'homosexual', 'marica', 'maricón'],
            'it': ['gay', 'lesbica', 'bisessuale', 'transgender', 'queer', 'lgbt', 'orgoglio', 'omosessuale', 'frocio', 'finocchio']
        }

        # Empowerment keywords
        empowerment_keywords = {
            'en': ['proud', 'love', 'accept', 'embrace', 'celebrate', 'rights', 'equality', 'freedom', 'community', 'identity'],
            'es': ['orgullo', 'amor', 'aceptar', 'abrazar', 'celebrar', 'derechos', 'igualdad', 'libertad', 'comunidad', 'identidad'],
            'it': ['orgoglioso', 'amore', 'accettare', 'abbracciare', 'celebrare', 'diritti', 'uguaglianza', 'libertà', 'comunità', 'identità']
        }

        # Negative context keywords
        negative_keywords = {
            'en': ['hate', 'disgusting', 'wrong', 'sick', 'perverted', 'abnormal', 'sin', 'disease'],
            'es': ['odio', 'asqueroso', 'mal', 'enfermo', 'pervertido', 'anormal', 'pecado', 'enfermedad'],
            'it': ['odio', 'disgustoso', 'sbagliato', 'malato', 'pervertito', 'anormale', 'peccato', 'malattia']
        }

        lang_lgbtq = lgbtq_terms.get(lang, lgbtq_terms['en'])
        lang_empower = empowerment_keywords.get(lang, empowerment_keywords['en'])
        lang_negative = negative_keywords.get(lang, negative_keywords['en'])

        features = {
            'lgbtq_term_count': sum(1 for term in lang_lgbtq if term in text_lower),
            'lgbtq_term_density': sum(1 for term in lang_lgbtq if term in text_lower) / max(len(text_lower.split()), 1),
            'empowerment_keywords': sum(1 for kw in lang_empower if kw in text_lower),
            'negative_context_keywords': sum(1 for kw in lang_negative if kw in text_lower),
            'reclamatory_indicators': sum(1 for kw in lang_empower if kw in text_lower) - sum(1 for kw in lang_negative if kw in text_lower),
            'slur_context_score': sum(1 for kw in lang_negative if kw in text_lower) / max(len(text_lower.split()), 1)
        }

        return features

    def extract_rhetorical_features(self, text):
        """
        Extract rhetorical and stylistic features
        """
        features = {
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'caps_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'hashtag_count': text.count('#'),
            'mention_count': text.count('@'),
            'emoji_count': sum(1 for c in text if ord(c) > 127000),
            'punctuation_density': sum(1 for c in text if c in '.,;:!?-') / max(len(text), 1),
            'ellipsis_count': text.count('...'),
            'quote_count': text.count('"') + text.count("'"),
            'uppercase_word_ratio': sum(1 for word in text.split() if word.isupper() and len(word) > 1) / max(len(text.split()), 1),
            'repeated_char_ratio': len(re.findall(r'(.)\1{2,}', text)) / max(len(text), 1)
        }

        return features

    def calculate_derived_features(self, sentiment_features, hate_features, pronoun_features, lgbtq_features, linguistic_features):
        """
        Calculate derived/composite features
        """
        # Normalize XLM-R sentiment from [-1, 1] to [0, 1]
        xlmr_sentiment = sentiment_features.get('xlmr_sentiment_score', 0)
        sentiment_normalized = (xlmr_sentiment + 1) / 2

        # Use VADER as backup if XLM-R not available
        if sentiment_features.get('xlmr_sentiment_confidence', 0) < 0.5:
            vader_sentiment = sentiment_features.get('vader_compound', 0)
            sentiment_normalized = (vader_sentiment + 1) / 2

        hate_score = hate_features.get('hate_speech_score', 0)
        self_ref_ratio = pronoun_features.get('self_reference_ratio', 0)
        empowerment = lgbtq_features.get('empowerment_keywords', 0)

        features = {
            # PARADOX SCORE: Using XLM-R sentiment (key improvement!)
            'paradox_score': sentiment_normalized * (1 - hate_score),

            # Reclamatory score: positive sentiment + low hate + self-reference + empowerment
            'reclamatory_score': (
                sentiment_normalized * (1 - hate_score) * (1 + self_ref_ratio) * (1 + empowerment)
            ) / 4,

            # Sentiment-hate gap
            'sentiment_hate_gap': sentiment_normalized - hate_score,

            # Self-empowerment: self-reference × positive sentiment × low hate
            'self_empowerment': self_ref_ratio * sentiment_normalized * (1 - hate_score),

            # Linguistic complexity
            'linguistic_complexity': (
                linguistic_features.get('avg_word_length', 0) *
                linguistic_features.get('unique_words_ratio', 0)
            ),

            # Emotional intensity
            'emotional_intensity': abs(sentiment_normalized - 0.5) * 2  
        }

        return features

    def extract_all_features(self, text, lang, nlp_model, sentiment_pipeline, hate_pipeline):
        """
        Extract all features for a single text
        """
        linguistic = self.extract_linguistic_features(text, nlp_model)
        sentiment = self.extract_sentiment_features(text, lang, sentiment_pipeline)
        hate = self.extract_hate_speech_features(text, hate_pipeline)
        pronouns = self.extract_pronoun_features(text, lang)
        lgbtq = self.extract_lgbtq_context_features(text, lang)
        rhetorical = self.extract_rhetorical_features(text)
        derived = self.calculate_derived_features(sentiment, hate, pronouns, lgbtq, linguistic)

        # Combine all features
        all_features = {
            **linguistic,
            **sentiment,
            **hate,
            **pronouns,
            **lgbtq,
            **rhetorical,
            **derived
        }

        return all_features

    def extract_features_for_dataset(self, df, lang):
        """
        Extract features for entire dataset
        Works for both training (with labels) and test (without labels) data
        """
        nlp_model = self.nlp_models[lang]
        sentiment_pipeline = self.sentiment_pipeline
        hate_pipeline = self.hate_speech_pipeline

        features_list = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {lang.upper()} features"):
            text = row['text']
            features = self.extract_all_features(text, lang, nlp_model, sentiment_pipeline, hate_pipeline)
            features['id'] = row['id']

            # Only add label if it exists (training set has it, test set doesn't)
            if 'label' in df.columns:
                features['label'] = row['label']

            features['lang'] = lang
            features_list.append(features)

        return pd.DataFrame(features_list)

    def get_numeric_feature_columns(self, features_df):
        """
        Get numeric feature columns (exclude metadata)
        """
        exclude_cols = ['id', 'label', 'lang', 'hate_speech_label']
        numeric_features = [col for col in features_df.columns if col not in exclude_cols]

        print(f"Total numeric features: {len(numeric_features)}")
        print(f"\nFeature categories:")
        print(f"  Linguistic: {len([f for f in numeric_features if any(x in f for x in ['text_', 'word_', 'pos_', 'dep_', 'sentence_'])])}")
        print(f"  Sentiment: {len([f for f in numeric_features if 'sentiment' in f or 'vader' in f or 'textblob' in f])}")
        print(f"  Hate: {len([f for f in numeric_features if 'hate' in f])}")
        print(f"  Pronouns: {len([f for f in numeric_features if 'person' in f or 'pronoun' in f or 'reference' in f])}")
        print(f"  LGBTQ: {len([f for f in numeric_features if 'lgbtq' in f or 'empowerment' in f or 'reclamatory' in f])}")
        print(f"  Rhetorical: {len([f for f in numeric_features if any(x in f for x in ['exclamation', 'question', 'caps', 'hashtag', 'emoji'])])}")
        print(f"  Derived: {len([f for f in numeric_features if any(x in f for x in ['paradox', 'reclamatory_score', 'self_empowerment', 'complexity'])])}")

        return numeric_features


print("Feature extraction module loaded successfully!")
