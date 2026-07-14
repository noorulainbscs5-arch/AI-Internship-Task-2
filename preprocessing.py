import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Ensure necessary NLTK components are downloaded
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

class TextPipeline:
    def __init__(self):
        # Initialize NLTK tools
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()

    def clean_text(self, text, show_log=False):
        """Step 1 & 2: Handles edge cases, lowercases, and strips punctuation/numbers using regex."""
        if not isinstance(text, str) or text.strip() == "":
            return ""
        
        # Convert to lowercase
        cleaned = text.lower()
        
        # Remove numbers and special punctuation characters using Regex
        cleaned = re.sub(r'\d+', '', cleaned)  # Removes digits
        cleaned = cleaned.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace spaces
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        if show_log:
            print(f"[LOG 1 - Cleaning]: '{text}' ---> '{cleaned}'")
        return cleaned

    def custom_tokenize(self, text, show_log=False):
        """Step 3: Custom tokenizer using Regex words finding pattern."""
        if not text:
            return []
        
        # Custom regex tokenization to find all boundary word patterns
        tokens = re.findall(r'\b\w+\b', text)
        
        if show_log:
            print(f"[LOG 2 - Tokenize]: {tokens}")
        return tokens

    def remove_stopwords(self, tokens, show_log=False):
        """Step 4: Filters out common English stopwords."""
        filtered = [token for token in tokens if token not in self.stop_words]
        if show_log:
            print(f"[LOG 3 - Stopwords]: {filtered}")
        return filtered

    def lemmatize_tokens(self, tokens, show_log=False):
        """Step 5: Converts words to their base form (e.g., running -> run)."""
        # WordNet lemmatizer needs specific part-of-speech context defaults to 'v' (verb) for running->run
        lemmatized = []
        for token in tokens:
            # Check common edge cases for better mapping
            if token in ['better', 'best']:
                base = 'good'
            elif token.endswith('ing'):
                base = self.lemmatizer.lemmatize(token, pos='v')
            else:
                base = self.lemmatizer.lemmatize(token)
            lemmatized.append(base)
            
        if show_log:
            print(f"[LOG 4 - Lemmatize]: {lemmatized}")
        return lemmatized

    def stem_tokens(self, tokens):
        """Bonus Feature: Porter Stemmer execution for direct algorithmic comparison."""
        return [self.stemmer.stem(token) for token in tokens]

    def process_pipeline(self, raw_text, show_log=False):
        """Step 6: Integrates all steps into one single clean pipeline execution."""
        if show_log:
            print("\n" + "="*40 + "\n--- STARTING PIPELINE LOGS ---")
            
        cleaned = self.clean_text(raw_text, show_log)
        tokens = self.custom_tokenize(cleaned, show_log)
        no_stopwords = self.remove_stopwords(tokens, show_log)
        final_lemmatized = self.lemmatize_tokens(no_stopwords, show_log)
        
        if show_log:
            print("="*40)
            
        return final_lemmatized