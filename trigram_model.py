import sys
from collections import Counter,defaultdict
import math
import random
import os
import os.path
"""
COMS W4705 - Natural Language Processing - Summer 2025 
Programming Homework 1 - Trigram Language Models
Daniel Bauer
"""

def corpus_reader(corpusfile: str, lexicon=None): 
    with open(corpusfile,'r') as corpus: 
        for line in corpus: 
            if line.strip():
                sequence = line.lower().strip().split()
                if lexicon: 
                    yield [word if word in lexicon else "UNK" for word in sequence]
                else: 
                    yield sequence

def get_lexicon(corpus):
    word_counts = defaultdict(int)
    for sentence in corpus:
        for word in sentence: 
            word_counts[word] += 1
    return set(word for word in word_counts if word_counts[word] > 1)  



def get_ngrams(sequence:list[str], n:int) -> list[tuple]:
    """
    COMPLETE THIS FUNCTION (PART 1)
    Given a sequence, this function should return a list of n-grams, where each n-gram is a Python tuple.
    This should work for arbitrary values of n >= 1

    """
    res = []
    padded = ['START'] * (n - 1) + sequence + ['STOP']
    for i in range(len(padded) - n + 1):
        res.append(tuple(padded[i : i + n]))

    return res


class TrigramModel(object):
    
    def __init__(self, corpusfile):
    
        # Iterate through the corpus once to build a lexicon 
        generator = corpus_reader(corpusfile)
        self.lexicon = get_lexicon(generator)
        self.lexicon.add("UNK")
        self.lexicon.add("START")
        self.lexicon.add("STOP")
        self.total_words = 0
        # Now iterate through the corpus again and count ngrams
        generator = corpus_reader(corpusfile, self.lexicon)
        self.count_ngrams(generator)


    def count_ngrams(self, corpus):
        """
        COMPLETE THIS METHOD (PART 2)
        Given a corpus iterator, populate dictionaries of unigram, bigram,
        and trigram counts. 
        """
   
        self.unigramcounts = Counter() # might want to use defaultdict or Counter instead
        self.bigramcounts = Counter()
        self.trigramcounts = Counter()

        for sentence in corpus:
            unigrams = get_ngrams(sentence, 1)
            bigrams = get_ngrams(sentence, 2)
            trigrams = get_ngrams(sentence, 3)
            self.unigramcounts.update(unigrams)
            self.bigramcounts.update(bigrams)
            self.trigramcounts.update(trigrams)
            self.total_words += len(sentence)
        return

    def raw_trigram_probability(self,trigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) trigram probability
        """
        bigram_pair = trigram[:2]
        if bigram_pair in self.bigramcounts and self.bigramcounts[bigram_pair] > 0:
            if trigram in self.trigramcounts:
                return self.trigramcounts[trigram] / self.bigramcounts[bigram_pair]
            else:
                return 0.0
        else:
            return 1.0 / len(self.lexicon)

    def raw_bigram_probability(self, bigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) bigram probability
        """
        unigram = bigram[0]
        if unigram in self.unigramcounts and self.unigramcounts[unigram] > 0:
            if bigram in self.bigramcounts:
                return self.bigramcounts[bigram] / self.unigramcounts[unigram]
            else:
                return 0.0
        else:
            return 1.0 / len(self.lexicon)
    
    def raw_unigram_probability(self, unigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) unigram probability.
        """

        #hint: recomputing the denominator every time the method is called
        # can be slow! You might want to compute the total number of words once, 
        # store in the TrigramModel instance, and then re-use it.  
        if unigram in self.unigramcounts:
            return self.unigramcounts[unigram] / self.total_words
        else:
            return 0.0

    def generate_sentence(self, t=20): 
        """
        Generate a random sentence from the trigram model. t specifies the
        max length, but the sentence may be shorter if STOP is reached.
        """
        sentence = []
        prev_word1, prev_word2 = "START", "START"
        
        for _ in range(t):
            possible_words = []
            probabilities = []
            for trigram in self.trigramcounts:
                if trigram[0] == prev_word1 and trigram[1] == prev_word2:
                    word = trigram[2]
                    prob = self.raw_trigram_probability(trigram)
                    if prob > 0:
                        possible_words.append(word)
                        probabilities.append(prob)
            if not possible_words:
                break
            next_word = random.choices(possible_words, weights=probabilities)[0]
            sentence.append(next_word)
            prev_word1, prev_word2 = prev_word2, next_word
            if next_word == "STOP":
                break
        return sentence

    def smoothed_trigram_probability(self, trigram):
        """
        COMPLETE THIS METHOD (PART 4)
        Returns the smoothed trigram probability (using linear interpolation). 
        """
        lambda1 = 1/3.0
        lambda2 = 1/3.0
        lambda3 = 1/3.0
        
        trigram_prob = self.raw_trigram_probability(trigram)
        bigram_prob = self.raw_bigram_probability(trigram[1:])
        unigram_prob = self.raw_unigram_probability(trigram[2])
        
        smoothed_prob = lambda1 * trigram_prob + lambda2 * bigram_prob + lambda3 * unigram_prob
        
        return smoothed_prob
        
    def sentence_logprob(self, sentence):
        """
        COMPLETE THIS METHOD (PART 5)
        Returns the log probability of an entire sequence.
        """
        trigrams = get_ngrams(sentence, 3)
        log_prob = 0.0
        
        for trigram in trigrams:
            prob = self.smoothed_trigram_probability(trigram)
            if prob > 0:
                log_prob += math.log2(prob)
            else:
                return float("-inf")
                
        return log_prob

    def perplexity(self, corpus):
        total_log_prob = 0.0
        total_words_for_perplexity = 0

        for sentence in corpus:
            trigrams = get_ngrams(sentence, 3)
            total_words_for_perplexity += len(sentence) + 1
            for trigram in trigrams:
                prob = self.smoothed_trigram_probability(trigram)
                if prob > 0:
                    total_log_prob += math.log2(prob)
                else:
                    return float('inf')

        if total_words_for_perplexity == 0:
            return float('inf')

        avg_log_prob = total_log_prob / total_words_for_perplexity
        perplexity = 2 ** (-avg_log_prob)
        return perplexity
def essay_scoring_experiment(training_file1, training_file2, testdir1, testdir2):
        """
        Completes the essay scoring experiment by comparing perplexities.
        """
        model1 = TrigramModel(training_file1)
        model2 = TrigramModel(training_file2)

        total_predictions = 0
        correct_predictions = 0

        for f in os.listdir(testdir1):
            if f.endswith(".txt"):
                total_predictions += 1
                filepath = os.path.join(testdir1, f)
                test_corpus_reader = corpus_reader(filepath, model1.lexicon)
                pp1 = model1.perplexity(test_corpus_reader)

                test_corpus_reader = corpus_reader(filepath, model2.lexicon)
                pp2 = model2.perplexity(test_corpus_reader)


                if pp1 < pp2:
                    correct_predictions += 1

        for f in os.listdir(testdir2):
            if f.endswith(".txt"):
                total_predictions += 1
                filepath = os.path.join(testdir2, f)
                test_corpus_reader = corpus_reader(filepath, model1.lexicon)
                pp1 = model1.perplexity(test_corpus_reader)

                test_corpus_reader = corpus_reader(filepath, model2.lexicon)
                pp2 = model2.perplexity(test_corpus_reader)

                if pp2 < pp1:
                    correct_predictions += 1

        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        return accuracy


if __name__ == "__main__":
    """
    for everything to work, make sure all of the data files and directories are in the same relative path of this module
    """

    training_file = 'brown_train.txt'
    test_file = 'brown_test.txt'

    model = TrigramModel(training_file)
    training_corpus_for_perplexity = corpus_reader(training_file, model.lexicon)
    pp_training = model.perplexity(training_corpus_for_perplexity)
    model = TrigramModel(test_file)
    test_corpus_for_perplexity = corpus_reader(test_file, model.lexicon)
    pp_test = model.perplexity(test_corpus_for_perplexity)

    print("Perplexity on training set:", pp_training)
    print("Perplexity on test set:", pp_test)

    acc = essay_scoring_experiment(
        'train_high.txt',
        'train_low.txt',
        'test_high',
        'test_low'
                                    )
    print(f"Essay scoring accuracy: {acc * 100:.2f}%")
    # put test code here...
    # or run the script from the command line with
    # $ python -i trigram_model.py [corpus_file]
    # >>>
    #
    # you can then call methods on the model instance in the interactive
    # Python prompt.
    # Testing perplexity:
    # dev_corpus = corpus_reader(sys.argv[2], model.lexicon)
    # pp = model.perplexity(dev_corpus)
    # print(pp)
    # Essay scoring experiment:
    # acc = essay_scoring_experiment('train_high.txt', 'train_low.txt","test_high", "test_low")
    # print(acc)
