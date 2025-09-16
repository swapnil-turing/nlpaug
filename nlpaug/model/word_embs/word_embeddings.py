import nlpaug.util.math.normalization as normalization


class WordEmbeddings:
    def __init__(self, top_k=100, skip_check=True):
        self.top_k = top_k
        self.skip_check = skip_check
        self.emb_size = 0
        self.vocab_size = 0
        self.words = []

    def read(self, file_path, max_num_vector=None):
        """
        Read word embeddings from file. This is a generic implementation that should be
        overridden by specific embedding types for optimal performance.

        :param str file_path: Path to the embeddings file
        :param int max_num_vector: Maximum number of vectors to load. If None, load all vectors.
        """
        try:
            from gensim.models import KeyedVectors
        except ModuleNotFoundError:
            raise ModuleNotFoundError('Missed gensim library. Install gensim by `pip install gensim`')

        # Try to load as Word2Vec format first (most common)
        try:
            self.model = KeyedVectors.load_word2vec_format(file_path, binary=True, limit=max_num_vector)
        except:
            # If that fails, try text format
            try:
                self.model = KeyedVectors.load_word2vec_format(file_path, binary=False, no_header=True, limit=max_num_vector)
            except:
                # If both fail, try loading without header specification
                self.model = KeyedVectors.load_word2vec_format(file_path, limit=max_num_vector)

        self._read()

    def _read(self):
        self.words = [self.model.index_to_key[i] for i in range(len(self.model.index_to_key))]
        # Get the dimensionality of the embeddings (length of the first word vector)
        first_word = self.model.index_to_key[0]
        self.emb_size = len(self.model[first_word])
        self.vocab_size = len(self.words)

    def download(self, model_path):
        raise NotImplementedError

    def get_vocab(self):
        return self.words

    @classmethod
    def _normalize(cls, vectors, norm='l2'):
        if norm == 'l2':
            return normalization.l2_norm(vectors)
        elif norm == 'l1':
            return normalization.l1_norm(vectors)
        elif norm == 'standard':
            return normalization.standard_norm(vectors)

    def predict(self, word, n=1):
        result = self.model.most_similar(word, topn=self.top_k+1)
        result = [w for w, s in result if w.lower() != word.lower()]
        return result[:self.top_k]
