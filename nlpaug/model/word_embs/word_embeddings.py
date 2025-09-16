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
        Try to read embeddings using gensim KeyedVectors with best-effort format detection.
        It will attempt the following in order:
          1) word2vec binary format (binary=True)
          2) word2vec text format with header (binary=False, no_header=False)
          3) GloVe-style text format without header (binary=False, no_header=True)
        After loading, initializes vocab/embedding metadata via _read().
        """
        try:
            from gensim.models import KeyedVectors
        except ModuleNotFoundError:
            raise ModuleNotFoundError('Missed gensim library. Install transfomers by `pip install gensim`')

        last_err = None
        # 1) Try binary word2vec
        try:
            self.model = KeyedVectors.load_word2vec_format(file_path, binary=True, limit=max_num_vector)
            super()._read()
            return
        except Exception as e:  # noqa: BLE001 - reattempt with other formats
            last_err = e

        # 2) Try text with header (standard .vec)
        try:
            self.model = KeyedVectors.load_word2vec_format(file_path, binary=False, limit=max_num_vector)
            super()._read()
            return
        except Exception as e:  # noqa: BLE001 - reattempt with other formats
            last_err = e

        # 3) Try text without header (e.g., GloVe txt converted-on-the-fly)
        try:
            self.model = KeyedVectors.load_word2vec_format(file_path, binary=False, no_header=True, limit=max_num_vector)
            super()._read()
            return
        except Exception as e:
            last_err = e

        # If all attempts failed, re-raise the last error for debuggability
        raise last_err

    def _read(self):
        self.words = [self.model.index_to_key[i] for i in range(len(self.model.index_to_key))]
        self.emb_size = self.model[self.model.key_to_index[self.model.index_to_key[0]]]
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
