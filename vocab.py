class Vocabulary:
    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.token_to_id = {
            self.pad_token: 0,
            self.unk_token: 1,
        }
        self.id_to_token = {
            0: self.pad_token,
            1: self.unk_token,
        }

    def __len__(self):
        return len(self.token_to_id)

    @property
    def pad_id(self):
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self):
        return self.token_to_id[self.unk_token]

    def tokenize(self, text):
        text = str(text).strip()
        if " " in text:
            return text.split()
        return list(text)

    def build_vocab(self, texts):
        token_freq = {}
        for text in texts:
            for token in self.tokenize(text):
                token_freq[token] = token_freq.get(token, 0) + 1

        for token, freq in token_freq.items():
            if freq >= self.min_freq and token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token

    def encode(self, text, max_len):
        tokens = self.tokenize(text)
        input_ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        input_ids = input_ids[:max_len]

        attention_mask = [1] * len(input_ids)
        padding_len = max_len - len(input_ids)

        if padding_len > 0:
            input_ids += [self.pad_id] * padding_len
            attention_mask += [0] * padding_len

        return input_ids, attention_mask

    def decode(self, input_ids, skip_special_tokens=True):
        tokens = []
        for idx in input_ids:
            token = self.id_to_token.get(int(idx), self.unk_token)
            if skip_special_tokens and token in {self.pad_token, self.unk_token}:
                continue
            tokens.append(token)
        return tokens

