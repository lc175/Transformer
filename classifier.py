import torch
import torch.nn as nn

from encoder import *

class TransformerEncoderClassifier(nn.Module):
    def __init__(
            self,
            vocab_size,  # 词表大小
            num_classes,  # 分类类别数
            d_model=128,  # 模型维度
            n_head=4,  # 注意力头数
            d_ff=512,  # 前馈网络中间维度
            num_layers=2,  # 编码器层数
            max_len=128,  # 最大序列长度（用于位置编码）
            dropout=0.1,  # Dropout 比率
            pad_id=0,  # Padding token ID（用于生成 mask）
    ):
        super(TransformerEncoderClassifier, self).__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.dropout = nn.Dropout(dropout)

        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = d_model,
            padding_idx = pad_id
        )
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)

        self.attention = MultiHeadAttention(n_head, d_model, dropout)

        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.encoder_layer = EncoderLayer(d_model, self_attn=self.attention, feed_forward=self.feed_forward, dropout=dropout)
        self.encoder = Encoder(layer=self.encoder_layer, N=num_layers)

        self.linear = nn.Linear(d_model, num_classes)


    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_id).long() #有点没懂

        #第一步：将输入的tokenID序列转换为对应的词向量，input_ids:[batch_size, seq_len]
        x = self.embedding(input_ids)
        #第二步：添加位置编码，x:[batch_size, seq_len, d_model]
        x = self.pos_encoder(x)
        #第三步：将带有位置编码的嵌入序列送入编码器
        encoder_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        encoder_outputs = self.encoder(x, encoder_mask)
        #第四步：将编码器输出平均池化，encoder_output:[batch_size, seq_len, d_model]
        sentence_vector = self.mean_pool(encoder_outputs, attention_mask)
        sentence_vector = self.dropout(sentence_vector)
        #最后：分类
        logits = self.linear(sentence_vector)
        return logits


    def mean_pool(self, encoder_output, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()

        masked_output = encoder_output * mask
        summed = masked_output.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)

        return summed / counts


















