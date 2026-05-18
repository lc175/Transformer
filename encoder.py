import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)]) #深拷贝


# 层归一化
class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()

        self.a_2 = nn.Parameter(torch.ones(features)) #缩放参数
        self.b_2 = nn.Parameter(torch.zeros(features)) #平移参数
        self.eps = eps


    def forward(self, x):
        mean = x.mean(-1, keepdim=True) #均值
        std = x.std(-1, keepdim=True) #方差
        norm_x = (x - mean) / (std + self.eps) #归一化
        return self.a_2 * norm_x + self.b_2 #缩放和平移

# 残差链接(同时实现层归一化)
class SubLayer(nn.Module):
    def __init__(self, d_model, dropout): #d_model：输入词向量的维度
        super(SubLayer, self).__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

# 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *- (math.log(10000.0) / d_model)) #见原文公式

        # 见原文公式
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe) #注册为缓冲区

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)

# 需要回顾
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1) #键/查询的维度
    key = key.transpose(-2, -1) #形状变为(..., d_k, seq_len_k)
    scores = torch.matmul(query, key) / math.sqrt(d_k) #求第i个查询与第j个键的点积相似度
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9) #掩码
    p_attn = F.softmax(scores, dim=-1) #使每个查询对所有键的注意力权重之和为1
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

# 有点晕，暂时跳过
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_model = d_model
        self.d_k = d_model // n_head #每个头的维度
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None #用于保存最近一次注意力计算的权重矩阵
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            lin(x).view(nbatches, -1, self.n_head, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.n_head * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)


# 位置前馈网络FFN FFN(x)=Max(0,xW1+b1)W2+b2
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff) #升维
        self.w_2 = nn.Linear(d_ff, d_model) #降维
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))
        
#
class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.d_model = d_model
        self.self_attn = self_attn #一个多头注意力模块
        self.feed_forward = feed_forward #一个前馈网络模块
        self.sublayer = clones(SubLayer(d_model, dropout), 2) #第一个用于自注意力，第二个用于前馈网络

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x:self.self_attn(x, x, x, mask)) #执行MultiHeadAttention的forward
        return self.sublayer[1](x, self.feed_forward)

#
class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.layer_norm = LayerNorm(layer.d_model) #最后一个层归一化

    def forward(self, x, mask):
        # x：形状(batch, seq_len, d_model)，通常是词嵌入 + 位置编码
        for layer in self.layers:
            x = layer(x, mask)
        return self.layer_norm(x)















