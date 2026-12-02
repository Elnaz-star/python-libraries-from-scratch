import torch
import torch.nn as nn
import torch.nn.functional as F
import math
def create_casual_mask(seq_len,device=None):
    mask=torch.ones(
        seq_len,seq_len,
        dtype=torch.bool,
        device=device
    )
    mask = torch.tril(mask)
    return mask

def scaled_dot_product_attention(q,k,v, mask=None):
    scores=q@k.transpose(-2,-1)
    d_k=k.shape[-1]
    scores=scores/math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(
            ~mask, float("-inf")
        )

    attention_weights = F.softmax(scores, dim=-1)
    output = attention_weights@v
    return output

class SelfAttention(nn.Module):
    def __init__(self, d_model,d_k,d_v):
        super().__init__()
        self.W_q=nn.Linear(d_model,d_k,bias=False)
        self.W_k=nn.Linear(d_model,d_k,bias=False)
        self.W_v=nn.Linear(d_model,d_v,bias=False)

    def forward(self,x):
        q=self.W_q(x)
        v=self.W_v(x)
        k=self.W_k(x)
        seq_len= x.shape[-2]
        mask=create_casual_mask(seq_len)
        output=scaled_dot_product_attention(q,k,v,mask)
        return output
