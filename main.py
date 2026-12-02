import torch
from deeplearning.attention import SelfAttention

x = torch.randn(2, 5, 64)

model = SelfAttention(d_model=64, d_k=32, d_v=16)

output = model(x)

print(output.shape)