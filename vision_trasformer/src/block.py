import torch
from torch import nn
from multiHeadAttention import MultiHeadAttention
from mlp import MLP

class Block(nn.Module):
    """
    A single transformer block.
    """

    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.layernorm_q = nn.LayerNorm(config["hidden_size"])
        self.layernorm_kv = nn.LayerNorm(config["hidden_size"])
        self.layernorm_2 = nn.LayerNorm(config["hidden_size"])
        self.mlp = MLP(config)
    
    def forward(self, q, kv, output_attentions=False):
        # cross-attention
        norm_q = self.layernorm_q(q)
        norm_kv = self.layernorm_kv(kv)

        attention_output, attention_probs = \
            self.attention(norm_q, norm_kv, output_attentions=output_attentions)
        # Skip connection
        q = q + attention_output
        # Feed-forward network
        mlp_output = self.mlp(self.layernorm_2(q))
        # Skip connection
        q = q + mlp_output
        # Return the transformer block's output and the attention probabilities (optional)
        if not output_attentions:
            return (q, None)
        else:
            return (q, attention_probs)
