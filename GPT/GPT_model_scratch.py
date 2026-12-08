import torch
import torch.nn as nn
from torch.nn import functional as F

# --- hyperparameters ---
torch.manual_seed(1337)
block_size = 256
batch_size = 64
n_embd = 384
n_layer = 6
dropout = 0.2
n_head = 6


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.keys = nn.Linear(n_embd, head_size, bias=False)
        self.queries = nn.Linear(n_embd, head_size, bias=False)
        self.values = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        k = self.keys(x)
        q = self.queries(x)
        v = self.values(x)

        B, T, C = x.shape    
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

    
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, head_size, num_heads):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), #down projection
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(head_size, n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        x = x + self.sa(self.ln1(x)) #residual connections
        x = x + self.ffwd(self.ln2(x))
        return x
    
        
class GPTModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[TransformerBlock(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.layer_norm = nn.LayerNorm(n_embd)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.layer_norm(x)

        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss

    @torch.no_grad()
    def generate(self, idx,  max_new_tokens):
        self.eval() # In order to disable dropout
        for _ in range(max_new_tokens):
            idx_temp = idx[:, -block_size:]
            logits, loss = self(idx_temp)
            logits = logits[: , -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


    
# if __name__ == "__main__":
#     m = GPT()
#     optimizer = m.optimizer
#     max_iters = eval_iters

#     for iter in range(eval_iters):

#         if iter % 1 == 0:
#             losses = m.avg_loss()
#             print(f"step: {iter}| train loss: {losses[0]:.4f}| val loss: {losses[1]:.4f}")

#         xb, yb = get_batch('train')
#         logits, loss = m(xb, yb)
        
#         m.optimizer.zero_grad(set_to_none=True)
#         loss.backward()
#         m.optimizer.step()