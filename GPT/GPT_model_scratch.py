import torch
import torch.nn as nn
from torch.nn import functional as F

# --- hyperparameters ---
torch.manual_seed(1337)
block_size = 256
batch_size = 64
max_iters = 5000
eval_iters = 200
learning_rate = 3e-4
n_embd = 384
n_layer = 6
dropout = 0.2
n_head = 6

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_device(device)

# --- Encoder-Decoder class ---
class Encoder_Decoder:
    # character level encoder-decoder
    def __init__(self):
        self.dataset = open('data/tiakola_lyrics_full.txt', 'r', encoding='utf-8').read()
        self.vocabulary = sorted(set(self.dataset))
        self.vocab_size = len(self.vocabulary)

    def encode_text(self, text):
        char_to_idx = {char: idx for idx, char in enumerate(self.vocabulary)}
        return [char_to_idx[char] for char in text]
    def decode_text(self, numbers):
        idx_to_char = {idx: char for idx, char in enumerate(self.vocabulary)}
        return ''.join([idx_to_char[number] for number in numbers])

# Initializing the data by encoding the corpus
encoder_decoder = Encoder_Decoder()
vocab_size = encoder_decoder.vocab_size
data = torch.tensor(encoder_decoder.encode_text(encoder_decoder.dataset), dtype=torch.long)

# data splitting 85% train/ 15% validation
data_size = data.size(0)
indices = torch.randperm(data.size(0))

data_shuffled = data[indices]
train_data, val_data = data_shuffled[:int(0.85 * data_size)], data_shuffled[int(0.85 * data_size):]

# data loading
def get_batch(split: str):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x, y

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.keys = nn.Linear(n_embd, head_size, bias=False)
        self.queries = nn.Linear(n_embd, head_size, bias=False)
        self.values = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        k = self.keys(x)
        q = self.queries(x)
        v = self.values(x)
        
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        wei = self.dropout(wei)

        tril = torch.tril(torch.ones(block_size, block_size))
        wei = wei.masked_fill(tril == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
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
            nn.Linear(4 * n_embd, n_embd), #up projection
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
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(block_size, n_embd)
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[TransformerBlock(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.layer_norm = nn.LayerNorm(n_embd)

    def forward(self, idx, targets=None):
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(block_size))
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
        for _ in range(max_new_tokens):
            idx = idx[:, -block_size:]
            logits, loss = self(idx)
            logits = logits[: , -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    @torch.no_grad()
    def avg_loss(self):
        splits = ['train', 'val']
        losses = {'train': [], 'val': []}
        self.eval()
        for _ in range(eval_iters):
            for split in splits:
                X, Y = get_batch(split)
                logits, loss = self(X, Y)
                losses[split].append(loss.item())

        self.train()
        return torch.tensor(losses['train']).mean(), torch.tensor(losses['val']).mean()

    
# if __name__ == "__main__":
#     m = BigramModel()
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