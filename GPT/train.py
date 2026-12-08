from GPT_model_scratch import GPTModel, block_size, batch_size
import torch
from torch import nn

max_iters = 1500
eval_interval = 50
learning_rate = 3e-4
eval_iters = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_device(device)
torch.set_float32_matmul_precision('high')

# --- Encoder-Decoder class ---
class Encoder_Decoder:
    # character level encoder-decoder
    def __init__(self):
        self.dataset = open('data/tiakola_lyrics_full.txt', 'r', encoding='utf-8').read()
        self.vocabulary = sorted(set(self.dataset))
        self.vocab_size = len(self.vocabulary)
        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocabulary)}
        self.idx_to_char = {idx: char for idx, char in enumerate(self.vocabulary)}

    def encode_text(self, text):
        return [self.char_to_idx[char] for char in text]
    def decode_text(self, numbers):
        return ''.join([self.idx_to_char[number] for number in numbers])

# Initializing the data by encoding the corpus
encoder_decoder = Encoder_Decoder()
vocab_size = encoder_decoder.vocab_size
data = torch.tensor(encoder_decoder.encode_text(encoder_decoder.dataset), dtype=torch.long)

# data splitting 85% train/ 15% validation
n = int(0.85 * len(data))
train_data, val_data = data[:n], data[n:]


# data loading
def get_batch(split: str):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x, y

@torch.no_grad()
def avg_loss(model: nn.Module):
    splits = ['train', 'val']
    losses = {'train': [], 'val': []}
    model.eval()
    for _ in range(eval_iters):
        for split in splits:
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[split].append(loss.item())

    model.train()
    return torch.tensor(losses['train']).mean(), torch.tensor(losses['val']).mean()

m = GPTModel(vocab_size)
print(sum(p.numel() for p in m.parameters())/1e6,"M parameters")
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for iter in range(max_iters):

    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = avg_loss(m)
        print(f"step: {iter}| train loss: {losses[0]:.4f}| val loss: {losses[1]:.4f}")

    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(m.state_dict(), "gpt_tiakola.pt")