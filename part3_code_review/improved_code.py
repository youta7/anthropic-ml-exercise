import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer models.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(1))

    def forward(self, x):
        # x: (seq_len, batch_size, d_model)
        return x + self.pe[: x.size(0)]


class TransformerModel(nn.Module):
    """
    Transformer-based language model with positional encoding and causal masking.
    """

    def __init__(self, vocab_size, d_model, nhead, num_layers, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            activation="gelu",
            batch_first=False,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x, src_mask=None):
        """
        x: (seq_len, batch_size)
        """
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.positional_encoding(x)
        x = self.transformer(x, mask=src_mask)
        return self.fc(x)


def generate_causal_mask(seq_len, device):
    """
    Generates an upper-triangular causal mask.
    """
    return torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=device),
        diagonal=1,
    )


def train_model(model, dataloader, epochs=10, lr=3e-4, device="cuda"):
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    for epoch in range(epochs):
        total_loss = 0.0

        for inputs, targets in dataloader:
            # inputs, targets: (batch_size, seq_len)
            inputs = inputs.to(device).transpose(0, 1)
            targets = targets.to(device).transpose(0, 1)

            mask = generate_causal_mask(inputs.size(0), device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                outputs = model(inputs, src_mask=mask)
                loss = loss_fn(
                    outputs.reshape(-1, outputs.size(-1)),
                    targets.reshape(-1),
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1} | Loss: {total_loss:.4f}")
