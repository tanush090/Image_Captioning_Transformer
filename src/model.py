
import math
import torch
import torch.nn as nn

from configs.config import (
    D_MODEL,
    NUM_HEADS,
    NUM_DECODER_LAYERS,
    DIM_FEEDFORWARD,
    DROPOUT,
    MAX_LENGTH,
)

# These values must match the tokenizer configuration.
# VOCAB_SIZE and PAD_TOKEN_ID are passed when creating the decoder.


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_length, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_length).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_length, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerDecoderLayer(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        dim_feedforward,
        dropout
    ):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x,
        image_features,
        causal_mask,
        padding_mask
    ):

        # 1. Masked self-attention
        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        x = self.norm1(x + self.dropout1(attention_output))

        # 2. Cross-attention with image features
        attention_output, _ = self.cross_attention(
            query=x,
            key=image_features,
            value=image_features,
            need_weights=False
        )

        x = self.norm2(x + self.dropout2(attention_output))

        # 3. Feed-forward network
        feedforward_output = self.feed_forward(x)

        x = self.norm3(x + self.dropout3(feedforward_output))

        return x


class ImageCaptioningDecoder(nn.Module):

    def __init__(self, vocab_size, pad_token_id):

        super().__init__()

        self.pad_token_id = pad_token_id

        self.visual_projection = nn.Linear(
            768,
            D_MODEL
        )

        self.token_embedding = nn.Embedding(
            vocab_size,
            D_MODEL,
            padding_idx=pad_token_id
        )

        self.positional_encoding = PositionalEncoding(
            d_model=D_MODEL,
            max_length=MAX_LENGTH,
            dropout=DROPOUT
        )

        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(
                d_model=D_MODEL,
                num_heads=NUM_HEADS,
                dim_feedforward=DIM_FEEDFORWARD,
                dropout=DROPOUT
            )
            for _ in range(NUM_DECODER_LAYERS)
        ])

        self.output_projection = nn.Linear(
            D_MODEL,
            vocab_size
        )

        self.embedding_scale = math.sqrt(D_MODEL)

    def forward(self, input_ids, image_features):

        x = self.token_embedding(input_ids)

        x = x * self.embedding_scale

        x = self.positional_encoding(x)

        image_features = self.visual_projection(image_features)

        sequence_length = input_ids.size(1)

        causal_mask = torch.triu(
            torch.ones(
                (sequence_length, sequence_length),
                dtype=torch.bool,
                device=input_ids.device
            ),
            diagonal=1
        )

        padding_mask = input_ids.eq(self.pad_token_id)

        for decoder_layer in self.decoder_layers:

            x = decoder_layer(
                x=x,
                image_features=image_features,
                causal_mask=causal_mask,
                padding_mask=padding_mask
            )

        logits = self.output_projection(x)

        return logits
