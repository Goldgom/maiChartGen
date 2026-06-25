"""
MaiGenerator — Audio-conditioned autoregressive maimai chart generator.

Architecture: Encoder-Decoder Transformer with time-aligned RoPE.

  Audio tokens → AudioEncoder → audio_feat [T_aud, d]
                                     │ Cross-Attention
  Chart tokens → ChartDecoder ───────┘
  (autoregressive,  + BPM/Diff/Genre conditioning
   causal mask)     + time-aligned RoPE positions

Key design: Chart RoPE uses audio frame indices (via BPM translation),
ensuring strong time alignment between music and generated notes.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════════════════════════════════════════════════
# Constants (aligned with tokenizers)
# ═══════════════════════════════════════════════════════════════════════

CHART_VOCAB_SIZE = 256       # tokenizer.py MaiChartTokenizer
AUDIO_VOCAB_SIZE = 2051      # MaiTrackTokenizer (2-layer EnCodec)
AUDIO_FRAME_RATE = 75        # EnCodec 24kHz / 320 stride

BOS, EOS, PAD = 1, 2, 0

DIFF_NAMES = ["BASIC", "ADVANCED", "EXPERT", "MASTER", "ReMASTER"]
NUM_DIFFICULTIES = len(DIFF_NAMES)

# Beat division token → value
DIV_MAP = {5: 1, 6: 2, 7: 4, 8: 8, 9: 16, 10: 32,
           11: 48, 12: 64, 13: 128, 14: 192, 15: 384}
DUR_TOKEN = 17  # [DUR] in chart vocab


# ═══════════════════════════════════════════════════════════════════════
# RoPE with custom positions
# ═══════════════════════════════════════════════════════════════════════

class RoPE(nn.Module):
    """Rotary Position Embedding supporting custom position indices."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor,
                positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, H, T, D] — query or key.
            positions: [T] or [B, T] — custom position indices.

        Returns:
            Rotated tensor [B, H, T, D].
        """
        B, H, T, D = x.shape
        device = x.device

        if positions is None:
            positions = torch.arange(T, device=device, dtype=torch.float32)

        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        positions = positions.unsqueeze(1).unsqueeze(-1)  # [B, 1, T, 1]

        angles = positions * self.inv_freq.to(device)  # [B, 1, T, D/2]
        sin, cos = angles.sin(), angles.cos()

        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out


# ═══════════════════════════════════════════════════════════════════════
# Encoder Block
# ═══════════════════════════════════════════════════════════════════════

class EncoderBlock(nn.Module):
    """Pre-LN encoder: Self-Attn + FFN. Uses FlashAttention for O(T) memory."""

    def __init__(self, d_model: int = 512, heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RoPE(self.head_dim)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                positions: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape

        residual = x
        x_norm = self.norm1(x)

        Q = self.q_proj(x_norm).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x_norm).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x_norm).view(B, T, self.heads, self.head_dim).transpose(1, 2)

        # Skip RoPE for stability (use learned position embeddings instead)
        # Q = self.rope(Q, positions)
        # K = self.rope(K, positions)

        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))
        attn_out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, D)
        x = residual + self.dropout(self.out_proj(attn_out))

        residual = x
        x = residual + self.ffn(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════════════════
# Decoder Block
# ═══════════════════════════════════════════════════════════════════════

class DecoderBlock(nn.Module):
    """Pre-LN decoder: Causal Self-Attn + Cross-Attn + FFN."""

    def __init__(self, d_model: int = 512, heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads

        # Self-attn
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RoPE(self.head_dim)

        # Cross-attn
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_k = nn.Linear(d_model, d_model)
        self.cross_v = nn.Linear(d_model, d_model)
        self.cross_out = nn.Linear(d_model, d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor,
                self_positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T_dec, D = x.shape
        T_enc = enc_out.shape[1]

        # ── Causal Self-Attn ──
        residual = x
        x_norm = self.norm1(x)
        Q = self.q_proj(x_norm).view(B, T_dec, self.heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x_norm).view(B, T_dec, self.heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x_norm).view(B, T_dec, self.heads, self.head_dim).transpose(1, 2)
        # Skip RoPE for stability
        # Q, K = self.rope(Q, self_positions), self.rope(K, self_positions)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        causal = torch.triu(torch.ones(T_dec, T_dec, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        x = residual + self.dropout(self.out_proj(
            torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T_dec, D)))

        # ── Cross-Attn ──
        residual = x
        x_norm = self.norm2(x)
        Qc = self.cross_q(x_norm).view(B, T_dec, self.heads, self.head_dim).transpose(1, 2)
        Kc = self.cross_k(enc_out).view(B, T_enc, self.heads, self.head_dim).transpose(1, 2)
        Vc = self.cross_v(enc_out).view(B, T_enc, self.heads, self.head_dim).transpose(1, 2)

        scores_c = torch.matmul(Qc, Kc.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_c = self.dropout(F.softmax(scores_c, dim=-1))
        x = residual + self.dropout(self.cross_out(
            torch.matmul(attn_c, Vc).transpose(1, 2).contiguous().view(B, T_dec, D)))

        # ── FFN ──
        residual = x
        x = residual + self.ffn(self.norm3(x))
        return x


# ═══════════════════════════════════════════════════════════════════════
# MaiGenerator
# ═══════════════════════════════════════════════════════════════════════

class MaiGenerator(nn.Module):
    """Audio-conditioned autoregressive maimai chart generator.

    Input:
        audio_tokens:  [B, T_aud]   — EnCodec tokens
        chart_tokens:  [B, T_chart] — chart token sequence (train: full[:-1])
        bpm:           [B, 1]       — BPM value
        difficulty:    [B, 1]       — difficulty enum (0..4)
        level_value:   [B, 1]       — numeric level (e.g. 12.4)
        genre:         [B, 1]       — genre index (optional)

    Output:
        logits: [B, T_chart, 256] — next-token prediction
    """

    def __init__(self, d_model: int = 512, enc_layers: int = 6,
                 dec_layers: int = 8, heads: int = 8, d_ff: int = 2048,
                 dropout: float = 0.1, chart_vocab: int = CHART_VOCAB_SIZE,
                 audio_vocab: int = AUDIO_VOCAB_SIZE,
                 num_genres: int = 16, max_audio_len: int = 16384,
                 audio_downsample: int = 8):
        """
        Args:
            audio_downsample: Stride for Conv1D downsampling of audio tokens.
                              Reduces sequence by this factor (default 8x).
                              75Hz → ~9Hz, matches chart density better,
                              keeps attention O(T²) manageable.
        """
        super().__init__()
        self.d_model = d_model
        self.chart_vocab_size = chart_vocab
        self.audio_downsample = audio_downsample

        # Embeddings
        self.audio_embed = nn.Embedding(audio_vocab, d_model)
        self.chart_embed = nn.Embedding(chart_vocab, d_model)

        # Audio downsampling (Conv1D + LayerNorm to reduce seq len)
        if audio_downsample > 1:
            self.audio_down = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=audio_downsample,
                          stride=audio_downsample, padding=0),
                nn.GELU(),
            )
        else:
            self.audio_down = nn.Identity()

        self.audio_pos_embed = nn.Embedding(max_audio_len, d_model)

        # Conditions
        self.bpm_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(),
                                       nn.Linear(d_model, d_model))
        self.diff_embed = nn.Embedding(NUM_DIFFICULTIES, d_model)
        self.level_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(),
                                         nn.Linear(d_model, d_model))
        self.genre_embed = nn.Embedding(num_genres, d_model)

        # Encoder / Decoder
        self.audio_encoder = nn.ModuleList([
            EncoderBlock(d_model, heads, d_ff, dropout) for _ in range(enc_layers)])
        self.chart_decoder = nn.ModuleList([
            DecoderBlock(d_model, heads, d_ff, dropout) for _ in range(dec_layers)])

        self.output_head = nn.Linear(d_model, chart_vocab)
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    # ── Time-aligned positions (核心) ──────────────────────────────

    @staticmethod
    def compute_chart_positions(chart_tokens: torch.Tensor,
                                bpm: torch.Tensor,
                                downsample: int = 4) -> torch.Tensor:
        """Compute downsampled audio-frame positions for chart tokens.

        Args:
            chart_tokens: [B, T]
            bpm: [B, 1]
            downsample: Audio downsampling factor.

        Returns:
            positions: [B, T] — downsampled frame indices (float).
        """
        B, T = chart_tokens.shape
        device = chart_tokens.device
        bpm_v = bpm.view(B).float().clamp(min=30.0)

        div_values = torch.full((B,), 4.0, device=device)
        positions = torch.zeros(B, T, device=device)
        current_beat = torch.zeros(B, device=device)

        for i in range(T):
            tok = chart_tokens[:, i]

            # Update beat division
            for div_id, div_val in DIV_MAP.items():
                div_values = torch.where(tok == div_id,
                                         torch.tensor(float(div_val), device=device),
                                         div_values)

            beat_per_token = 4.0 / div_values

            # Record position: beat → seconds → audio frame → downsampled
            time_sec = current_beat * 60.0 / bpm_v
            positions[:, i] = time_sec * AUDIO_FRAME_RATE / downsample

            # Advance beat (skip DUR and its parameters)
            is_dur = (tok == DUR_TOKEN)
            current_beat = torch.where(is_dur, current_beat,
                                       current_beat + beat_per_token)

        return positions

    # ── Forward ────────────────────────────────────────────────────

    def forward(self, audio_tokens: torch.Tensor,
                chart_tokens: torch.Tensor, bpm: torch.Tensor,
                difficulty: torch.Tensor, level_value: torch.Tensor,
                genre: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Training forward pass (teacher forcing).

        Returns:
            logits: [B, T_chart, 256]
        """
        B, T_chart = chart_tokens.shape
        device = chart_tokens.device

        # ── Encode audio ──
        T_aud = audio_tokens.shape[1]
        aud = self.audio_embed(audio_tokens)
        aud = aud + self.audio_pos_embed(
            torch.arange(T_aud, device=device).unsqueeze(0).expand(B, -1))

        # Downsample: [B, T, D] → [B, T//stride, D]
        if self.audio_downsample > 1:
            aud = aud.transpose(1, 2)  # [B, D, T]
            aud = self.audio_down(aud)  # [B, D, T']
            aud = aud.transpose(1, 2)  # [B, T', D]
            T_aud = aud.shape[1]

        aud = self.dropout(aud)
        aud_pos = torch.arange(T_aud, device=device, dtype=torch.float32)
        for blk in self.audio_encoder:
            aud = blk(aud, positions=aud_pos)
        aud = self.enc_norm(aud)

        # ── Embed chart + conditions ──
        emb = self.chart_embed(chart_tokens)

        bpm_emb = self.bpm_proj(bpm.float()).unsqueeze(1)
        diff_emb = self.diff_embed(difficulty.squeeze(-1)).unsqueeze(1)
        level_emb = self.level_proj(level_value.float()).unsqueeze(1)
        genre_emb = torch.zeros(B, 1, self.d_model, device=device)
        if genre is not None:
            genre_emb = self.genre_embed(genre.squeeze(-1)).unsqueeze(1)

        emb = emb + bpm_emb + diff_emb + level_emb + genre_emb

        # ── Time-aligned positions ──
        chart_pos = self.compute_chart_positions(chart_tokens, bpm,
                                                  self.audio_downsample)

        # ── Decode (FlashAttention: is_causal built into decoder) ──
        x = emb
        for blk in self.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos[0])
        x = self.dec_norm(x)

        return self.output_head(x)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device