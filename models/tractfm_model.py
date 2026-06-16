import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint



class PointNetEncoder2(nn.Module):
    """
    A PointNet-inspired encoder. It uses max-pooling for invariance and is also very efficient.
    """
    def __init__(self, args):
        super().__init__()

        self.embedding_dim = args.encoder_cfg_final_embedding_dim
        hidden_dim1, hidden_dim2 = args.encoder_cfg_dims[:2]
        self.conv1 = torch.nn.Conv1d(3, hidden_dim1, 1)
        self.conv2 = torch.nn.Conv1d(hidden_dim1, hidden_dim2, 1)
        self.conv3 = torch.nn.Conv1d(hidden_dim2, self.embedding_dim, 1)

        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=hidden_dim1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=hidden_dim2)
        self.norm3 = nn.GroupNorm(num_groups=16, num_channels=self.embedding_dim)
        
    def forward(self, x):
        # Input: (batch, 3, num_points)
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = self.norm3(self.conv3(x))
        x = torch.max(x, 2, keepdim=False)[0]

        return x


class AttentionBlock(nn.Module):
    """
    A Transformer-style self-attention block to capture global context.
    """
    def __init__(self, args):
        super().__init__()
        self.embedding_dim = args.encoder_cfg_final_embedding_dim
        self.num_heads = args.feat_encoder_cfg_attn_num_head

        self.layer_norm1 = nn.LayerNorm(self.embedding_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=self.embedding_dim,
            num_heads=self.num_heads,
            dropout=args.dropout,
            batch_first=True # Expects (N, L, E) input shape
        )
        
        # Feed-forward part
        self.layer_norm2 = nn.LayerNorm(self.embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        )

    def forward(self, x):
        def _checkpointed_attention(input_x):
            x_reshaped = input_x.unsqueeze(0)
            residual = x_reshaped
            x_norm = self.layer_norm1(x_reshaped)
            attn_output, _ = self.attention(x_norm, x_norm, x_norm)
            return (attn_output + residual).squeeze(0) # 返回 (N, E)

        def _checkpointed_ffn(input_x):
            x_reshaped = input_x.unsqueeze(0)
            residual = x_reshaped
            x_norm = self.layer_norm2(x_reshaped)
            ffn_output = self.ffn(x_norm)
            return (ffn_output + residual).squeeze(0)

        assert x.dim() == 2, "Input must be (N, E)"
        x = checkpoint(_checkpointed_attention, x, use_reentrant=False)
        x = checkpoint(_checkpointed_ffn, x, use_reentrant=False)
        
        return x

    def forward_raw(self, x):
        # The input is (N, E), but MultiheadAttention expects (N, L, E)
        # where L is sequence length. Here, N is the "batch" and L is 1.
        # Let's treat N as the sequence length, so we reshape to (1, N, E).
        x_reshaped = x.unsqueeze(0) # Shape: (1, N, E)

        # First residual connection (Attention)
        residual = x_reshaped
        x_norm = self.layer_norm1(x_reshaped)
        attn_output, _ = self.attention(x_norm, x_norm, x_norm)
        x = attn_output + residual

        # Second residual connection (Feed-forward)
        residual = x
        x_norm = self.layer_norm2(x)
        ffn_output = self.ffn(x_norm)
        x = ffn_output + residual
        
        return x.squeeze(0) # Reshape back to (N, E)


class AttnExcgClassifier(nn.Module):
    def __init__(self, args, num_classes, encoder):
        super().__init__()
        self.streamline_encoder = encoder
        self.embedding_dim = args.encoder_cfg_final_embedding_dim

        self.feat_encoder = nn.Sequential(*[AttentionBlock(args) for _ in range(args.feat_encoder_num_blocks)]) if args.feat_encoder_num_blocks > 0 else None
        
        self.classifier_head = nn.Sequential(
            nn.Linear(self.embedding_dim, args.classifier_cfg_dims[0]),
            nn.LayerNorm(args.classifier_cfg_dims[0]),
            nn.ReLU(),
            nn.Linear(args.classifier_cfg_dims[0], args.classifier_cfg_dims[1]),
            nn.Dropout(p=0.3),
            nn.LayerNorm(args.classifier_cfg_dims[1]),
            nn.ReLU(),
            nn.Linear(args.classifier_cfg_dims[1], num_classes)
        )

    def forward(self, x):
        x = self.streamline_encoder(x)
        if self.feat_encoder:
            x = self.feat_encoder(x)
        
        x = self.classifier_head(x)
        # x = checkpoint(self.classifier_head, x, use_reentrant=False)
        
        return x


class ModelWrapper(nn.Module):
    """
    A wrapper that builds and manages a classifier and its corresponding encoder
    based on command-line arguments.
    """
    def __init__(self, args, num_classes, device):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self.device = device
        
        # The actual model is built and stored in self.model
        self.model = self._build_model()
        
        # Move the entire model to the specified device
        self.to(self.device)

    def _build_encoder(self):
        """Factory function to build the encoder based on args."""
        encoder_type = self.args.encoder_cfg_type.lower()
        if encoder_type == 'pointnet2':
            return PointNetEncoder2(self.args)
        else:
            raise ValueError(f"Unknown encoder_type: {self.args.encoder_cfg_type}")

    def _build_model(self):
        """Factory function to build the final classifier model."""
        encoder = self._build_encoder()
        classifier_type = self.args.model_name.lower()
        if classifier_type == 'attnexcgclassifier':
            return AttnExcgClassifier(self.args, self.num_classes, encoder)
        else:
            raise ValueError(f"Unknown classifier_type: {self.args.model_name}")

    def forward(self, *input_args, **input_kwargs):
        """Passes the input to the underlying model's forward method."""
        return self.model(*input_args, **input_kwargs)
