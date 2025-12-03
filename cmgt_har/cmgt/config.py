from dataclasses import dataclass

@dataclass
class CMGTConfig:
    # Model dimensions
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dim_ff: int = 512

    # Graph sparsity
    k_intra: int = 8
    k_inter: int = 8
    max_lag: int = 5  # in frames

    # Training
    num_classes: int = 10
    lr: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 100
    warmup_steps: int = 1_000

    # Regularization
    dropout: float = 0.1
    lambda_xmod: float = 0.1
    lambda_edgespars: float = 1e-4
    lambda_attn_ent: float = 5e-2

    # Misc
    device: str = "cuda"
    seed: int = 42
