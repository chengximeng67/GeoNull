# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to pretrained model or model identifier from huggingface.co/models'}
    )
    vision_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to pretrained model or model identifier from huggingface.co/models'}
    )
    llm_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to pretrained model or model identifier from huggingface.co/models'}
    )
    mlp_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to pretrained model or model identifier from huggingface.co/models'}
    )
    freeze_llm: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the LLM decoder.'},
    )
    freeze_backbone: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the vision backbone of the model.'},
    )
    freeze_mlp: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the MLP layers of the model.'},
    )
    unfreeze_vit_layers: int = field(
        default=0,
        metadata={'help': 'Specify the number of ViT layers to unfreeze. Default is 0.'},
    )
    vision_select_layer: int = field(
        default=-1,
        metadata={'help': 'Specify the layer of ViT feature map to use. Default is last layer.'},
    )
    use_backbone_lora: int = field(
        default=0,
        metadata={'help': 'Set the LoRA adapter rank for the backbone model. Default is 0.'}
    )
    use_llm_lora: int = field(
        default=0,
        metadata={'help': 'Set the LoRA adapter rank for the LLM. Default is 0.'}
    )
    unfreeze_lm_head: bool = field(
        default=False,
        metadata={'help': "Set to True to unfreeze the language model's head."},
    )
    use_custom_trainer: bool = field(
        default=False,
        metadata={'help': 'Set to True to enable the use of a custom trainer.'},
    )
    grad_checkpoint: Optional[bool] = field(
        default=False,
        metadata={'help': 'Set to True to use gradient checkpointing.'},
    )
    save_every_n_hours: int = field(
        default=4,
    )
    freeze_backbones: Optional[str] = field(
        default=None
    )
    lr_scale: Optional[str] = field(
        default=None,
        metadata={'help': "available: [None, 'vision_model: 0.1, mlp: 1.0, llm: 1.0']"}
    )
    use_fp8: bool = field(
        default=False,
        metadata={'help': 'Set to True to use fp8.'}
    )
    mlp_connector_layers: int = field(
        default=2,
        metadata={'help': 'Set the number of MLP connector layers. Default is 2.'}
    )
    chat_template_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to chat template file.'}
    )
    processor_config_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to processor config file.'}
    )
    preprocessor_config_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to preprocessor config file.'}
    )
    block_size: int = field(
        default=4,
        metadata={'help': 'block size of mask token.'},
    )
    causal_attn: bool = field(
        default=False,
        metadata={'help': 'causal attention or not. default to False.'},
    )
    attn_implementation: Optional[str] = field(
        default='magi',
        metadata={'help': 'attention implementation: magi, flash_attention_2, sdpa, eager.'},
    )
    expected_mask_repeat_times: int = field(
        default=3,
        metadata={'help': 'expected mask repeat time.'},
    )
    enable_spatial_alignment: bool = field(
        default=False,
        metadata={'help': (
            'Enable the F_spatial cross-spectral spatial alignment operator '
            '(StereoGeoAlignment V3.1, multi-depth plane+parallax geometric bias '
            'in the augmented FlashAttention) in the MoonViT encoder (all layers '
            'by default via spatial_apply_layers, 32-dim dual-homogeneous '
            'analytic dual + 16-dim residual, 192-dim tile, plus the vacuum '
            'baseline token). The flag is serialized into config.json so that '
            'trust_remote_code checkpoints activate the operator.'
        )},
    )
    spatial_align_bottleneck: int = field(
        default=144,
        metadata={'help': 'Bottleneck dim of the F_spatial operator (144 -> augmented 160).'},
    )
    spatial_disparity_heads: int = field(
        default=8,
        metadata={'help': (
            'Number of depth-quantile disparity heads of the Stereo-Geo '
            'adapter (8 heads cover 8 depth layers; model spec 1152/144).'
        )},
    )
    spatial_apply_layers: str = field(
        default="all",
        metadata={'help': (
            'F_spatial injection layer spec: "all" (inject after every block), '
            '"final" (after all blocks, legacy), "a-b" 1-based range (e.g. "6-26" '
            '= inject after 0-based blocks 5..25), or comma-separated layer '
            'indices, negatives count from the end '
            '(e.g. "-4,-3,-2" = inject after 27-layer blocks 24/25/26).'
        )},
    )
    spatial_use_geo_channel: bool = field(
        default=True,
        metadata={'help': (
            'Ablation switch for the F_spatial geometric channel: False degrades '
            'every layer adapter to a pure 144-dim semantic cross-modal attention '
            '(the 24-dim analytic dual + 24-dim per-head residual are dropped and '
            'their submodules are not constructed). True (default) = full 192-dim '
            'geometric tile. Serialized into config.json for ablation runs.'
        )},
    )
    spatial_use_vacuum_state: bool = field(
        default=True,
        metadata={'help': (
            'V3.1 vacuum-baseline token in StereoGeoAlignment: one zero-value key '
            'appended per segment whose logit equals the learned tau barrier, so '
            'softmax gains an abstention option (cold/noisy TIR delivers zero). '
            'Requires spatial_use_geo_channel=True (forced off otherwise). '
            'Serialized into config.json for trust_remote_code activation.'
        )},
    )
    spatial_use_geo_bias: bool = field(
        default=True,
        metadata={'help': (
            'If False, zeroes the K-side geometry segments (analytic + residual) '
            'while keeping the 192-dim layout and vacuum token intact. '
            'Real TIR tokens lose geometry bias; vacuum logit still equals '
            'mean_h(tau_eff). Requires spatial_use_geo_channel=True. '
            'Serialized into config.json for trust_remote_code activation.'
        )},
    )
    spatial_use_umf_gate: bool = field(
        default=False,
        metadata={'help': (
            'External UMFNet-style confidence gating on the ViT-side '
            'F_spatial residual exit (UmfConfidenceGate: per-modality lightweight '
            'log-variance heads -> InvU (Eq.6) -> Conf(p) (Eq.5) multiplicative '
            'gate on the injected TIR residual). This is the mechanism-PK '
            'competitor of the endogenous vacuum state v: run with '
            'spatial_use_vacuum_state=False and spatial_use_geo_channel=True. '
            'Orthogonal to the geometric channel; serialized into config.json.'
        )},
    )
    umf_logvar_hidden: int = field(
        default=64,
        metadata={'help': (
            'Hidden width of the per-modality log-variance heads of '
            'UmfConfidenceGate (shared by ViT-side and projection-pathway '
            'gates; ~148K params per gated operator at 64).'
        )},
    )
    spatial_align_mode: str = field(
        default='geo',
        metadata={'help': (
            'ViT-side alignment mechanism: "geo" (epipolar geometric bias g, '
            'default) or "umf_uam" (UMFNet-style Uncertainty Alignment Module: '
            'pixel-wise latent Gaussians + reparameterization + cross-modal '
            'consistency attention, implicit alignment without geometry). '
            '"umf_uam" is mutually exclusive with use_geo_channel/'
            'use_vacuum_state/use_geo_bias (forced off in the training entry).'
        )},
    )
    umf_latent_dim: int = field(
        default=144,
        metadata={'help': (
            'Latent dimension of the UMFNet UAM Gaussian latent (both ViT-side '
            'and projection-pathway UAM slots; localized to the semantic '
            'bottleneck width).'
        )},
    )
    umf_kl_weight: float = field(
        default=1e-3,
        metadata={'help': (
            'Weight of the UAM KL regularizer (paper Eq.3/9; the paper does not '
            'state the value). 0 disables the term. Serialized into '
            'vision_config for trust_remote_code checkpoints.'
        )},
    )
    enable_projection_alignment: bool = field(
        default=False,
        metadata={'help': (
            'Projection-pathway cross-spectral alignment (ViT exit -> patch_merger '
            '-> mlp1 pathway): after the MoonViT encoder exit, and BEFORE '
            '_drop_tir_streams destroys the TIR blocks, run n_blocks cross-attention '
            'operators that REUSE the ViT-side StereoGeoAlignment implementation '
            'verbatim (192-dim tile = 144 semantic + 32 analytic + 16 residual, '
            'FA2-native GEMM gradients, vacuum-baseline token with the same scale '
            'closure). Serialized into vision_config for trust_remote_code activation.'
        )},
    )
    proj_align_n_blocks: int = field(
        default=3,
        metadata={'help': (
            'Projection-pathway fusion: number of stacked Pre-Norm fusion blocks '
            '(DualVision base). K/V are always the original TIR features; the RGB (Q) '
            'stream is updated per block.'
        )},
    )
    proj_align_bottleneck: int = field(
        default=144,
        metadata={'help': 'Projection-pathway alignment: semantic bottleneck dim.'},
    )
    proj_disparity_heads: int = field(
        default=8,
        metadata={'help': 'Projection-pathway alignment: per-head disparity hypotheses.'},
    )
    proj_align_n_heads: int = field(
        default=8,
        metadata={'help': (
            'Projection-pathway fusion: attention heads of the full-width QKVO wrapper '
            '(DualVision base: embed_dim -> embed_dim, head_dim = embed_dim / n_heads = 144; '
            'each head carries 4 analytic + 2 residual geometry dims + 10 zero pad = 160-tile).'
        )},
    )
    proj_use_geo_channel: bool = field(
        default=True,
        metadata={'help': 'Projection-pathway alignment: geometric channel (g operator) on/off.'},
    )
    proj_use_vacuum_state: bool = field(
        default=True,
        metadata={'help': 'Projection-pathway alignment: vacuum-baseline token (v operator) on/off.'},
    )
    proj_use_geo_bias: bool = field(
        default=True,
        metadata={'help': 'Projection-pathway alignment: K-side geometry bias on/off.'},
    )
    proj_use_umf_gate: bool = field(
        default=False,
        metadata={'help': (
            'External UMFNet-style confidence gating on each projection-pathway '
            'fusion block (UmfConfidenceGate gates the cross-modal attention '
            'residual per block). Mechanism-PK competitor of the vacuum state v: '
            'run with proj_use_vacuum_state=False and proj_use_geo_channel=True. '
            'Serialized into config.json for trust_remote_code activation.'
        )},
    )
    proj_align_mode: str = field(
        default='geo',
        metadata={'help': (
            'Projection-pathway alignment mechanism: "geo" (geometric+'
            'vacuum attention slot, default) or "umf_uam" (UMFNet UAM slot; '
            'mutually exclusive with the geometric channel / vacuum state).'
        )},
    )
    proj_fusion_init_mode: str = field(
        default='identity',
        metadata={'help': (
            'Projection-pathway fusion base init: "identity" zero-inits the residual '
            'outputs (operator out_proj + FFN fc_out) for bitwise passthrough cold '
            'start; "xavier" replicates the DualVision original.'
        )},
    )
    proj_attn_dropout: float = field(
        default=0.1, metadata={'help': 'Projection fusion: attention dropout.'})
    proj_resid_dropout: float = field(
        default=0.1, metadata={'help': 'Projection fusion: both residual dropouts.'})
    proj_ffn_dropout: float = field(
        default=0.1, metadata={'help': 'Projection fusion: FFN dropout.'})
    proj_ffn_mult: float = field(
        default=4.0, metadata={'help': 'Projection fusion: FFN expansion multiplier.'})
    proj_ffn_gated: bool = field(
        default=True, metadata={'help': 'Projection fusion: SwiGLU (True) vs GELU MLP.'})
    single_stream_exit: bool = field(
        default=True,
        metadata={'help': (
            'Route B (dual-in single-out): the MoonViT encoder still consumes '
            'both RGB and TIR images for in-encoder physical fusion, but its '
            'exit delivers ONLY the fused visible-light stream to the LLM '
            '(TIR tokens are destroyed before patch_merger). The flag is '
            'serialized into vision_config so trust_remote_code checkpoints '
            'inherit it. Requires single-slot prompts (<image-1> only).'
        )},
    )

@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    max_seq_length: Optional[int] = field(
        default=2048,
        metadata={
            'help': (
                'The maximum total input sequence length after tokenization. Sequences longer '
                'than this will be truncated, sequences shorter will be padded.'
            )
        },
    )
    meta_path: Optional[str] = field(
        default=None,
        metadata={'help': 'The path of the meta file of datasets.'},
    )
    neftune_alpha: Optional[float] = field(
        default=None,
        metadata={'help': 'The noise_alpha value for NEFTune. Default is None.'},
    )
    n_frames: Optional[int] = field(
        default=16,
        metadata={'help': 'The number of frames for the video. Default is 16.'},
    )
    sequence_parallel_degree: int = field(
        default=1,
        metadata={'help': 'Sequence parallelism degree. Default is 1.'}
    )
    ring_sequence_parallel_degree: int = field(
        default=1,
        metadata={'help': 'Sequence parallelism ring degree. Default is 1.'}
    )
    sample_length_div: int = field(
        default=1,
        metadata={'help': 'Specify the division of sample length. Default is 1.'}
    )
    use_onelogger: bool = field(   
        default=False,
        metadata={'help': 'Set to True to use one logger.'}
    )
    use_online_packing: bool = field(
        default=True,
        metadata={'help': 'Set to True to use online packing.'}
    )
    video_total_pixels: int = field(
        default=16384 * 28 * 28 * 0.8,
        metadata={'help': 'The total number of pixels for the video. Default is 32000 * 28 * 28 * 0.9.'}
    )
    max_frames: int = field(
        default=64,
        metadata={'help': 'The maximum number of frames for the video. Default is 16.'}
    )
    target_fps: int = field(
        default=2,
        metadata={'help': 'The target FPS for the video. Default is 2.'}
    )
    max_num_tokens_per_sample: int = field(
        default=32768,
        metadata={'help': 'Maximum tokens allowed in one raw sample; longer samples are skipped.'}
    )
    max_num_tokens: int = field(
        default=36864,
        metadata={'help': 'Hard limit on tokens in a packed batch; flush if adding a sample would exceed it.'}
    )
    packing_buffer_size: int = field(
        default=32,
        metadata={'help': 'The buffer size for the packing. Default is 32.'}
    )
    sample_log_interval: int = field(
        default=100,
        metadata={'help': 'Log image count every N steps. Default is 100.'}
    )
    auto_thinking_handler: bool = field(
        default=False,
        metadata={'help': 'Set to True to auto handle thinking mode format. Default is False.'}
    )