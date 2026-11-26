# GeoNull: Magnitude-Direction Decoupling in Cross-Modal Attention for RGB-T Visual Grounding

Official repository for the paper **"GeoNull: Magnitude-Direction Decoupling in Cross-Modal Attention for RGB-T Visual Grounding"**.

## Status
- [x] Paper submitted (under review)
- [ ] Training & inference code for GeoNull (LocateAnything-3B)
- [ ] Multi-scenario RGB-T Object Detection benchmark annotations & cleaning scripts
- [ ] LLVIP-REC referring expression comprehension benchmark & evaluation scripts
- [ ] Pretrained checkpoints

Code, benchmarks, and model weights will be released here upon paper acceptance.

## Overview
We propose the **Geometry-Null Operator (GeoNull)** via dual-dimension tensor augmentation to decouple cross-modal matching direction and feature injection magnitude within a single scaled dot-product attention operation:
- **Epipolar Geometry Operator (Geo):** Reformulates epipolar Mahalanobis distance bias into a 4D homogeneous query-key inner product.
- **Null-State Gating Operator (Null):** Appends a zero-valued null token with a learnable per-head threshold to modulate thermal feature injection without static output bias, preserving FlashAttention-2 compatibility.

## Contact
For questions regarding the paper or benchmarks, please contact the corresponding author: Xiaobo Lu (`xblu2013@126.com`).
