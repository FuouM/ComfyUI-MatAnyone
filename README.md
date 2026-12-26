# ComfyUI-MatAnyone

MatAnyone in ComfyUI (Remove background)

Stable Video Matting with Consistent Memory Propagation: <https://github.com/pq-yang/MatAnyone>

Scaling Video Matting via a Learned Quality Evaluator: <https://github.com/pq-yang/MatAnyone2>

Sparse Memory Propagation for Efficient High-Resolution Video Matting (MatAnyone-E): <https://github.com/Shuyun-Wang/MatAnyone-E>

Download `matanyone.pth` from <https://github.com/pq-yang/MatAnyone?tab=readme-ov-file#download-model>

Download `matanyone2.pth` from <https://github.com/pq-yang/MatAnyone2?tab=readme-ov-file#-inference>

Download `matanyone_e.pth` (126 MB) from <https://github.com/Shuyun-Wang/MatAnyone-E/releases/tag/v1.0.0>

```bash
checkpoint/
    matanyone.pth
    matanyone2.pth
    matanyone_e.pth
```

https://github.com/user-attachments/assets/f1805028-92ed-40b7-8bf5-85f1a3ddbe25

## Workflow

The extension now includes the `MatAnyone2Video` node, which runs the improved MatAnyoneV2 model for higher-quality and more robust video matting.

**Workflow**: [workflow/workflow_mat_anyone.json](workflow/workflow_mat_anyone.json)

![matanyone_example](workflow/mat_anyone_preview.png)
(Not a workflow-embedded image)

Inputs:

- src_video
- `forground_mask` (`IMAGE`) or `foreground_MASK` (`MASK`): The input mask. IMAGE option will automatically convert a black/white image to a mask. At least one option must be given.
- `solid_color` (optional): The solid color to create a screen. Defaults to Green Screen.
- `mask_frame`: The input mask's index (defaults to 0). Support first (0), last and middle frame.
- `n_warmup`: Number of iterations to warm up the model. Defaults to 10.

**Memory Management Inputs**:

- `max_internal_size` (optional): Resizes the internal processing resolution to save memory (e.g., 360, 480). Default is -1 (full resolution).
- `max_mem_frames` (optional): The number of key frames kept in high-resolution working memory. Default is 5.
- `use_long_term` (optional): Limits active memory scaling by compressing older frames into long-term prototype memories, preventing OOM over time. Default is False. (Useful for long videos)

Your input mask won't actually be in the final matte. Instead, the warmup process generate a new input mask, which is then propagated throughout the video.

Additional Inputs for V2:

- `r_erode` (optional): The radius for morphological erosion applied to the `foreground_mask` before processing (defaults to 0). Useful for refining rough masks.
- `r_dilate` (optional): The radius for morphological dilation applied to the `foreground_mask` before processing (defaults to 0).

### MatAnyone-E

The `MatAnyone-E` node takes the same inputs as `MatAnyone2`, plus `compile_model`. It is meant for high-resolution video: it matches against the full memory only where a low-resolution pass is unsure. Its authors report 14 times the speed of MatAnyone 2 at 4K, with 3.2 GB of peak GPU memory (one H200, compiled model).

- `compile_model` (optional): Compiles the model with `torch.compile`, which needs `triton`. Default is False. Each new resolution takes about a minute to compile, then frames are faster, so it pays off on long videos or repeated runs. The compiled kernels are kept in `.cache/`, which shortens the first run after a restart. The matte can differ slightly from the uncompiled one.
- The speed-up needs frames with a shorter side of at least 720 px. Smaller ones, or a `max_internal_size` under 720, run MatAnyone 2's dense matching.
- Code and weights are under the [S-Lab License 1.0](src/matanyone_e/LICENSE): non-commercial use only.

## Credit

```cite
@InProceedings{yang2025matanyone,
    title     = {{MatAnyone}: Stable Video Matting with Consistent Memory Propagation},
    author    = {Yang, Peiqing and Zhou, Shangchen and Zhao, Jixin and Tao, Qingyi and Loy, Chen Change},
    booktitle = {arXiv preprint arXiv:2501.14677},
    year      = {2025}
}

@InProceedings{yang2026matanyone2,
   title     = {{MatAnyone 2}: Scaling Video Matting via a Learned Quality Evaluator},
   author    = {Yang, Peiqing and Zhou, Shangchen and Hao, Kai and Tao, Qingyi},
   booktitle = {CVPR},
   year      = {2026}
}

@article{wang2026matanyonee,
   title     = {{MatAnyone-E}: Sparse Memory Propagation for Efficient High-Resolution Video Matting},
   author    = {Wang, Shuyun and Zhou, Shangchen and Yang, Peiqing and Dai, Yuekun and Yu, Xin and Loy, Chen Change},
   journal   = {arXiv preprint arXiv:2610.35724},
   year      = {2026}
}
```
