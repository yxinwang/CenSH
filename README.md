# CenSH

MATLAB implementation of **Center-Structured Hashing for Non-Exemplar Incremental Cross-Modal Retrieval** by Yongxin Wang, Manling Peng, Xiushan Nie, Zhen-Duo Chen, Xin Luo, and Xin-Shun Xu. Accepted for publication in *IEEE Transactions on Circuits and Systems for Video Technology* on December 26, 2026.

CenSH builds a bank of constant-weight hash centers, learns shared binary codes for each incoming chunk, and updates image and text projections from accumulated statistics.

## Quick start

1. Use MATLAB R2017b or later. The center solver uses MATLAB's \`decomposition\` function.
2. [Download the source datasets and prepare the MAT files](datasets/download.md#dataset-downloads). For the default run, place `MIRFLICKR_clip.mat` in `datasets/`. The download links provide raw inputs for feature extraction.
3. From the repository root, run

\`\`\`matlab
main_demo
\`\`\`

The default run evaluates 16-bit codes on MIRFlickr-25K over nine incremental rounds. The script prints image-to-text and text-to-image MAP at each round, followed by the final and mean scores.

## Code guide

| File | Purpose |
| --- | --- |
| \`codes/load_dataset.m\` | Normalize features and construct the stream |
| \`codes/hash_centers.m\` | Optimize constant-weight centers and assign their order |
| \`codes/train_CenSH.m\` | Learn hash codes and update both projections |
| \`codes/evaluate_CenSH.m\` | Run sequential training and evaluate both retrieval directions |
| \`codes/utils/\` | Row normalization, bit packing, Hamming distance and MAP |

## Citation

\`\`\`bibtex
@article{WangCenSH,
  title   = {Center-Structured Hashing for Non-Exemplar Incremental Cross-Modal Retrieval},
  author  = {Wang, Yongxin and Peng, Manling and Nie, Xiushan and Chen, Zhen-Duo and Luo, Xin and Xu, Xin-Shun},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  note    = {Accepted for publication, December 26, 2026}
}
\`\`\`
