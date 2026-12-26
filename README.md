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

## Experiment settings

Edit the configuration at the top of \`main_demo.m\`.

| Parameter | Values | Meaning |
| --- | --- | --- |
| \`param.db_name\` | \`'MIRFLICKR_clip'\`, \`'NUSWIDE21_clip'\`, \`'IAPRTC12_clip'\` | MAT file stem |
| \`param.setting\` | \`1\` or \`2\` | Online with fixed queries or incremental with expanding labels and queries |
| \`param.loopnbits\` | \`16\` or \`[16 32 64 128]\` | One or all code lengths |
| \`param.k\` | \`256\` | Center-bank capacity |
| \`param.seed\` | \`0\` | Stream split and code initialization seed |
| \`param.top_N\` | \`0\` | MAP over the entire gallery |

The center bank uses its own seed (40). The experimental solver in \`codes/hash_centers.m\` caps the penalty at \`1e7\`. The manuscript specifies \`1e5\`. To run with the manuscript cap, set \`upper_rho = 1e5\` in that file.

## Outputs

Each run writes one MAT file per code length to \`results/\`. Runs with the same dataset, setting, code length and bank capacity reuse the same filename.

- \`scores\` contains one row per round, with image-to-text MAP in column 1 and text-to-image MAP in column 2.
- \`eva{t}\` contains round-level scores, parameters and timings in seconds. The training time for round \`t\` is \`eva{t}.trainT0 + eva{t}.trainT\`. Only the first round builds the bank.
- \`HCenter\` contains the ordered binary centers. \`param\` records the run configuration.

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
