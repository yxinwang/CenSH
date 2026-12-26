# Dataset preparation

Supply precomputed image and text embeddings and multi-label annotations. No datasets, raw samples or feature files are included. The experiments used a frozen CLIP ViT-B/32 encoder for both modalities.

## Dataset downloads

These archives provide source data. To create the three MAT files below, align images, text and labels by sample ID and encode the paired inputs with frozen [CLIP ViT-B/32](https://github.com/openai/CLIP). The archives do not contain the CenSH feature matrices or the exact experimental splits.

### MIRFlickr-25K

From the [Leiden University download page](https://press.liacs.nl/mirflickr/mirdownload.html), use the **MIRFLICKR-25000** release.

- [Images and Flickr tags (ZIP, 3.07 GB)](https://press.liacs.nl/mirflickr/mirflickr25k.v3b/mirflickr25k.zip)
- [Manual annotations v080 (ZIP, 207 KB)](https://press.liacs.nl/mirflickr/mirflickr25k.v3b/mirflickr25k_annotations_v080.zip)

Match image numbers to the tag files and concept annotations. The original collection has 25,000 images. The experiment uses 20,015 pairs and 24 concepts after tag filtering.

### NUS-WIDE

- [Images and 21-class lists (Kaggle ZIP, 6.20 GB)](https://www.kaggle.com/api/v1/datasets/download/isdw134/nuswide21) · [Mirror page](https://www.kaggle.com/datasets/isdw134/nuswide21)
- [Text tags, including `All_Tags.txt` (Hugging Face ZIP, 25.6 MB)](https://huggingface.co/datasets/Lxyhaha/NUS-WIDE/resolve/main/NUS_WID_Tags.zip)
- [Concept list and ground truth (Hugging Face ZIP, 1.12 MB)](https://huggingface.co/datasets/Lxyhaha/NUS-WIDE/resolve/main/NUS-WIDE.zip) · [Metadata mirror](https://huggingface.co/datasets/Lxyhaha/NUS-WIDE)

The image archive contains 269,648 JPEGs. Its `database_img.txt` lists 193,734 entries, so using that list directly will not reproduce the 190,421-pair CenSH subset. Match the Flickr IDs in the image filenames to the tag records and verify the 21-concept selection and ordering before building the stream. The mirrors may use different row orders.

### IAPR TC-12

- [Images and multilingual captions (Kaggle ZIP, 1.76 GB)](https://www.kaggle.com/api/v1/datasets/download/mentalomega/iapr-tc12) · [Mirror page](https://www.kaggle.com/datasets/mentalomega/iapr-tc12)
- [Segmented and annotated extension (Kaggle ZIP, 5.55 GB)](https://www.kaggle.com/api/v1/datasets/download/nastyatima/iapr-tc12) · [Annotation guide](https://www.imageclef.org/SIAPRdata)

Extract the ZIP and then `iaprtc12.tgz` to access the [IAPR TC-12 collection](https://www.imageclef.org/photodata). Pair images with their English `.eng` files by image ID. The optional extension contains region-level annotations. Its `labels.txt` and `wlist.txt` describe regions and their vocabulary. The 255-column image-level label mapping used by CenSH is not verified in these archives.

If a Kaggle link asks for authentication, open its mirror page and use **Download** after signing in. Check each source's terms and citation instructions before use.

## File layout

Place the MAT file for the selected benchmark in this directory. Use the exact filename shown below.

| Benchmark | Filename | Paired rows | Label columns |
| --- | --- | ---: | ---: |
| MIRFlickr-25K | \`MIRFLICKR_clip.mat\` | 20,015 | 24 |
| NUS-WIDE, 21 concepts | \`NUSWIDE21_clip.mat\` | 190,421 | 21 |
| IAPR TC-12 | \`IAPRTC12_clip.mat\` | 20,000 | 255 |

Each file needs three numeric matrices. Row \`i\` must refer to the same image-text pair in all three matrices. Preserve row and label-column order when comparing seeded runs.

| Variable | Size | Contents |
| --- | --- | --- |
| \`X\` | N x 512 | Image embeddings, one row per image |
| \`T\` | N x 512 | Text embeddings, one row per paired text |
| \`L\` | N x C | Binary multi-hot labels, with 1 for each positive concept and 0 elsewhere |

Here N is the paired row count and C is the number of label columns. The loader converts all three arrays to double precision and L2-normalizes the rows of \`X\` and \`T\`. Class names, label embeddings, file paths and precomputed train/test indices are unnecessary.

For example, once \`X\`, \`T\` and \`L\` are in the MATLAB workspace, run this from the repository root for MIRFlickr-25K.

\`\`\`matlab
save(fullfile('datasets','MIRFLICKR_clip.mat'),'X','T','L','-v7.3');
whos('-file',fullfile('datasets','MIRFLICKR_clip.mat'))
\`\`\`

## Stream construction

The online setting reserves 2,000 fixed queries. The incremental setting randomly orders the classes, adds queries at each round, and excludes assigned items from future sampling. Earlier labels are padded with zeros as new classes arrive. Retrieval relevance requires at least one shared positive label.

| Dataset | Online rounds x training pairs | Incremental rounds x training pairs | New classes per round until exhausted | New queries per round |
| --- | ---: | ---: | ---: | ---: |
| MIRFlickr-25K | 9 x 2,000 | 9 x 2,000 | 4 | 200 |
| NUS-WIDE | 18 x 10,000 | 20 x 9,000 | 3 | 300 |
| IAPR TC-12 | 9 x 2,000 | 9 x 2,000 | 40 | 200 |

The split sizes target the full benchmarks. Smaller subsets require corresponding changes to the sizes in \`codes/load_dataset.m\` and enough eligible items for each query and training chunk.
