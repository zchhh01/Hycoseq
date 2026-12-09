# HyCoSeq: Contextual Hyperbolic Representation Learning for Genomic Sequences

This repository provides reproducible code for the main analyses described in Chenhao Zeng, et al. *HyCoSeq: Contextual Hyperbolic Representation Learning for Genomic Sequences*. 

## Project Structure

```text
hycseq/
├── data.py
├── engine.py
├── network.py
├── recurrent.py
├── residual.py
├── runtime.py
├── settings.py
└── tokens.py
geometry/
├── geoopt/
└── hyperboloid/
recipes/
run_experiment.py
```

## Installation

### Requirements

- Python\>= 3.8 

```bash
conda create -n hycseq python=3.8
conda activate hycseq
```

- PyTorch 1.13 with CUDA 11.7

```bash
conda install pytorch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 pytorch-cuda=11.7 -c pytorch -c nvidia
```

- Install the remaining dependencies

```bash
pip install -r requirements.txt
```

## Citation

If you use the code (partial or all) in your research, please cite the following manuscript:
Chenhao Zeng, et al. *HyCoSeq: Contextual Hyperbolic Representation Learning for Genomic Sequences*. 

## Supplementary Results

### Supplementary Figures

**Figure S1. Curvature analysis.**

![Curvature analysis](./supplementary/curvature_all_reference.png)

**Figure S2. Residual parameter analysis.**

![Residual parameter analysis](./supplementary/beta2_all.png)

**Figure S3. Training time.**

![Training time](./supplementary/train_time_all.png)

**Figure S4. Inference time.**

![Inference time](./supplementary/inference_time_all.png)

### Supplementary Tables

Best and second-best results are **bold** and <ins>underlined</ins>, respectively.

#### Table S1. TEB ablation

MCC (%, mean ± SD, five seeds).

| Model                  | Lorentz Res. | BiLSTM |               LTR Copia |                   LINEs |                   SINEs |               CMC-EnSpm |                  hAT-Ac |               Processed |             Unprocessed |
| ---------------------- | :----------: | :----: | ----------------------: | ----------------------: | ----------------------: | ----------------------: | ----------------------: | ----------------------: | ----------------------: |
| Euclidean CNN          |     n/a      |  n/a   |            54.73 ± 1.45 |            70.63 ± 1.24 |            85.15 ± 1.64 |            72.18 ± 0.32 |            87.45 ± 0.90 |            60.66 ± 0.82 |            51.94 ± 2.69 |
| Euclidean CNN + BiLSTM |     n/a      |   ✓    |            69.36 ± 0.69 | <ins>81.52 ± 0.70</ins> |            90.38 ± 0.67 |            82.80 ± 0.65 |            90.60 ± 0.44 |            68.65 ± 0.71 | <ins>61.20 ± 1.56</ins> |
| HGE (HCNN-M)           |      –       |   –    |            68.05 ± 2.80 |            77.10 ± 2.92 |            81.85 ± 2.95 |            80.65 ± 1.30 |            91.04 ± 1.58 |            65.41 ± 5.54 |            58.36 ± 1.80 |
| Residual variant       |      ✓       |   –    | <ins>71.92 ± 1.23</ins> |            81.04 ± 2.27 | <ins>91.84 ± 1.12</ins> |            83.61 ± 1.16 |            91.08 ± 0.53 | <ins>70.27 ± 2.84</ins> |            61.14 ± 2.15 |
| Context variant        |      –       |   ✓    |            70.36 ± 1.79 |            81.06 ± 1.90 |            91.81 ± 0.93 | <ins>83.98 ± 0.51</ins> | <ins>92.48 ± 0.77</ins> |            69.18 ± 0.85 |            58.64 ± 0.49 |
| **HyCoSeq**            |      ✓       |   ✓    |        **72.88 ± 0.92** |        **83.54 ± 0.52** |        **93.33 ± 1.12** |        **84.45 ± 0.92** |        **93.73 ± 0.36** |        **70.65 ± 0.79** |        **62.62 ± 0.97** |

#### Table S2. GUE dataset-level results

MCC (%, mean ± SD, five seeds).

| Dataset  | Euclidean CNN |       Hyperbolic HCNN-S |       Hyperbolic HCNN-M |                    Ours |
| -------- | ------------: | ----------------------: | ----------------------: | ----------------------: |
| H3K4me1  |  28.76 ± 3.00 | <ins>40.84 ± 1.18</ins> |            34.71 ± 3.70 |        **41.05 ± 1.34** |
| H3K4me2  |  25.38 ± 5.40 | <ins>39.74 ± 4.61</ins> |            29.53 ± 1.97 |        **41.22 ± 1.90** |
| H3K4me3  |  21.77 ± 5.58 |        **49.51 ± 0.96** |            30.39 ± 3.32 | <ins>42.28 ± 6.88</ins> |
| H3K79me3 |  54.88 ± 2.09 |        **62.39 ± 2.14** |            58.48 ± 1.88 | <ins>61.79 ± 1.83</ins> |
| H3K9ac   |  40.37 ± 3.89 | <ins>52.90 ± 1.12</ins> |            50.21 ± 1.52 |        **54.21 ± 1.34** |
| H4ac     |  31.59 ± 8.45 |        **52.29 ± 0.93** |            44.88 ± 4.70 | <ins>50.28 ± 0.94</ins> |
| P-TATA   |  78.58 ± 3.39 |        **79.74 ± 2.66** |            78.77 ± 0.78 | <ins>79.14 ± 1.88</ins> |
| hTF1     |  61.41 ± 1.60 | <ins>67.13 ± 2.59</ins> |            66.76 ± 1.25 |        **69.49 ± 3.18** |
| hTF2     |  49.79 ± 0.51 |            67.17 ± 5.26 | <ins>68.36 ± 2.70</ins> |        **72.10 ± 1.91** |
| hTF3     |  35.67 ± 0.30 |            41.96 ± 2.95 | <ins>42.93 ± 2.30</ins> |        **45.34 ± 1.35** |
| hTF4     |  57.68 ± 0.26 |            66.01 ± 1.88 | <ins>67.99 ± 2.30</ins> |        **73.55 ± 1.42** |
| CP-TATA  |  78.26 ± 2.85 | <ins>79.54 ± 1.61</ins> |        **79.87 ± 2.50** |            77.69 ± 0.74 |
| mTF1     |  76.56 ± 0.51 |        **78.93 ± 0.31** |            76.68 ± 0.81 | <ins>77.28 ± 0.38</ins> |
| mTF2     |  62.69 ± 1.52 |            74.76 ± 3.07 | <ins>74.78 ± 2.98</ins> |        **77.22 ± 1.74** |
| mTF3     |  36.93 ± 8.35 | <ins>68.61 ± 4.24</ins> |            66.58 ± 3.24 |        **72.25 ± 3.69** |
| mTF4     |  30.23 ± 3.13 |            40.07 ± 0.83 | <ins>40.57 ± 2.09</ins> |        **43.73 ± 1.11** |
| Splice   |  78.64 ± 0.43 |            80.32 ± 1.24 | <ins>80.76 ± 1.06</ins> |        **84.03 ± 0.53** |

#### Table S3. GUE and GB task-category results

MCC (%, mean ± SE).

| Benchmark | Task             |               Eucl. CNN |       Eucl. CNN + BiLSTM |                  HCNN-S |                  HCNN-M |           HyCoSeq |
| --------- | ---------------- | ----------------------: | -----------------------: | ----------------------: | ----------------------: | ----------------: |
| GUE       | Epigenetic Marks |            40.76 ± 4.07 |             53.26 ± 3.43 | <ins>55.31 ± 2.64</ins> |            48.18 ± 2.81 |  **55.82 ± 3.62** |
| GUE       | Human TF         |            52.52 ± 3.63 |             57.50 ± 3.95 |            61.12 ± 3.12 | <ins>61.25 ± 2.86</ins> |  **64.72 ± 4.62** |
| GUE       | Splice Site      |            78.64 ± 0.19 |             78.81 ± 0.18 |            80.32 ± 0.55 | <ins>80.76 ± 0.47</ins> |  **84.03 ± 0.24** |
| GUE       | Mouse TF         |            45.79 ± 4.72 |             57.15 ± 6.81 | <ins>61.93 ± 5.52</ins> |            61.52 ± 5.08 |  **64.92 ± 6.08** |
| GUE       | Core Promoter    |            70.13 ± 2.06 |             67.85 ± 2.68 |            70.12 ± 3.48 | <ins>70.99 ± 2.39</ins> |  **71.26 ± 3.87** |
| GUE       | Promoter         | <ins>85.80 ± 1.75</ins> |             83.24 ± 4.25 |            85.73 ± 1.37 |            85.66 ± 1.82 |  **85.93 ± 2.46** |
| GB        | Demo             |            82.52 ± 2.79 |             85.22 ± 4.37 |            86.34 ± 2.83 | <ins>86.48 ± 2.83</ins> |  **87.57 ± 3.45** |
| GB        | Enhancers        |            39.41 ± 9.00 | <ins>46.70 ± 10.55</ins> |            34.18 ± 7.46 |            28.77 ± 2.83 | **48.47 ± 11.00** |
| GB        | Regulatory       |            77.36 ± 4.73 |  <ins>87.72 ± 0.43</ins> |            86.74 ± 1.35 |            85.05 ± 2.34 |  **89.26 ± 1.34** |
| GB        | OCR              |            39.92 ± 0.38 |             54.36 ± 0.18 | <ins>56.22 ± 0.13</ins> |            55.36 ± 1.23 |  **56.68 ± 0.25** |

#### Table S4. MCC and runtime

Mean ± sample SD across datasets.

| Benchmark    | Model   |                MCC (%) ↑ |     Training (s/epoch) ↓ | Inference (s/test set) ↓ |
| ------------ | ------- | -----------------------: | -----------------------: | -----------------------: |
| TEB (7)      | HCNN-M  |            74.64 ± 11.23 |         **26.38 ± 8.51** |          **0.48 ± 0.18** |
| TEB (7)      | HyCoSeq |        **80.17 ± 11.82** | <ins>35.51 ± 11.62</ins> |   <ins>0.71 ± 0.28</ins> |
| TEB (7)      | Tangent | <ins>79.16 ± 12.02</ins> |            39.23 ± 13.57 |              0.86 ± 0.48 |
| GUE (9)      | HCNN-M  | <ins>52.72 ± 19.76</ins> |        **35.94 ± 12.04** |          **0.76 ± 0.32** |
| GUE (9)      | HyCoSeq |        **58.17 ± 16.43** | <ins>42.42 ± 14.08</ins> |   <ins>1.01 ± 0.45</ins> |
| GUE (9)      | Tangent |            52.18 ± 19.25 |            44.99 ± 14.72 |              1.25 ± 0.62 |
| GB (4)       | HCNN-M  |            74.89 ± 19.72 |        **59.23 ± 34.38** |          **4.42 ± 2.40** |
| GB (4)       | HyCoSeq |        **77.89 ± 22.17** | <ins>67.57 ± 38.26</ins> |   <ins>5.35 ± 2.98</ins> |
| GB (4)       | Tangent | <ins>77.03 ± 22.89</ins> |            74.51 ± 43.22 |              6.22 ± 3.29 |
| Overall (20) | HCNN-M  |            64.82 ± 19.79 |        **37.25 ± 20.41** |          **1.39 ± 1.84** |
| Overall (20) | HyCoSeq |        **69.81 ± 18.79** | <ins>45.03 ± 22.38</ins> |   <ins>1.77 ± 2.21</ins> |
| Overall (20) | Tangent | <ins>66.59 ± 21.54</ins> |            48.88 ± 24.98 |              2.11 ± 2.53 |


