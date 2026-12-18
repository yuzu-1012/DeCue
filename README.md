<h1 style="text-align: center;">DeCue: Separating Transferable Artifact Evidence from Semantic Content for Cross-Generator AI-Generated Image Detection</h1>
This repository hosts the official PyTorch implementation of the paper: "DeCue: Separating Transferable Artifact Evidence from Semantic Content for Cross-Generator AI-Generated Image Detection".

## News

Our paper has been accpeted by ICLR 2027. Congratulations! 🎉🎉🎉

## 🤖 Overview of DeCue

![Overview of DeCue](assets/overview.png)

## Abstract

The rapid growth of image generative models, from GANs to diffusion models, has enabled the widespread creation of photorealistic synthetic images, posing serious threats to digital media authenticity and information integrity. A fundamental bottleneck of AI-generated image detection is the poor cross-generator generalization of existing detectors. We attribute this failure to the entanglement of deep representations, in which semantic content and generation artifacts share a single feature space. We present DeCue, a feature decoupling framework that separates deep representations into a forensic cue subspace encoding generation-specific artifacts and a content subspace capturing image semantics, supervised by a cross-sample substitution constraint defined over groups of content-identical hard fake samples. We then characterise what such a decomposition actually achieves. Semantic content is separated almost completely: the cue subspace retains only 0.085 of a frozen semantic anchor's structure against 0.751 for the content subspace, and identifies the correct source image of a fake only 5.7% of the time against 98.0% for content. Authenticity information, in contrast, is redistributed rather than removed: in-domain linear probes reach 95.5% from content features and 96.7% from cue features. What the decomposition separates is transferability: under generator shift the content channel loses 12.8 points while the artifact channel loses 9.0. Extensive evaluations across 8 benchmarks, including 5 standard academic and 3 challenging in-the-wild benchmarks, show that DeCue achieves a mean accuracy of **98.90%**, exceeding the strongest detector by **12.93%** at a fixed decision threshold.

## 📊 Evaluation on 8 benchmarks

|          Method          | AIGCDetect | GenImage  | DDA-COCO  |  EvalGEN  | AIGI-Now  | Chameleon | AIGIBench<br>(CommuityAI and SocialRF only) |  WildRF   |   Mean    |
| :----------------------: | :--------: | :-------: | :-------: | :-------: | :-------: | :-------: | :-----------------------------------------: | :-------: | :-------: |
|      UnivFD(CVPR23)      |   77.40    |   69.96   |   52.74   |   41.48   |   52.26   |   57.40   |                    52.99                    |   55.14   |   57.42   |
|       NPR(ECCV24)        |   82.65    |   77.22   |   51.27   |   49.56   |   55.00   |   59.80   |                    55.01                    |   65.05   |   61.94   |
|    FatFormer(CVPR24)     |   84.91    |   76.90   |   52.09   |   48.95   |   51.61   |   58.03   |                    54.43                    |   59.53   |   60.81   |
|       DRCT(ICML24)       |   83.21    |   89.49   |   63.01   |   88.66   |   73.88   |   53.86   |                    52.66                    |   51.98   |   69.59   |
|       SAFE(KDD25)        |   93.24    |   95.35   |   50.34   |   32.00   |   64.86   |   59.11   |                    56.39                    |   58.91   |   63.77   |
|     C2P-CLIP(AAAI25)     |   86.22    |   81.62   |   52.44   |   57.86   |   50.24   |   58.46   |                    53.64                    |   59.33   |   62.48   |
|       AIDE(ICLR25)       |   93.86    |   99.65   |   50.64   |   44.30   |   67.24   |   65.75   |                    64.30                    |   65.83   |   68.95   |
| AlignedForensics(ICLR25) |   67.82    |   79.91   |   92.65   |   72.27   |   57.42   |   71.99   |                    72.56                    |   81.56   |   74.52   |
|      CO-SPY(CVPR25)      |   73.37    |   78.00   |   50.66   |   94.65   |   75.32   |   69.06   |                    66.27                    |   75.75   |   72.88   |
|      Bfree(CVPR25)       |   87.94    |   87.68   |   92.67   |   93.00   |   60.63   |   78.31   |                    83.19                    |   94.04   |   84.68   |
|      DDA(NeurIPS25)      |   82.32    |   88.06   |   96.16   |   95.81   |   70.44   |   84.81   |                    84.10                    |   86.05   |   85.97   |
|       GAPL(CVPR26)       |   97.50    |   96.37   |   83.38   |   97.42   |   72.96   |   68.45   |                    78.13                    |   85.17   |   84.92   |
|       IAPL(CVPR26)       |   92.02    |   96.68   |   50.14   |   56.64   |   60.36   |   75.09   |                    56.20                    |   60.33   |   68.43   |
|       LTD(CVPR26)        |   91.27    |   91.61   |   50.04   |   37.27   |   53.85   |   57.63   |                    55.14                    |   53.83   |   61.33   |
|       DoU(CVPR26)        |   91.19    |   90.35   |   50.05   |   32.63   |   58.04   |   59.04   |                    55.64                    |   58.95   |   61.99   |
|        PM(AAAI26)        |   92.23    |   97.55   |   49.98   |   31.13   |   65.54   |   59.49   |                    57.58                    |   60.64   |   64.27   |
|       DeCue(Ours)        | **99.23**  | **99.89** | **99.83** | **99.93** | **98.90** | **99.94** |                  **94.80**                  | **98.67** | **98.90** |

## 🚀 Getting Started

### 1. Create environment

```
git clone https://github.com/yuzu-1012/DeCue.git
cd DeCue
conda create -n DeCue python=3.11.12
conda activate DeCue
pip install -r requirements.txt
```

### 2. Evaluate DeCue

```
sh runs/test.sh
```

You need to change the `--test_data_path` into your test data path. It should be a json file containing the test dataset path. Using GenImage dataset as example, the format should be:

```
{
    "ADM": "PATH/TO/SUBSET/PATH/",
    "SDv1.4": "PATH/TO/SUBSET/PATH",
    ...
}
```

And the path to subset is also a json file, format as follows:

```
[
    ["IMAGE_PATH1", LABEL(0 for Real, 1 for Fake)],
    ["IMAGE_PATH2", LABEL],
    ...
]
```

You can follow instructions in [weights/README.md](weights/README.md) to download the pre-trained weights.

## 😄 Acknowledgement

This implementation is partially built upon [DDA](https://github.com/roy-ch/Dual-Data-Alignment). We sincerely appreciate their outstanding open-source work.

## ✍️ Citation

If our work is helpful for your research, please cite our paper:

```

```
