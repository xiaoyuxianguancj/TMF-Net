# Small-sample generalizable deep learning enables growth-year identification and cross-scale multi-omics associations in the precious medicinal orchid *Dendrobium nobile*
This repository provides the research resources for Few-shot transferable deep learning enables growth-year identification and cross-scale multi-omics associations in the precious medicinal orchid *Dendrobium nobile*, including the model implementation, dataset description, and documentation for the mobile application.

---

## Abstract

Abstract
Non-destructive phenotyping of plant developmental stages remains a grand challenge in plant phenomics, particularly for precious medicinal species where destructive sampling is impractical and annotated datasets are scarce. Using *Dendrobium nobile* as a model species, we constructed a multi-phenological phenotypic dataset and proposed TMF-Net, which encodes cross-phenological phenotypic differences through a temporal attention mechanism and integrates fine-grained structural enhancement with adaptive fusion to combine dynamic evolutionary and static morphological representations. TMF-Net takes two images as input. It reached an F1 of 94.73% on D. nobile, outperforming mainstream architectures. Notably, with limited samples, it can be extended to *Bletilla striata* and to banana and tomato, demonstrating extensibility capability across species and morphologies. Grad-CAM indicates that TMF-Net attends to actively lignifying stem-node regions of D. nobile, consistent with the cellular observations; integrated transcriptomic and lignin metabolomic analyses indicate coordinated changes in key genes and metabolites of the phenylpropanoid pathway, supporting the interpretation that the model attends to lignin deposition rather than to superficial morphological differences. We propose a cross-scale validation framework linking visual, microscopic, and molecular evidence, advancing deep learning from black-box prediction toward interpretability and laying a foundation for non-destructive intelligent assessment of plant growth years. Code and datasets: https://github.com/xiaoyuxianguancj/TMF-Net. 

# 📂 Dataset Description

## Self-Constructed Datasets of Two Valuable Medicinal Plant Species
The two self-constructed datasets of medicinal plants supporting the conclusions of this article are available in the Zenodo repository at https://doi.org/10.5281/zenodo.20177266. The data will be made publicly available upon acceptance of the manuscript.
## Cross-Crop Temporal Task

- [Banana RipeNess Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/shahRiaR26s/baNaNa-RipeNess-classificatioN-dataset)
- [Tomato Growth Stage Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/swapNilNaique/tomato-data)
- to evaluate the model’s general temporal modeling capability
---
