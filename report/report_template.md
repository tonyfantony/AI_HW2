# AI HW2 Report Template

Student ID:

## Research Question and Motivation

Briefly state what you are testing about SimCLR representation learning on CIFAR-10 and why the comparison with supervised learning matters.

## Methods

Describe the CIFAR-10 dataset, the modified ResNet-18 backbone, SimCLR augmentations, projector head, NT-Xent loss, kNN monitor, linear probing protocol, and supervised baseline. Mention public libraries and any code or AI assistance used.

## Experiments and Results

### SimCLR Baseline

Include:

- Training loss curve from `results/plots/simclr_loss.png`.
- kNN monitor curve from `results/plots/simclr_knn.png`.
- Final linear probing accuracy from `results/linear_probe.csv`.

### Supervised Baseline

Include:

- Supervised test accuracy curve from `results/plots/supervised_accuracy.png`.
- Final supervised test accuracy from `results/supervised.csv`.

### Comparison Table

| Model | Training setup | Evaluation setup | Test accuracy |
| --- | --- | --- | --- |
| SSL SimCLR | Encoder trained with NT-Xent | Frozen encoder + linear probe | TODO |
| Supervised | Encoder + classifier trained with labels | Direct classifier evaluation | TODO |

## Discussion

Discuss whether the SSL and SL results match your expectations. Refer to the loss curve and kNN curve separately, since SSL loss is not the same thing as downstream representation quality.

Include your own interpretation of:

- Why supervised learning may perform differently from linear probing.
- How augmentation, batch size, temperature, and dataset characteristics could affect the outcome.
- What you would try next if more time were available.
- What you learned and what questions remain.

## References

- Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton. "A Simple Framework for Contrastive Learning of Visual Representations." 2020.
- PyTorch documentation.
- Torchvision documentation.

## Appendix: Code

Paste or attach organized code listings starting from a separate page in the final PDF.

