# Results

7 test images; mean ± standard deviation over training seeds [1, 2, 3, 4, 5]. pp = percentage points.

| Arm | Val mIoU (search) | Test mIoU | Martensite IoU | Pixel accuracy | Fraction error (pp) | Fraction bias (pp) | Hands-on (min) | Search compute (min) | LLM calls | Tokens in / out | LLM cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Otsu threshold | - | 0.696 | 0.570 | 0.856 | 6.54 | -6.52 | - | - | - | - | - |
| B0 baseline | 0.842 | 0.857 ± 0.007 | 0.805 ± 0.009 | 0.934 ± 0.004 | 2.31 ± 0.44 | +1.67 ± 0.60 | 0 | 0 | 0 | 0 / 0 | 0.000 |
| B1 researcher | 0.865 | 0.886 ± 0.001 | 0.842 ± 0.002 | 0.949 ± 0.001 | 1.53 ± 0.22 | +0.66 ± 0.27 | 18 | 19 | 0 | 0 / 0 | 0.000 |
| B2 one LLM | 0.866 | 0.883 ± 0.002 | 0.840 ± 0.003 | 0.947 ± 0.001 | 1.83 ± 0.17 | +1.50 ± 0.30 | 0 | 17 | 18 | 74,806 / 15,046 | 0.600 |
| B3 routed LLMs | 0.866 | 0.879 ± 0.001 | 0.834 ± 0.002 | 0.945 ± 0.001 | 2.00 ± 0.08 | +1.76 ± 0.14 | 0 | 17 | 24 | 79,125 / 13,190 | 0.318 |
| Random search | 0.858 | 0.857 ± 0.003 | 0.807 ± 0.003 | 0.933 ± 0.001 | 3.54 ± 0.35 | +3.54 ± 0.35 | 0 | 15 | 0 | 0 / 0 | 0.000 |

| Arm | Ferrite IoU | Martensite precision | Martensite recall | Small islands found | Fraction error from probabilities (pp) |
|---|---|---|---|---|---|
| B0 baseline | 0.910 ± 0.005 | 0.868 ± 0.012 | 0.917 ± 0.008 | 0.776 ± 0.020 | 3.16 ± 0.48 |
| B1 researcher | 0.930 ± 0.001 | 0.905 ± 0.004 | 0.925 ± 0.004 | 0.756 ± 0.039 | 1.68 ± 0.24 |
| B2 one LLM | 0.927 ± 0.002 | 0.891 ± 0.005 | 0.936 ± 0.004 | 0.805 ± 0.071 | 2.10 ± 0.18 |
| B3 routed LLMs | 0.924 ± 0.001 | 0.884 ± 0.002 | 0.937 ± 0.002 | 0.795 ± 0.022 | 2.16 ± 0.14 |
| Random search | 0.907 ± 0.002 | 0.845 ± 0.006 | 0.946 ± 0.004 | 0.883 ± 0.027 | 3.84 ± 0.36 |

## Paired difference in test mean IoU (bootstrap over images, 95% interval)

- B1 researcher minus B0: +0.0323 [+0.0113, +0.0543], better in 6 of 7 images
- B2 one LLM minus B0: +0.0292 [+0.0130, +0.0453], better in 6 of 7 images
- B3 routed LLMs minus B0: +0.0252 [+0.0065, +0.0444], better in 5 of 7 images
- Random search minus B0: +0.0021 [-0.0167, +0.0223], better in 3 of 7 images
- B3 minus B2: -0.0040 [-0.0096, +0.0018], better in 2 of 7 images

## Selected configurations

- B1 researcher (trial 6): arch=unetplusplus, encoder=resnet34, pretrained=True, tta=True
- B2 one LLM (trial 5): arch=unet, encoder=resnet50, pretrained=True, loss=ce_dice, lr=0.0005, norm=zscore, aug_geometric=d4, aug_intensity=0.3, tta=True
- B3 routed LLMs (trial 2): arch=unetplusplus, encoder=resnet34, pretrained=True, loss=ce_dice_boundary, martensite_weight=1.2, lr=0.0006, norm=clahe, aug_geometric=d4, aug_intensity=0.3, tta=True
- Random search (trial 5): arch=deeplabv3plus, encoder=resnet34, pretrained=True, loss=ce_dice_boundary, martensite_weight=3.543172678199289, fraction_penalty=0.7722988390200254, lr=0.0005144999430033303, weight_decay=1.8347687525535832e-06, norm=clahe, aug_geometric=d4_scale, aug_intensity=0.9167141058757192, tta=True
