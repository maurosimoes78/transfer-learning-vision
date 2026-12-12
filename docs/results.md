| Backbone | Strategy | Trainable params | % of total | Wall time (s) | GPU compute / epoch (s) | Peak GPU mem (MB) | Best val acc | Test top-1 | Test top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mobilenet_v3_large | linear probe | 47,397 | 1.1% | 82 | 0.76 | 282 | 94.9% | 91.3% | 99.8% |
| mobilenet_v3_large | partial (last stage) | 1,277,477 | 30.1% | 105 | 0.89 | 282 | 94.9% | 91.4% | 99.8% |
| mobilenet_v3_large | full fine-tuning | 4,249,429 | 100.0% | 154 | 3.89 | 1402 | 93.2% | 90.7% | 99.3% |
| resnet18 | linear probe | 18,981 | 0.2% | 80 | 1.13 | 257 | 93.8% | 88.7% | 99.4% |
| resnet18 | partial (last stage) | 8,412,709 | 75.1% | 78 | 1.04 | 257 | 94.0% | 90.5% | 99.1% |
| resnet18 | full fine-tuning | 11,195,493 | 100.0% | 82 | 2.41 | 762 | 94.0% | 88.2% | 99.0% |
