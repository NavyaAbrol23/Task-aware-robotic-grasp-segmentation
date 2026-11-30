Samples: 28. alpha (ours) = 0.3. mIoU = mean IoU between the top-ranked part and the annotated grasp region. Failed runs score 0.

| group             | method   |   n |   failed |   mIoU |   Dice |   grasp_acc | object_mIoU   |   latency_ms |
|:------------------|:---------|----:|---------:|-------:|-------:|------------:|:--------------|-------------:|
| all               | baseline |  28 |        0 |  0.292 |  0.364 |       0.500 | -             |     1031.132 |
| all               | ours     |  28 |        0 |  0.328 |  0.385 |       0.500 | -             |     1086.129 |
| task: clean       | baseline |   3 |        0 |  0.389 |  0.479 |       0.667 | -             |      827.537 |
| task: clean       | ours     |   3 |        0 |  0.389 |  0.479 |       0.667 | -             |      860.525 |
| task: cut         | baseline |   5 |        0 |  0.445 |  0.509 |       0.600 | -             |     1015.325 |
| task: cut         | ours     |   5 |        0 |  0.392 |  0.459 |       0.400 | -             |     1059.984 |
| task: pick        | baseline |   9 |        0 |  0.355 |  0.435 |       0.667 | -             |     1162.953 |
| task: pick        | ours     |   9 |        0 |  0.382 |  0.454 |       0.667 | -             |     1232.353 |
| task: pour        | baseline |  11 |        0 |  0.144 |  0.208 |       0.273 | -             |      985.989 |
| task: pour        | ours     |  11 |        0 |  0.237 |  0.270 |       0.364 | -             |     1039.903 |
| subset: cluttered | baseline |  14 |        0 |  0.288 |  0.349 |       0.500 | -             |      931.988 |
| subset: cluttered | ours     |  14 |        0 |  0.303 |  0.357 |       0.500 | -             |      975.264 |
| subset: occluded  | baseline |   4 |        0 |  0.006 |  0.013 |       0.250 | -             |      850.819 |
| subset: occluded  | ours     |   4 |        0 |  0.006 |  0.013 |       0.250 | -             |      883.945 |
| subset: untagged  | baseline |  14 |        0 |  0.295 |  0.378 |       0.500 | -             |     1130.276 |
| subset: untagged  | ours     |  14 |        0 |  0.353 |  0.414 |       0.500 | -             |     1196.993 |
