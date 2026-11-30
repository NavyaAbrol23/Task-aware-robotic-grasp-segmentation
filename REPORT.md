# Report outline: Task-aware affordance segmentation for robotic grasping

## 1. Problem
- A detector says where an object is, not where to hold it. The right region depends on the task.
- Input: RGB image and a task sentence. Output: object mask, grasp region, heatmap, 2D point.
- Constraints: pretrained models only, no training, one 8 GB laptop GPU.
- Scope: 2D image-plane affordance. No 6-DoF pose, depth or robot execution.

## 2. Method
- Pipeline figure: task parser, OWL-ViT, SAM, candidate parts, CLIP and geometry, fusion.
- Candidate parts: SAM point prompts, remainder regions, PCA-slice fallback.
- Semantic score: mean cosine similarity `c_i` over prompts, then
  `S_i = softmax(k * c)_i / max_j softmax(k * c)_j`, where `k` is CLIP's logit scale.
- PCA: eigenvectors of the covariance of object pixel coordinates give axes. `t` in [0, 1]
  is the position along the major axis, `L` its length.
- Elongation gate: `e = clip((L / W - 1.5) / 1.5, 0, 1)`. Compact objects get neutral
  tip and axis terms, because their main axis means little.
- Tip: compare widths of the two 15% end bands. The thinner end is the tip (reversed for
  hammers, spoons and similar). If the widths are within 80% of each other, penalise both.
  `G_tip = e * clip(|t - t_tip| / 0.7, 0, 1) + (1 - e) * 0.5`
- Thickness: `w` = 2 x 95th percentile of the distance transform of the part.
  `G_width = exp(-0.5 * (ln((w / L) / r*) / 0.7)^2)`, `r*` = preferred relative width.
- Axis: `G_axis = e * (1 - 2|t - 0.5|) + (1 - e) * 0.5`
- Upper-region cue for cleaning (rim or opening), assuming an upright object.
- Task-rule table:

| Action | CLIP part names | Geometry weights | r* |
|---|---|---|---|
| pick | handle, body | tip .35, width .45, axis .20 | .10 |
| pour | handle | tip .30, width .55, axis .15 | .10 |
| cut, use | handle | tip .45, width .35, axis .20 | .10 |
| clean | inside, rim | top .80, tip .20 | not used |

- Fusion: `F = alpha * S + (1 - alpha) * G`. Grasp point: centroid of the best part, snapped
  inside the mask when needed.
- **My contribution:** the geometry score, the task-rule table and their fusion with CLIP.
  OWL-ViT, SAM and CLIP are used as published.

## 3. Experiments
- Dataset: 28 samples on 25 images (pour 11, pick 9, cut 5, clean 3; 14 cluttered, of which
  4 also occluded). See `data/annotations/ANNOTATION_NOTES.md` for labelling rules and the 9
  excluded images. State where each photo came from and its licence, and who annotated it
  (if AI-drafted, say so, and say what you reviewed and corrected).
- Baseline: CLIP only (`alpha = 1`) on identical candidate parts and prompts.
- Ours: `alpha = 0.3`, fixed before the evaluation.
- Development (done before the evaluation): `spoon02`, `spoon03`, `mug01`, `pan02` and
  `screwdriver01`, all excluded from the test set. `screwdriver01` hides its handle, so it was
  inspected but not counted. Handle regions were judged by eye.
  - Original settings (width targets .18/.15, alpha 0.5): a handle region ranked first on 0 of 4.
    CLIP only: 0 of 4. Geometry only: 1 of 4.
  - Changes: width target .10 for pick, pour, cut and use; pans and skillets treated as having
    a wide working end (names now match whole words); alpha .3. Revised: 2 of 4.
  - Method frozen 2026-11-30 10:21, before any evaluation run (SHA-256 prefixes:
    `score.py` 02FFDE8BFFD9AB02, `segment.py` 04303DD608C02B85, `detect.py` 69ADAF9D2B8E62D7,
    `config.py` 08D4C89B02341793, `pipeline.py` 6F8C99DC3E75AB13).
  - These values were chosen on the same 4 photos, so 2 of 4 is not a performance estimate.
    Some test objects share categories with the development photos.
- Ablation: alpha sweep; `alpha = 0` is geometry only.
- Metrics: mIoU, Dice, grasp-point accuracy, latency. Failures count as zero.
- Hardware: RTX 4060 Laptop GPU (8 GB), PyTorch 2.6.0, CUDA 12.4.

## 4. Results
One run of the frozen method. Figures: `outputs/eval/results_chart.png`, `alpha_sweep.png`.

| Group (n) | mIoU base / ours | Dice base / ours | Grasp acc. base / ours |
|---|---|---|---|
| All (28) | .292 / .328 | .364 / .385 | .500 / .500 |
| Pour (11) | .144 / .237 | .208 / .270 | .273 / .364 |
| Pick (9) | .355 / .382 | .435 / .454 | .667 / .667 |
| Cut (5) | .445 / .392 | .509 / .459 | .600 / .400 |
| Clean (3) | .389 / .389 | .479 / .479 | .667 / .667 |
| Cluttered (14) | .288 / .303 | .349 / .357 | .500 / .500 |
| Occluded (4) | .006 / .006 | .013 / .013 | .250 / .250 |
| Untagged (14) | .295 / .353 | .378 / .414 | .500 / .500 |

Mean latency per image: baseline 1.03 s, ours 1.09 s (models already loaded). Object-mask
IoU is not reported because no object outlines were annotated.

**Main finding.** Ours has a slightly higher mIoU (+.036) and Dice, but the same grasp-point
accuracy. A 95% bootstrap interval for the mIoU difference, resampling images, is
[-.042, +.125]; for grasp accuracy it is [-.107, +.107]. Both include zero, so **this test does
not show that geometry improves on CLIP alone.** By sample, IoU rose by more than .05 on 4,
fell by more than .05 on 4, and changed by .05 or less on 20.

- Largest gains: `mug03` pour (.16 to .90), `bottle03` pour (.24 to .82), `screwdriver02`
  (.22 to .57), `knife03` (.65 to .92).
- Largest losses: `knife01` (.87 to .33; ours chose handle plus part of the blade), `mug02`
  pour and `mug05` pour (.14 to .00; on `mug05` ours chose the rim), `hammer01` (.10 to .00).
- The pour gain comes from two samples and is partly offset by two losses. Cut got worse.

**Where ours fails** (post-evaluation analysis, method unchanged;
`outputs/eval/failure_analysis.csv`). Success means IoU of at least .5.

| Outcome | Samples |
|---|---|
| Success | 11 (baseline: 9) |
| Ranking: a candidate with IoU >= .5 existed but was not ranked first | 10 |
| Wrong object detected (`clutter02`, `clutter05`, `clutter06`) | 3 |
| Detection box left out the pan handle (`pan01`, `pan03` pour) | 2 |
| Object mask wrong or cut off (`clutter03`, `knife04`) | 2 |

- Picking the best candidate with the ground truth (an upper bound, not a usable method)
  would give mIoU .642 against .328 achieved. A candidate with IoU >= .5 exists for 21 of 28.
  Ranking is the largest single failure group.
- All 4 occluded samples failed before ranking (3 wrong object, 1 mask), so this subset says
  nothing about the geometry score.
- The masks of `hammer01` and `hammer04` also include nearby objects. This may distort the
  PCA axis; it was not tested.

**Alpha sweep (post-hoc, on the test set).** Geometry only (alpha 0) gave mIoU .348 and grasp
accuracy .679; alpha 0.4 gave the second-best mIoU, .335. The curve is not monotonic (mIoU .274
at 0.1). These are not headline results, and alpha was not changed after seeing them.

To reproduce the failure analysis, after `eval.py`:
`.\.venv\Scripts\python.exe analyze_failures.py . outputs\eval`

## 5. Limitations
- 2D only: no depth, collision check, gripper model or 6-DoF grasp.
- No metric scale, so "graspable width" is relative to object length, not gripper opening.
- The tip rule is a heuristic with a hand-written exception list.
- PCA suits roughly straight objects; it is weak for ring, L or highly curved shapes.
- Occlusion changes the visible mask, which shifts the PCA axis and tip estimate.
- The cleaning cue assumes an upright object and cannot see a hidden interior.
- Results are limited by the candidate parts: if SAM never proposes the handle, no ranking
  can pick it.
- PCA-slice fallback regions follow the axis, not true part boundaries.
- Rule-based parser: limited verbs, English only, one object per task.
- Weights are hand-set; width target and alpha were adjusted on only 4 photos.
- A thin-width preference may work against objects normally held by a thick body.
- CLIP scores are rescaled to a wider range than geometry scores often cover, so alpha does
  not equal each term's real influence.
- The test set is small. Disclose how it was annotated.

## 6. Future work
Depth camera for metric width, 6-DoF grasp generation, a trained part-affordance model,
learned fusion weights on a separate validation set (for example UMD Part Affordance data).

---

# Viva Q&A

**1. What is an affordance?**
What an object part lets you do: a handle affords holding, a rim or interior affords pouring or cleaning.

**2. Which course category is this?**
An application of detection (OWL-ViT) and segmentation (SAM), applied to grasp-region selection.

**3. Why OWL-ViT and not YOLO?**
It is open-vocabulary: it takes the object name as text. A standard pretrained YOLO is limited
to its training classes (COCO has no screwdriver or hammer).

**4. How does OWL-ViT work?**
A ViT image encoder and a text encoder trained CLIP-style; each image token predicts a box and
an embedding that is matched against the text query embeddings.

**5. How does SAM work?**
A heavy ViT image encoder runs once; a light decoder takes prompts (points or boxes) and returns
masks with predicted IoU scores. That is why many point prompts are cheap here.

**6. Why does SAM return three masks per prompt?**
A prompt is ambiguous: it can mean a subpart, a part or the whole object. I use that for parts.

**7. How does CLIP score a part?**
It embeds images and text in one space with a contrastive objective. I take cosine similarity
between the part crop and each prompt and average.

**8. Why is CLIP alone not enough?**
It is trained to match whole images with captions, so it is weak at fine localisation inside an
object, and small crops of parts look alike. Refer to your own results for how much this mattered.

**9. Why fade the background and pad the crop to a square?**
Fading shows CLIP which part is meant while keeping context. Padding stops the processor's
centre crop from cutting off long parts.

**10. How do you use PCA?**
On object pixel coordinates. The eigenvector with the largest eigenvalue is the main axis;
projecting each part onto it gives its position from end to end. It is rotation invariant.

**11. What is the distance transform?**
For each foreground pixel, the distance to the nearest background pixel. Its high values along a
part are about half the part's width.

**12. How do you know which end is the tip?**
I assume the thinner end, with an exception list for wide-headed tools. It is a heuristic and can fail.

**13. Why gate by elongation?**
A mug has no clear main axis. Without the gate, its thin handle could be treated as a "tip" and
penalised.

**14. Why fuse scores, and what does alpha mean?**
Semantics knows part names; geometry knows what is physically sensible to grip. Alpha weighs
them: 1 is the CLIP baseline, 0 is geometry only.

**15. How did you choose alpha and the weights?**
Nothing was learned by training. The weights are hand-set. I lowered the width target to 0.10
and alpha to 0.3 after inspecting photos excluded from the test set, then froze them before
evaluating. With so few development photos this is weak tuning. The alpha sweep shows sensitivity; choosing from it
would be tuning on the test set.

**16. Is the baseline comparison fair?**
Both get the same box, mask, parts and prompts. Only the geometry term differs. The prompts
include part names from the rule table in both, so the gain measured is that of geometry alone.

**17. IoU versus Dice?**
IoU = intersection / union. Dice = 2 x intersection / (sum of areas) = 2 IoU / (1 + IoU).
Dice is never lower than IoU.

**18. What does mIoU mean here?**
IoU of predicted and annotated grasp region, averaged over samples. It is not averaged over
semantic classes.

**19. What does grasp-point accuracy miss?**
It checks the point is inside the region, not gripper orientation, width, collisions or
whether the grasp would hold.

**20. Why did you not train a model?**
Time and labelled data. Pretrained foundation models plus priors give an interpretable system.
The cost is that it cannot learn from its mistakes.

**21. How fast is it?**
About 1.0 s per image for the baseline and 1.1 s with geometry on the RTX 4060 Laptop, with
models already loaded. The first-run stage times from `sanity_test.py` include model loading,
so do not quote them.

**22. How would you use it on a real robot?**
With an RGB-D camera and hand-eye calibration, back-project the pixel to 3D, estimate the
surface normal and gripper angle (the PCA axis gives an initial in-plane angle), check
reachability and collisions, then execute.

**23. What happens when something fails?**
No detection or an empty mask returns a clear message instead of crashing. If SAM finds no
parts, axis slices or the whole object are used. Evaluation counts failures as zero.

**24. What if the object is occluded?**
Only visible pixels are segmented. The axis and tip can shift. Refer to your occluded-subset
numbers and sample count.

**25. Does your method beat the baseline?**
Not demonstrably. mIoU is .328 against .292, grasp accuracy is .50 for both, and the interval
for the mIoU difference includes zero. It helped on some handles and hurt on others. My failure
analysis shows ranking is the largest problem: good candidates often exist but are not chosen.

**26. What would you improve first?**
Ranking, by calibrating the two scores to comparable ranges and learning the weights on a
separate, larger validation set. Then detection in clutter. I would test any change on new
images, because this test set has now been seen.
