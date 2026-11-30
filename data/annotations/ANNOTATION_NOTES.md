# Annotation notes

**Status: AI-drafted; approved by the project author without corrections, 2026-11-30, before
the evaluation was run.** The outlines were drawn by eye by an AI assistant (the same one
that wrote the scoring code), without running any model and before any prediction on these
images was viewed.

## Contents
28 samples on 25 images (34 images supplied).

| Group | Samples |
|---|---|
| pour | 11 |
| pick | 9 |
| cut | 5 |
| clean | 3 |
| cluttered | 14 |
| occluded (all of these are also cluttered) | 4 |
| untagged | 14 |

## Labelling rules
| Case | `grasp` region |
|---|---|
| Hammer, knife, screwdriver, spoon, spatula | Whole visible handle; head, blade, shaft and bowl excluded |
| Utility knife | The blue body |
| Mug (pour) | Handle only; the hole is excluded |
| Frying pan (pour) | Handle only; for the wire handle, the visible metal strips |
| Bottle (pour) | Body below the shoulder; cap and neck excluded |
| Clean (`grasp_clean`) | Visible interior including the rim |

- `cluttered`: several other objects compete in the scene.
- `occluded`: the target is partly hidden by another object.
- No `object` outlines were drawn, so object-mask IoU is not reported.

## Excluded images
| Image | Reason |
|---|---|
| hammer03.avif | Format the pipeline cannot read |
| hammer05.jpg | Collage of many hammers |
| mug04.jpg | Collage of many mugs |
| mug01.jpg | Several similar mugs, target ambiguous |
| pan02.jpeg | Two matching pans |
| screwdriver01.jpg | Many screwdrivers in a rack |
| screwdriver04.jpg | No screwdriver I could identify with confidence |
| spoon02.jpeg | Pile of matching spoons |
| spoon03.jpeg | Two similar spoons |

## Caveats
- `spoon04.jpg` shows a wooden spatula and fork, not a spoon. It is labelled as the spatula.
  It also appears to be the same scene as `pan03.jpeg`, so the two are not independent.
- `clutter05.jpeg` contains a second red-handled pan; the target is the front frying pan.
- Record each image's source and licence. `hammer04.jpeg` appears to carry a stock watermark.
