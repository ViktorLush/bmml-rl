# Adjoint Matching and SFT on ImageNet64 (wallaby)

Runs of the notebook `notebooks/imagenet64_distributional_rl/` on ImageNet64, class wallaby (104), from the
official U-ViT-M/4 checkpoint, seed 0, one A100 card per run, 2026-12-11.

Arms:

- Adjoint Matching with three rewards: the first variation of the squared MMD to the 1000 real training
  images (`mmd`), the logit of the frozen discriminator head (`disc`), the log-probability of wallaby under
  EVA-02-Base (`class`). Every arm carries the KL to the frozen base model in its objective (weight 0.1).
- SFT on the 1000 real training images, 64 images per step (`sft`) and 512 images per step (`sft512`).

500 iterations were planned. The AM arms were stopped at iteration 150 (`mmd`) and 200 (`disc`, `class`),
the SFT arms ran their 200. The metrics are evaluated every 50 iterations on the same 512 generated images,
the reward is logged at every iteration. Iteration 0 is the pretrained model.

## Files

`csv/manifest.csv` lists every csv file with its quantity, unit, columns and a note. The files with the
metrics have the columns `arm, label, iteration, value`, the files with the training curves have the value
of the iteration and the mean over 10 iterations.

- `wallaby_fd.csv`, `wallaby_fid.csv`: Frechet distance in DINOv2 features and FID in Inception features,
  512 generated wallaby against 512 real wallaby. The floor between two real samples is 404.6 and 56.3.
- `random_fd.csv`, `random_fid.csv`: the same for 512 generated images of random classes against real
  validation images of the same classes.
- `class_rate.csv`: share of the 512 generated images that EVA-02-Large calls wallaby.
- `diversity.csv`: mean pairwise distance between the 512 generated images in unit DINOv2 features
  (1.093 and 1.086 for two real samples).
- `reward_mmd.csv`, `reward_disc.csv`, `reward_class.csv`: the training reward of every AM arm in its own
  units.
- `reward_std_units.csv`: the three rewards divided by the standard deviation of the reward on base samples
  (0.0575, 6.515 and 2.688).
- `sft_loss.csv`: the denoising loss of the two SFT arms.

`figures/` holds the graph of every csv file and `slide_generations_methods.png`, the sheet of generated
images used in the defense deck.
