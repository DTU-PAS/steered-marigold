---
venue: ICRA
year: 2025
repo: DTU-PAS__steered-marigold
url: https://github.com/DTU-PAS/steered-marigold
commit: 7c070f8
paper: "SteeredMarigold: Steering Diffusion Towards Depth Completion of Largely Incomplete Depth Maps"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/replication_hooks.py, docker/fetch_data.sh
base_image: python:3.10-slim-bookworm
gpu_required: "yes"
data: "downloaded: NYUv2 labelled set (3.0 GB, cs.nyu.edu) and the Marigold v1-0 weights (4.5 GB, Hugging Face, not gated)"
demo: "the authors' validation commands on 327 of the 654 NYUv2 test images: plain Marigold, steering with the centre erased, steering with uniform samples; means compared with Tables I and II"
run_command: "docker build -t steeredmarigold:demo . && docker run --rm --gpus all --user \"$(id -u):$(id -g)\" -v <data>:/data:ro -v <out>:/out steeredmarigold:demo"
result: partial
result_detail: "Later run on all 654 test images: every mean within 1.5 % of Tables I and II (PASS; see the last note). First run: FAIL on our criterion, 327 of 654 test images. Uniform samples, factor 0.1: REL 0.0198 +- 0.0007 (paper 0.0196), RMSE 0.098 m (0.097). Centre erased, whole image: REL 0.0386 +- 0.0052 (0.0352), RMSE 0.204 m (0.185), plain Marigold 0.0639 (0.0618). Erased area: REL 0.0580 +- 0.0091 (0.0510), plain 0.0651 (0.0610); the gain there (-0.0071 +- 0.0095) is not significant, because of a few images with very large errors, and the intervals are wider than our limit"
fixes: "stabilityai/stable-diffusion-2 is no longer on Hugging Face, the same VAE, text encoder and scheduler taken from the Marigold repository; versions pinned for transformers, accelerate, pillow, NumPy; a seed per image; one diffusion per setting instead of one per evaluation area; triangulation reused in the interpolation (identical results)"
image_size: 5.6 GB
build_minutes: 16
work_minutes: 400 (mostly unattended runs)
date: "2026-12-29"
---

## Summary

**Later the three main settings were run on all 654 test images, and there every mean is within 1.5 % of Tables I and II (see the notes at the end).** The text up to the first reviewer note describes the first run, on 327 images.

SteeredMarigold completes sparse depth maps without training: after every denoising step, the Marigold depth diffusion model is pushed towards the known depth points. We ran the authors' code and settings with the released Marigold weights on every second image of the NYUv2 test split (327 of 654).

**Table I (points over the whole image) is reproduced closely**: REL 0.0198 against 0.0196 for factor 0.1, and the gains from factors 0.2 to 0.4 are those of the paper. **Table II (no points in the central 408 x 248 area) is reproduced less well.** All our means are worse than the paper's, plain Marigold by 3 to 7 % in REL, RMSE and MAE, SteeredMarigold by 9 to 15 %. Over the whole image steering is clearly better than plain Marigold. Inside the erased area it is better for 85 % of the images, but a few images get very large errors, and the mean gain in REL is not significant.

Our criterion, written before the first test image, is not met, so the result is `partial`. Every mean is within 5 % plus the 95 % interval of our subset; the criterion fails because five of these intervals are too wide for the precision it demands, and because the REL gain in the erased area is not significant.

## Repository

One branch, Apache-2.0, 11 Python files, three shell scripts with the commands of the paper. One issue, about hosting a model on Hugging Face; the authors answered that there is none, because the method uses Marigold as it is.

## Steps

1. Read the paper (arXiv 2409.10202v2; tables also from the page image), the code and the issue.
2. **The scripts cannot run as published today**: they load the VAE, text encoder and scheduler from `stabilityai/stable-diffusion-2`, and Hugging Face answers "Invalid username or password" (HTTP 401) for it, as it does for missing repositories. `prs-eth/marigold-depth-v1-0` contains these parts. We compared the checksums with the mirror `sd2-community/stable-diffusion-2`: VAE, scheduler configuration, tokenizer and the `.bin` text encoder are identical.
3. Weights: UNet and VAE in fp32 as in the scripts; the text encoder, used only for the empty prompt, from the fp16 file, to limit the download. NYU's server reset the connection once; the download was resumed.
4. Image: first attempt with the PyTorch index only failed on a build dependency of another package; PyPI has the same CUDA 12.1 build of torch 2.1.2.
5. `docker/run_demo.py` takes the commands from the authors' shell scripts and changes only paths, the dataset class and the evaluation function, which are command line options. The dataset class is theirs with a list of images and a seed per image (the code sets none). The evaluation calls their functions for each area on one prediction; their scripts repeat the diffusion for every area.
6. Each denoising step interpolates twice over the same points. We keep the triangulation between the two calls. On two pilot images and both steered settings, predictions and metrics are identical, byte for byte, with and without this.
7. Pilot on 13 images outside the test split: about 18 s per steered image with two processes on the GPU, so the whole split for all six settings would need about 16 hours. We fixed 327 images for the three main settings and 82 of them for factors 0.2 to 0.4.
8. Criterion, written before the first test image and not changed. Deciding: 8 rows (Table I plain and factor 0.1, Table II three areas each).
   - Each mean within 5 % of the paper (delta1: 0.005) plus the half-width of the 95 % interval of our subset; this limit itself at most 20 % of the paper's value (delta1: 0.015).
   - Centre erased: steering lowers REL, RMSE and MAE in the large and medium areas, for REL and MAE with the 95 % interval of the paired differences below zero; nothing significantly worse in the small area.
9. Ran the three settings (4.4 hours), then the extra factors (1.3 hours). After the verdict, and because of the outliers: six images with three other seeds and without `--align`.

## Result

Mean over images ± half-width of the 95 % interval for the mean of the 654 images (normal approximation with finite-population factor). Paper in brackets. RMSE and MAE in metres.

| Setting | Area | REL | delta1 | RMSE | MAE |
| --- | --- | --- | --- | --- | --- |
| **Table I, 327 images** | | | | | |
| Marigold | 608x448 | 0.0633 ± 0.0043 (0.0615) | 0.9510 ± 0.0089 (0.9548) | 0.256 ± 0.016 (0.248) | 0.161 ± 0.011 (0.156) |
| Steered, 0.1 | 608x448 | 0.0198 ± 0.0007 (0.0196) | 0.9965 ± 0.0003 (0.9965) | 0.0977 ± 0.0048 (0.0969) | 0.0529 ± 0.0024 (0.0524) |
| **Table II, centre erased, 327 images** | | | | | |
| Marigold | 608x448 | 0.0639 ± 0.0043 (0.0618) | 0.9517 ± 0.0092 (0.9559) | 0.267 ± 0.019 (0.256) | 0.167 ± 0.012 (0.160) |
| Marigold | 408x248 | 0.0651 ± 0.0047 (0.0610) | 0.9485 ± 0.0102 (0.9570) * | 0.296 ± 0.026 (0.279) | 0.192 ± 0.016 (0.180) |
| Marigold | 358x198 | 0.0671 ± 0.0050 (0.0630) | 0.9463 ± 0.0105 (0.9536) * | 0.308 ± 0.029 (0.291) | 0.204 ± 0.018 (0.191) |
| Steered, 0.1 | 608x448 | 0.0386 ± 0.0052 (0.0352) | 0.9809 ± 0.0045 (0.9834) | 0.204 ± 0.024 (0.185) | 0.105 ± 0.011 (0.096) |
| Steered, 0.1 | 408x248 | 0.0580 ± 0.0091 (0.0510) * | 0.9656 ± 0.0070 (0.9718) | 0.286 ± 0.036 (0.259) | 0.171 ± 0.022 (0.152) |
| Steered, 0.1 | 358x198 | 0.0659 ± 0.0110 (0.0573) * | 0.9599 ± 0.0080 (0.9646) | 0.311 ± 0.040 (0.285) | 0.196 ± 0.026 (0.174) * |

\* Not met: the interval of our subset is too wide for the criterion.

**Steered minus plain Marigold, centre erased**, paired per image (± 95 % interval without the finite-population factor; the paper's difference in brackets):

| Area | REL | RMSE | MAE | Images with lower REL |
| --- | --- | --- | --- | --- |
| 608x448 | -0.0253 ± 0.0055 (-0.0266) | -0.063 ± 0.017 (-0.070) | -0.062 ± 0.010 (-0.064) | 320 of 327 |
| 408x248 | **-0.0071 ± 0.0095** (-0.0100) | -0.010 ± 0.025 (-0.021) | -0.021 ± 0.018 (-0.028) | 278 of 327 |
| 358x198 | -0.0012 ± 0.0119 (-0.0057) | +0.003 ± 0.029 (-0.006) | -0.008 ± 0.022 (-0.017) | 255 of 327 |

**Steering factors** (not deciding), 82 images, difference to factor 0.1 on the same images:

| Factor | REL | RMSE | MAE |
| --- | --- | --- | --- |
| 0.2 | -0.0050 ± 0.0005 (-0.0052) | -0.0203 ± 0.0028 (-0.0192) | -0.0127 ± 0.0016 (-0.0132) |
| 0.3 | -0.0070 ± 0.0007 (-0.0072) | -0.0260 ± 0.0036 (-0.0255) | -0.0177 ± 0.0021 (-0.0182) |
| 0.4 | -0.0080 ± 0.0008 (-0.0082) | -0.0284 ± 0.0040 (-0.0282) | -0.0203 ± 0.0024 (-0.0207) |

**The large errors with the centre erased** (looked at after the verdict). The median REL in the erased area is 0.037 with steering and 0.047 without, but image 679 has 1.66 with steering against 0.36 without, image 656 0.95 against 0.48, and image 47 0.70 against 0.24. All three show bathrooms with large mirrors, in which the sensor measured the depth of the reflection. The final fit of scale and shift then has a slope of 10 to 15, against at most 1.6 for plain Marigold on the same images.

- It is not bad luck with the noise: three more seeds give 1.32 to 1.60 for image 679, 0.34 to 0.91 for 656, and 0.48 to 0.96 for 47.
- Without image 679 alone the steered REL is 0.0357 / 0.0531 / 0.0599 for the three areas (paper 0.0352 / 0.0510 / 0.0573), and the gain in the 408x248 area is -0.0111 ± 0.0053. We chose this image after seeing the results, so this does not count for the verdict. It does show how much one image weighs in half of the split.
- Without `--align`, which the authors use for the incomplete maps only, REL in that area is lower for four of the six worst images (679: 0.44), slightly higher for one and much higher for image 47 (3.39). The option alone does not explain the errors. The cause is not confirmed.

**Check of the metric.** A separate script, which uses nothing from the repository, recomputed all values from the saved predictions and the `.mat` file, including the choice of the depth points: the same means to all printed digits, largest difference for one image 0.00001 m in RMSE. The paper's RMSE is the mean of the values per image. Over all pixels together it would be larger (0.360 instead of 0.204 m for the steered whole image) and in the erased area steering would then be worse than plain Marigold (0.535 against 0.429 m).

Output of the final image, from the stored results of the 327 images:

```
[demo] 327 images; mean +- half-width of the 95 % interval (paper, 654 images)
[demo] outside: marigold II 408x248 d1 0.9485 (paper 0.9570, limit +-0.0152)
[demo] outside: marigold II 358x198 d1 0.9463 (paper 0.9536, limit +-0.0155)
[demo] outside: incomplete II 408x248 REL 0.0580 (paper 0.0510, limit +-0.0116)
[demo] outside: incomplete II 358x198 REL 0.0659 (paper 0.0573, limit +-0.0139)
[demo] outside: incomplete II 358x198 MAE 0.1961 (paper 0.1743, limit +-0.0351)
[demo] outside: steering, 408x248: REL -0.0071+-0.0095
[demo] RESULT: FAIL
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/DTU-PAS__steered-marigold.git
cd DTU-PAS__steered-marigold
docker build -t steeredmarigold:demo .
docker/fetch_data.sh <data>          # 7.5 GB; downloads resume
mkdir -p <out>
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out steeredmarigold:demo
```

This takes about 4.4 hours on an RTX 3090 and can be stopped and started again with the same `<out>`. For a quick look add `-e IMAGES=4` (no verdict). Whole split, about 9 hours: `-e IMAGES=654`. Other factors, in the same `<out>`: `-e SETS=uniform0.2,uniform0.3,uniform0.4 -e IMAGES=82`. Values per image and predictions (16-bit PNG, before scale and shift) are in `<out>/<setting>/worker*/`. The exit code is 1 when the last line says FAIL.

## Limitations / notes

- Half of the test split, not all of it: the numbers are estimates of the full means, with the intervals given. (Written after the first run. The complete split was run later, see the last notes: the gap closes.)
- An NVIDIA GPU is required (`steering.to("cuda")`). Two processes used 13.7 GB together. Containers ran with 2 CPUs and 24 GB of memory.
- The seeds of the paper are not known; ours is the image number, the same depth points and initial noise for every setting.
- The baselines BP-Net and CompletionFormer were not run. The conda environment of the README was not tried in these runs (it was later, see the last section); we used pip with the same versions of torch, torchvision and diffusers. xformers is in the environment file but the code never enables it.
- For uniform samples the scripts scale the depth points to -1..1 by their minimum and maximum; the least-squares fit of section III-C is used only with `--align`, for the incomplete maps.
- The ground truth is the raw depth map of NYUv2, not the filled one, and the depth points used for steering are part of the ground truth that is evaluated, in the authors' code and here.

## Reviewer note (2026-12-29)

- Recomputed with a separate script from the `per_image.csv` files: all means, intervals and paired differences above agree,
  the images are every second line of the authors' test list, and leaving out image 679 gives the values stated. For 52
  randomly chosen predictions the error in the erased area was also recomputed from the saved PNG and the NYUv2 file; the largest
  difference in REL is 0.000002. The criterion file is older than the first prediction.
- That the worst images show mirrors was not checked by the reviewer.
- The result stays **partial**: the criterion was not met and only half of the test split was used.

## Addition: all 654 test images (2026-12-29)

After the verdict above, which rests on every second test image (327 of 654), the missing images were run with the same image and settings. Two of the six settings are complete. All of Table II for SteeredMarigold and Marigold can now be compared on the paper's full test set (ours, paper in brackets):

| Method | Evaluated area | REL | d1 | RMSE | MAE |
|---|---|---|---|---|---|
| SteeredMarigold | 608x448 | 0.0350 (0.0352) | 0.9841 (0.9834) | 0.1870 (0.1854) | 0.0962 (0.0960) |
| SteeredMarigold | 408x248 | 0.0512 (0.0510) | 0.9708 (0.9718) | 0.2612 (0.2586) | 0.1533 (0.1523) |
| SteeredMarigold | 358x198 | 0.0576 (0.0573) | 0.9654 (0.9646) | 0.2838 (0.2850) | 0.1748 (0.1743) |
| Marigold | 608x448 | 0.0616 (0.0618) | 0.9575 (0.9559) | 0.2554 (0.2555) | 0.1591 (0.1599) |
| Marigold | 408x248 | 0.0616 (0.0610) | 0.9569 (0.9570) | 0.2817 (0.2794) | 0.1806 (0.1799) |
| Marigold | 358x198 | 0.0631 (0.0630) | 0.9555 (0.9536) | 0.2920 (0.2906) | 0.1905 (0.1912) |

The larger differences seen on 327 images came from the choice of images. In the erased area (408x248), SteeredMarigold has the lower REL on 560 of 654 images.

The rest of the run stopped early because of a hardware fault: uniform0.1 (Table I) has 346 of 654 images, uniform0.2 to 0.4 still have 82. The result label is unchanged.

Review: the averages were recomputed from the per-image files with separate code, the 654 image numbers equal the authors' test list, and for 52 images REL was recomputed from the saved predictions (largest difference 1.7e-6).

## Reviewer note (2026-12-29): the complete test split

- The three deciding settings were run afterwards on all 654 test images, with the same script, seeds and limits as in `CRITERION.txt` (which was
  written for 327 images). On the complete split the demo prints **PASS**: every mean is within 1.5 % of Tables I and II. In brackets the paper:

| Setting | Area | REL | delta1 | RMSE | MAE |
|---|---|---|---|---|---|
| uniform samples, factor 0.1 | 608x448 | 0.0197 (0.0196) | 0.9966 (0.9965) | 0.0967 (0.0969) | 0.0526 (0.0524) |
| centre erased, steered | 608x448 | 0.0350 (0.0352) | 0.9841 (0.9834) | 0.1870 (0.1854) | 0.0962 (0.0960) |
| centre erased, steered | 408x248 | 0.0512 (0.0510) | 0.9708 (0.9718) | 0.2612 (0.2586) | 0.1533 (0.1523) |
| centre erased, steered | 358x198 | 0.0576 (0.0573) | 0.9654 (0.9646) | 0.2838 (0.2850) | 0.1748 (0.1743) |
| plain Marigold | 408x248 | 0.0616 (0.0610) | 0.9569 (0.9570) | 0.2817 (0.2794) | 0.1806 (0.1799) |

- So the FAIL above came from the subset of images, not from the code. In the erased area (408x248) steering is now significantly better than plain
  Marigold (REL -0.0104 +- 0.0049); in the smallest area (358x198) the gain is not significant (REL -0.0055 +- 0.0061).
- Means recomputed from the per-image files; the uniform setting also scored from the stored 16-bit depth images with a separate script (own random
  points for scale and shift): REL 0.0198, delta1 0.9966, RMSE 0.0963, MAE 0.0527.
- The result stays `partial`: the criterion fixed in advance was for the subset and failed, and the factors 0.2 to 0.4 were run on 82 images only.

## Test of this branch (2026-12-30)

- **Changes to the Docker files since the runs above**: `docker/run_demo.py` now prints every criterion with its limit, not only those that are not met (the criteria and limits are the same); `docker/fetch_data.sh` stops when a server answers with an HTTP error, instead of asking 20 times; `.dockerignore` also excludes the folders `data` and `out`.
- **Stored results** scored with the new version: all 654 images give the means above and `RESULT: PASS`; the first 327 images give the means of the first run and `RESULT: FAIL`, with the same six criteria not met.
- **`docker/fetch_data.sh`** was run in full for the first time. It was stopped in the middle of the UNet file and started again, and it continued there. (A second stop came from editing the script while it ran; the final version then ran to its end.) NYU and Hugging Face did not refuse any request. All 14 files have the same SHA-256 as those of the runs above.
- **Demo with these files** (`IMAGES=4`, three settings, two processes): 4.4 minutes, 13.7 GB of GPU memory, at most 65 C. All 32 rows of metrics are identical, to the last digit, to those of the same images in the run on 654.
- **`stabilityai/stable-diffusion-2`**: Hugging Face still answers with HTTP 401, and the unchanged `validate_marigold` stops when it loads the tokenizer ("is not a valid model identifier"). The checksums of the VAE, tokenizer, scheduler and `.bin` text encoder in `prs-eth/marigold-depth-v1-0` were compared again with `sd2-community/stable-diffusion-2`, and are equal. The `.safetensors` text encoders differ as files.
- **The README environment and the authors' own scripts**: the environment of `environment.yml` and `requirements.txt` was created with micromamba (instead of conda) without any change; pip chose transformers 4.48.3, accelerate 1.15.0 and NumPy 1.26.4. In it, all three `validate_*` scripts (11 commands) ran to their end on the first two test images. The only changes were the model name (`prs-eth/marigold-depth-v1-0` instead of `stabilityai/stable-diffusion-2`) and `--val-max-steps 2` to limit the images. The REL values are close to those of the demo for the same images, but not equal, because the scripts set no seed. This took 12 minutes, 7.6 GB of GPU memory, at most 64 C.
- **Fresh clone of this branch**: the image was built, and the demo ran on 2 images with one process (`-e IMAGES=2 -e WORKERS=1`). 3.5 minutes, 6.9 GB of GPU memory, at most 64 C. All 16 rows of metrics are again identical to the run on 654. The new text of this log was added after this test; the other files did not change.
- **The large errors with the centre erased, on all 654 images** (chosen after seeing the results, so not part of any verdict). REL in the 408x248 area is above 0.5 for three images with steering (679, 656, 47) and for none without; it is above 0.2 for 11 and 14 images. Without image 679 the gain is -0.0124 +- 0.0029 instead of -0.0104 +- 0.0049. In 13 images the correlation between plain Marigold and the known depth points is below 0.5; their mean REL is 0.384 with steering and 0.239 without, and steering is better in 7 of them. In the other 641 images steering is better in 553. The three worst images were looked at: they are bathrooms with large mirrors, and the depth in the mirror is that of the reflection. The least-squares fit of `--align` may play a part when the estimate correlates badly with the known depths, but the runs without `--align` (above) show that it is not the only reason. The cause is not confirmed.
- `pyflakes` finds nothing in the added Python files; `bandit` only notes the use of `subprocess` (low).
