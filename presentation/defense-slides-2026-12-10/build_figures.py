"""Figures of the defense slides, built at slide size with large labels from the same data as the report.

Sources: `../report-2026-12-10/data` (results collected from the cluster), the saved outputs of the two
notebooks, the image sheets of the sampler diagnostic in `imagenet64_rl/`."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "report-2026-12-10"
FIGURES = HERE / "figures"
PROJECT = HERE.parent.parent / "imagenet64_rl"
BLUE, ORANGE, GREEN, RED, GRAY = "#1f4e79", "#d97706", "#2e7d32", "#b3261e", "#666666"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})
FIGURES.mkdir(exist_ok=True)

first = json.loads((REPORT / "data" / "imagenet.json").read_text())
second = json.loads((REPORT / "data" / "imagenet2.json").read_text())


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(figure)
    print("written", name)


# 2. MNIST, digits 5 to 9: the same noises for three models, 8 noises per block
samples = Image.open(REPORT / "data" / "notebook_discriminator" / "cell30_output5.png").convert("RGB")
width, height = samples.size
figure, axes = plt.subplots(1, 2, figsize=(13.3, 3.6))
for k, axes_column in enumerate(axes):
    axes_column.imshow(samples.crop((k * width // 2, 0, (k + 1) * width // 2, height)))
    axes_column.set_xticks([])
    axes_column.set_yticks([height / 6, height / 2, 5 * height / 6])
    axes_column.set_yticklabels(["Pretrained", "GRPO", "GRPO + D"] if k == 0 else ["", "", ""], fontsize=17)
    axes_column.tick_params(axis="y", length=0)
    for name in axes_column.spines.values():
        name.set_visible(False)
figure.tight_layout()
save(figure, "mnist_discriminator_samples")

# 3. ImageNet64: base model and the collapsed run on the same noises, two blocks of 8 classes
collapse = Image.open(PROJECT / "online_class_kl_base_vs_80.png").convert("RGB")
width, height = collapse.size
half = width // 2
figure, axes = plt.subplots(2, 2, figsize=(13.3, 3.6))
figure.subplots_adjust(wspace=0.04, hspace=0.06)
for row in range(2):
    for column in range(2):
        axes_panel = axes[row, column]
        axes_panel.imshow(collapse.crop((column * half, row * height // 2, (column + 1) * half, (row + 1) * height // 2)))
        axes_panel.set_xticks([])
        axes_panel.set_yticks([])
        axes_panel.spines[:].set_visible(False)
        if column == 0:
            axes_panel.set_yticks([height / 4])
            axes_panel.set_yticklabels(["Base model" if row == 0 else "GRPO, class reward"], fontsize=16)
            axes_panel.tick_params(axis="y", length=0)
save(figure, "imagenet_red")

# 4. ImageNet64: one model, two samplers
top = Image.open(PROJECT / "sampler_diagnostic_euler_maruyama_fp16.png").convert("RGB")
bottom = Image.open(PROJECT / "sampler_diagnostic_ddim_float32.png").convert("RGB")
# The left half of each sheet: the same four classes and noises under the two samplers
figure, axes = plt.subplots(1, 2, figsize=(13.3, 3.5))
for axes_column, sheet, label in zip(axes, (top, bottom), ("Euler-Maruyama: grain, sharpness 0.110", "DDIM: clean, sharpness 0.059")):
    axes_column.imshow(sheet.crop((0, 0, sheet.size[0] // 2, sheet.size[1])))
    axes_column.set_xticks([])
    axes_column.set_yticks([])
    axes_column.spines[:].set_visible(False)
    axes_column.set_title(label, fontsize=16, loc="left")
figure.tight_layout()
save(figure, "imagenet_samplers")

# 5. ImageNet64: reward under four samplers
diagnostic = second["diag"]
keys = ["euler_maruyama_float16", "euler_maruyama_float32", "ddim_float16", "ddim_float32"]
labels = ["Euler-Maruyama\nFP16", "Euler-Maruyama\nFP32", "DDIM\nFP16", "DDIM\nFP32"]
head_a = [diagnostic["samplers"][key]["generated_reward_mean_pilot2800"] for key in keys]
head_b = [diagnostic["samplers"][key]["generated_reward_mean_step1000"] for key in keys]
real_a, real_b = diagnostic["real_reward_mean_pilot2800"], diagnostic["real_reward_mean_step1000"]
figure, axes = plt.subplots(figsize=(9.6, 5.2))
positions, bar = list(range(4)), 0.36
for offset, values, color, label in ((-bar / 2, head_a, BLUE, "Head at step 2800"), (bar / 2, head_b, ORANGE, "Head at step 1000")):
    bars = axes.bar([value + offset for value in positions], values, bar, color=color, label=label)
    for rectangle in bars:
        top_value = rectangle.get_height()
        axes.annotate(f"{top_value:+.1f}", (rectangle.get_x() + rectangle.get_width() / 2, top_value), ha="center",
                      va="bottom" if top_value >= 0 else "top", xytext=(0, 4 if top_value >= 0 else -4), textcoords="offset points", fontsize=14)
axes.axhline(0, color="black", linewidth=0.8)
axes.axhline(real_a, color=BLUE, linestyle="--", linewidth=1.4, label=f"Real images, head 2800: {real_a:+.1f}")
axes.axhline(real_b, color=ORANGE, linestyle="--", linewidth=1.4, label=f"Real images, head 1000: {real_b:+.1f}")
axes.set_xticks(positions)
axes.set_xticklabels(labels)
axes.set_ylabel("Mean discriminator logit")
axes.set_ylim(-17, 21)
axes.legend(loc="upper left", fontsize=14)
figure.tight_layout()
save(figure, "imagenet_sampler_reward")

# 6. ImageNet64: Adjoint Matching reward by step
rows = first["am_full_iterations"]
figure, axes = plt.subplots(figsize=(9.6, 5.2))
axes.plot([row["optimizer_steps"] for row in rows], [row["reward_mean"] for row in rows], color=BLUE, linewidth=1.6, label="Training trajectories")
base, evaluation = first["am_full_evals"]["base_eval.json"], first["am_full_evals"]["eval_000300.json"]
axes.axhline(base["reward_mean"], color=GRAY, linestyle="--", linewidth=1.4, label=f"Base model: {base['reward_mean']:.2f}")
axes.scatter([300], [evaluation["reward_mean"]], color=RED, zorder=5, s=90, label=f"Step 300: {evaluation['reward_mean']:.2f}")
axes.axhline(7.46, color=GREEN, linestyle=":", linewidth=1.8, label="Real images: +7.46")
axes.set_xlabel("Optimizer step")
axes.set_ylabel("Mean discriminator logit")
axes.set_xlim(0, 400)
axes.set_ylim(-10.5, 9)
axes.legend(loc="upper right", fontsize=14)
figure.tight_layout()
save(figure, "imagenet_am_reward")

# 7. ImageNet64: the Gaussian class density against the trained head
small = first["drl_gaussian_check_20261210_a2/run/gaussian.json"]
large = first["drl_gaussian_check_20261210_a4/run/gaussian.json"]
values = {16: small["g1_pca_16"], 32: small["g1_pca_32"], 64: small["g1_pca_64"], 128: large["g1_pca_128"], 256: large["g1_pca_256"],
          512: large["g1_pca_512"], 768: large["g1_pca_768"]}
components = sorted(values)
figure, axes = plt.subplots(figsize=(9.6, 5.2))
axes.plot(components, [values[size]["held_out"]["auc"] for size in components], color=BLUE, marker="o", markersize=8, linewidth=2, label="Gaussian of the class")
axes.axhline(large["discriminator_head"]["auc"], color=RED, linestyle="--", linewidth=1.8, label=f"Trained head: {large['discriminator_head']['auc']:.3f}")
axes.axhline(large["g2_shared_covariance"]["held_out"]["auc"], color=GREEN, linestyle="--", linewidth=1.8, label=f"Linear ratio to the base: {large['g2_shared_covariance']['held_out']['auc']:.3f}")
axes.set_xscale("log", base=2)
axes.set_xticks(components)
axes.set_xticklabels([str(size) for size in components])
axes.set_xlabel("Principal components kept out of 768")
axes.set_ylim(0.7, 1.0)
axes.set_ylabel("AUC, real against fake")
axes.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=14)
figure.tight_layout()
save(figure, "imagenet_gaussian_auc")

# 8. ImageNet64: validation BCE of the DINOv2 heads
histories = first["histories"]
runs = [("drl_d_cache_20261209", "DINOv2-B, Euler-Maruyama fakes", BLUE),
        ("drl_d_large_full_20261209", "DINOv2-L, Euler-Maruyama fakes", GREEN),
        ("drl_d_amcache_20261210", "DINOv2-B, DDIM fakes", RED)]
figure, axes = plt.subplots(figsize=(9.6, 5.2))
for run, label, color in runs:
    history = histories[run + "/history_dino_r1_0.jsonl"]
    axes.plot([row["step"] for row in history], [row["bce"] for row in history], color=color, linewidth=2.2, label=label)
axes.set_xlabel("Optimizer step of the discriminator")
axes.set_ylabel("Validation BCE")
axes.set_xlim(0, 4000)
axes.set_ylim(0, 0.12)
axes.legend(loc="upper right", fontsize=14)
figure.tight_layout()
save(figure, "imagenet_discriminator_bce")

# 9. ImageNet64: micro-batch against memory
fit = [row for row in first["drl_am_soc_fit_20261210_a3/fit/measure.json"] if row["trained"]]
figure, axes = plt.subplots(figsize=(9.6, 5.0))
axes.plot([row["micro_batch"] for row in fit], [row["peak_gib"] for row in fit], color=BLUE, marker="o", markersize=9, linewidth=2, label="Peak memory")
for row in fit:
    axes.annotate(f"{row['peak_gib']:.0f}", (row["micro_batch"], row["peak_gib"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=14)
axes.axhline(79.25, color=RED, linestyle="--", linewidth=1.6, label="Card memory, 79 GiB")
axes.set_xlabel("Micro-batch, trajectories per card")
axes.set_ylabel("GiB")
axes.set_xticks([18, 30, 42, 54])
axes.set_xlim(12, 60)
axes.set_ylim(0, 90)
axes.legend(loc="upper left", fontsize=14)
figure.tight_layout()
save(figure, "imagenet_microbatch")

# 11. MNIST in pixel space: the pretrained model and after GRPO with a pixel MMD reward
strip = Image.open(HERE / "data" / "mnist_pixel_mmd" / "cell22_out5.png").convert("RGB")
figure, axes = plt.subplots(figsize=(13.3, 2.6))
axes.imshow(strip)
axes.set_xticks([])
axes.set_yticks([])
axes.spines[:].set_visible(False)
figure.tight_layout()
save(figure, "mnist_pixel_mmd")

# 12. Wallaby, one objective and three methods: the same eight noises before and after training
gallery = Image.open(HERE / "data" / "wallaby_methods" / "cell20_out0.png").convert("RGB")
left, top, right = 125, 28, 1200
rows = 5
strip_height = gallery.size[1] - top
figure, axes = plt.subplots(figsize=(13.3, 5.4))
axes.imshow(gallery.crop((left, top, right, gallery.size[1])))
axes.set_xticks([])
axes.set_yticks([(index + 0.5) * strip_height / rows for index in range(rows)])
axes.set_yticklabels(["Before training", "GRPO, 192 batches", "AM, 192 batches", "DRaFT-2, 192 batches", "DRaFT-2, 384 batches"], fontsize=15)
axes.tick_params(axis="y", length=0)
for name in axes.spines.values():
    name.set_visible(False)
figure.tight_layout()
save(figure, "wallaby_methods")
