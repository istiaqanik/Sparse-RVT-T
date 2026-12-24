library(ggplot2)

# Load measured energy, latency and accuracy
e <- read.csv("results/energy_20261223/energy_summary.csv")
a <- read.csv("results/gen1_validation.csv")

d <- merge(e, a, by = "variant")

stopifnot(
  nrow(d) == 6,
  all(d$trials == 5),
  all(d$batches == 2349)
)

d$AP <- 100 * d$val.AP

variants <- c(
  "dense",
  "global100",
  "global50",
  "per_partition50",
  "global50_mlp",
  "per_partition50_mlp"
)

labels <- c(
  "Dense",
  "Global 100%",
  "Global 50%",
  "Per-partition 50%",
  "Global 50%+sMLP",
  "Per-partition 50%+sMLP"
)

d$variant <- factor(d$variant, levels = variants)
d <- d[order(d$variant), ]
d$label <- labels

# Direct annotation from the same measured energy used for bubble area.
d$label_energy <- sprintf("%s\n%.3f J/frame", d$label, d$energy_frame_J_mean)

palette <- c(
  "dense" = "#999999",
  "global100" = "#555555",
  "global50" = "#E69F00",
  "per_partition50" = "#0072B2",
  "global50_mlp" = "#E69F00",
  "per_partition50_mlp" = "#0072B2"
)

d$label_x <- d$median_ms_mean
d$label_y <- d$AP + c(
  1.20, 1.20, 1.15, -1.15, 1.15, -1.15
)

p <- ggplot(
  d,
  aes(x = median_ms_mean, y = AP)
) +
  geom_point(
    aes(size = energy_frame_J_mean, fill = variant),
    shape = 21,
    colour = "black",
    stroke = 0.5
  ) +
  geom_text(
    aes(x = label_x, y = label_y, label = label_energy),
    size = 3,
    lineheight = 0.95
  ) +
  scale_fill_manual(
    values = palette,
    guide = "none"
  ) +
  scale_size_area(
    name = "Energy (J/frame)",
    max_size = 8,
    limits = c(0, 3),
    guide = "none"  # Exact values appear next to each bubble.
  ) +
  scale_x_continuous(
    breaks = seq(450, 750, 50),
    limits = c(390, 780)
  ) +
  scale_y_continuous(
    breaks = seq(38, 48, 2),
    limits = c(37, 48)
  ) +
  labs(
    x = "Inference latency (ms)",
    y = "Gen1 mAP (points)",
    caption = paste(
      "Bubble area and labels: monitored PMIC rail energy (J/frame), Raspberry Pi 5.",
      "\nmAP: full Gen1 GPU validation.",
      "Latency: mean of five trial medians."
    )
  ) +
  theme_bw(base_size = 10) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(
      colour = "grey90",
      linewidth = 0.25
    ),
    legend.position = "none",
    axis.text = element_text(colour = "black"),
    plot.caption = element_text(
      size = 7,
      hjust = 0
    )
  )

dir.create("figures", showWarnings = FALSE)

ggsave(
  "figures/accuracy_latency_energy.pdf",
  plot = p,
  width = 7.16,
  height = 3.8,
  units = "in"
)

ggsave(
  "figures/accuracy_latency_energy.png",
  plot = p,
  width = 7.16,
  height = 3.8,
  units = "in",
  dpi = 600
)

cat("Trade-off figures generated successfully.\n")

