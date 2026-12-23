library(ggplot2)
library(grid)

# Load experimental results
d <- read.csv(
  "results/energy_20261223/energy_summary.csv"
)

variants <- c(
  "dense",
  "global100",
  "global50",
  "per_partition50",
  "global50_mlp",
  "per_partition50_mlp"
)

stopifnot(
  nrow(d) == 6,
  setequal(d$variant, variants),
  all(d$trials == 5)
)

d$variant <- factor(d$variant, levels = variants)
d <- d[order(d$variant), ]

labels <- c(
  "Dense",
  "Full-token",
  "Global 50%",
  "Partition 50%",
  "Global 50%+MLP",
  "Partition 50%+MLP"
)

# Construct plotting data directly from measured results
a <- data.frame(
  variant = d$variant,
  mean = d$energy_frame_J_mean,
  sd = d$energy_frame_J_sd,
  panel = "(a) Energy per frame (J)"
)

b <- data.frame(
  variant = d$variant,
  mean = d$energy_token_uJ_mean,
  sd = d$energy_token_uJ_sd,
  panel = "(b) Normalized energy (\u00B5J/token)"
)

plot_data <- rbind(a, b)

plot_data$panel <- factor(
  plot_data$panel,
  levels = c(
    "(a) Energy per frame (J)",
    "(b) Normalized energy (\u00B5J/token)"
  )
)

plot_data$value_label <- ifelse(
  plot_data$panel == "(a) Energy per frame (J)",
  sprintf("%.2f", plot_data$mean),
  sprintf("%.1f", plot_data$mean)
)

plot_data$label_y <- plot_data$mean +
  plot_data$sd +
  ifelse(
    plot_data$panel == "(a) Energy per frame (J)",
    0.12, 16
  )

palette <- c(
  "dense" = "#999999",
  "global100" = "#555555",
  "global50" = "#E69F00",
  "per_partition50" = "#0072B2",
  "global50_mlp" = "#E69F00",
  "per_partition50_mlp" = "#0072B2"
)

p <- ggplot(
  plot_data,
  aes(x = variant, y = mean, fill = variant)
) +
  geom_col(
    width = 0.68,
    colour = "black",
    linewidth = 0.25
  ) +
  geom_errorbar(
    aes(ymin = mean - sd, ymax = mean + sd),
    width = 0.18,
    linewidth = 0.4
  ) +
  geom_text(
    aes(y = label_y, label = value_label),
    size = 2.8
  ) +
  facet_wrap(
    ~panel,
    scales = "free_y",
    nrow = 1
  ) +
  scale_fill_manual(values = palette) +
  scale_x_discrete(labels = labels) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    x = NULL,
    y = NULL,
    caption = paste(
      "Monitored PMIC rail energy; mean \u00B1 SD (n = 5).",
      "Panel (b): microjoules per retained attention-token instance."
    )
  ) +
  theme_bw(base_size = 9) +
  theme(
    legend.position = "none",
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(
      colour = "grey90",
      linewidth = 0.25
    ),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold"),
    axis.text.x = element_text(
      angle = 45,
      hjust = 1,
      colour = "black",
      size = 7
    ),
    axis.text.y = element_text(colour = "black"),
    panel.spacing = unit(1, "lines"),
    plot.caption = element_text(size = 7, hjust = 0)
  )

dir.create("figures", showWarnings = FALSE)

ggsave(
  "figures/energy_profile.pdf",
  plot = p,
  width = 7.16,
  height = 3.2,
  units = "in"
)

ggsave(
  "figures/energy_profile.png",
  plot = p,
  width = 7.16,
  height = 3.2,
  units = "in",
  dpi = 600
)

cat("Energy figures generated successfully.\n")

