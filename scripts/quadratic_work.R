# Figure 2(a). From the repository root: Rscript scripts/quadratic_work.R
# Optional arguments: input CSV path and output directory.
library(ggplot2)
library(grid)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 2L) stop("Usage: Rscript quadratic_work.R [input.csv] [output_dir]")
input <- if (length(args)) args[1] else "results/partition_statistics.csv"
out <- if (length(args) >= 2L) args[2] else "figures"
if (!file.exists(input)) stop("Missing CSV: ", input)
raw <- read.csv(input, stringsAsFactors = FALSE, strip.white = TRUE)
required <- c("stage", "partition", "retention", "global_padded_vs_dense_percent",
              "partition_padded_vs_dense_percent")
missing_cols <- setdiff(required, names(raw))
if (length(missing_cols)) stop("Missing columns: ", paste(missing_cols, collapse = ", "))

modules <- paste0(rep(paste0("S", 1:4), each = 2), "-", rep(c("W", "G"), 4))
labels <- paste0(raw$stage, "-", unname(c(window="W", grid="G")[raw$partition]))
if (length(labels) != 8L || !setequal(labels, modules))
  stop("Expected one window and one grid entry for each stage S1-S4.")
if (!is.numeric(raw$retention) || anyNA(raw$retention) || any(raw$retention != 0.5))
  stop("Figure 2(a) expects 50% retention.")

# Use the measured per-frame averages directly. Squaring mean Kmax
# would discard frame-to-frame variability.
df <- data.frame(
  Module = factor(labels, levels = rev(modules)),
  Global = raw$global_padded_vs_dense_percent,
  PerPartition = raw$partition_padded_vs_dense_percent
)
for (v in list(df$Global, df$PerPartition)) {
  if (!is.numeric(v) || any(!is.finite(v)) || any(v < 25 | v > 100))
    stop("Expected percentages between 25 and 100.")
}
if (any(df$PerPartition != 25)) stop("Check the balanced 50% retention results.")
df$GlobalLabel <- ifelse(df$Global > df$PerPartition, sprintf("%.1f%%", df$Global), "")
if (!dir.exists(out) && !dir.create(out, recursive = TRUE)) stop("Cannot create ", out)

global_colour <- "#B54A4A"

partition_colour <- "#3678A8"

connector_colour <- "#B8C0CA"

axis_colour <- "#333333"

# ============================================================
# Figure
# ============================================================

p <- ggplot(
  df,
  aes(
    y = Module
  )
) +

  # ----------------------------------------------------------
  # Connector
  #
  # The gap includes both the padding change and token redistribution.
  # ----------------------------------------------------------

  geom_segment(

    aes(
      x = PerPartition,
      xend = Global,
      yend = Module
    ),

    colour = connector_colour,

    linewidth = 0.9,

    lineend = "round"
  ) +

  # ----------------------------------------------------------
  # Balanced per-partition Top-K
  #
  # Kp = 40 for N = 80 at 50% retention.
  # ----------------------------------------------------------

  geom_point(

    aes(
      x = PerPartition,
      colour = "Per-partition Top-K",
      shape = "Per-partition Top-K"
    ),

    size = 3.2,

    stroke = 0.9
  ) +

  # ----------------------------------------------------------
  # Global Top-K
  # ----------------------------------------------------------

  geom_point(

    aes(
      x = Global,
      colour = "Global Top-K",
      shape = "Global Top-K"
    ),

    size = 3.2,

    stroke = 0.9
  ) +

  # ----------------------------------------------------------
  # Global Top-K numerical labels
  # ----------------------------------------------------------

  geom_text(

    aes(
      x = Global,
      label = GlobalLabel
    ),

    nudge_x = 2.0,

    hjust = 0,

    size = 3.0,

    fontface = "bold",

    colour = global_colour
  ) +

  # ----------------------------------------------------------
  # Balanced quadratic-work reference
  #
  # For 50% retention:
  #
  # K / N = 40 / 80 = 0.5
  #
  # Pairwise attention:
  #
  # (K/N)^2 = 0.25
  #
  # Therefore the ideal balanced padded workload is
  # 25% of dense.
  # ----------------------------------------------------------

  geom_vline(

    xintercept = 25,

    linetype = "dashed",

    colour = partition_colour,

    linewidth = 0.55
  ) +

  # ==========================================================
  # Colours
  # ==========================================================

  scale_colour_manual(

    values = c(

      "Global Top-K" =
        global_colour,

      "Per-partition Top-K" =
        partition_colour
    )
  ) +

  # ==========================================================
  # Shapes
  #
  # Circle   = Global Top-K
  # Triangle = Per-partition Top-K
  # ==========================================================

  scale_shape_manual(

    values = c(

      "Global Top-K" = 16,

      "Per-partition Top-K" = 17
    )
  ) +

  # ==========================================================
  # X axis
  #
  # Extra right-side space is intentionally included so the
  # 100.0% label cannot be clipped.
  # ==========================================================

  scale_x_continuous(

    limits = c(
      18,
      112
    ),

    breaks = c(
      25,
      50,
      75,
      100
    ),

    labels = c(
      "25%",
      "50%",
      "75%",
      "100%"
    ),

    expand = expansion(
      mult = c(
        0,
        0
      )
    )
  ) +

  # ==========================================================
  # Axis labels
  # ==========================================================

  labs(

    x =
      "Padded quadratic attention work (% of dense)",

    y = NULL,

    colour = NULL,

    shape = NULL
  ) +

  # ==========================================================
  # Legend
  # ==========================================================

  guides(

    colour = guide_legend(

      override.aes = list(
        size = 3.2
      )
    )
  ) +

  # ==========================================================
  # Theme
  # ==========================================================

  theme_classic(
    base_size = 10
  ) +

  theme(

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    legend.position =
      "top",

    legend.justification =
      "center",

    legend.direction =
      "horizontal",

    legend.text =
      element_text(
        size = 9
      ),

    legend.key.width =
      unit(
        1.0,
        "lines"
      ),

    legend.spacing.x =
      unit(
        0.12,
        "cm"
      ),

    # --------------------------------------------------------
    # X-axis title
    # --------------------------------------------------------

    axis.title.x =
      element_text(

        size = 10,

        face = "bold",

        colour = axis_colour,

        margin = margin(
          t = 8
        )
      ),

    # --------------------------------------------------------
    # X-axis tick labels
    # --------------------------------------------------------

    axis.text.x =
      element_text(

        size = 9,

        colour = axis_colour
      ),

    # --------------------------------------------------------
    # Y-axis module labels
    # --------------------------------------------------------

    axis.text.y =
      element_text(

        size = 9.5,

        face = "bold",

        colour = "#222222",

        margin = margin(
          r = 5
        )
      ),

    # --------------------------------------------------------
    # Axis lines
    # --------------------------------------------------------

    axis.line.x =
      element_line(

        colour = "#444444",

        linewidth = 0.4
      ),

    axis.line.y =
      element_blank(),

    # --------------------------------------------------------
    # Axis ticks
    # --------------------------------------------------------

    axis.ticks.x =
      element_line(

        colour = "#555555",

        linewidth = 0.35
      ),

    axis.ticks.y =
      element_blank(),

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    panel.grid =
      element_blank(),

    # --------------------------------------------------------
    # Figure margins
    #
    # Large right margin protects the 100.0% label.
    # --------------------------------------------------------

    plot.margin =
      margin(

        t = 8,

        r = 32,

        b = 8,

        l = 8
      )
  )

# ============================================================
# EXPORT 1
#
# Vector PDF for LaTeX / IEEE paper
#
# We deliberately export at a comfortable physical size.
# LaTeX will scale the vector figure to \columnwidth.
# ============================================================

ggsave(

  filename =
    file.path(out, "quadratic_work_final.pdf"),

  plot = p,

  width = 6.9,

  height = 5.3,

  units = "in",

  device = cairo_pdf
)

# ============================================================
# EXPORT 2
#
# High-resolution PNG
# ============================================================

ggsave(

  filename =
    file.path(out, "quadratic_work_final.png"),

  plot = p,

  width = 6.9,

  height = 5.3,

  units = "in",

  dpi = 600
)

# ============================================================
# EXPORT 3
#
# Screen preview
# ============================================================

ggsave(

  filename =
    file.path(out, "quadratic_work_preview.png"),

  plot = p,

  width = 6.9,

  height = 5.3,

  units = "in",

  dpi = 300
)

# ============================================================

message("Figure 2(a) exported to ", normalizePath(out))
