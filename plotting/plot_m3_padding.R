# ============================================================
# Sparse-RVT-T: M3 partition-padding analysis
#
# Input:
#   results/m3_kstats.csv
#
# Output:
#   figures/m3_padding_utilization.pdf
#
# Run from the repository root:
#   Rscript plotting/plot_m3_padding.R
# ============================================================


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

data <- read.csv(
  "results/m3_kstats.csv",
  stringsAsFactors = FALSE
)


# ------------------------------------------------------------
# Ordering
# ------------------------------------------------------------

data$stage <- factor(
  data$stage,
  levels = c("S1", "S2", "S3", "S4")
)

data$partition <- factor(
  data$partition,
  levels = c("window", "grid")
)

data <- data[
  order(
    data$stage,
    data$partition
  ),
]


# ------------------------------------------------------------
# Output directory
# ------------------------------------------------------------

dir.create(
  "figures",
  showWarnings = FALSE,
  recursive = TRUE
)


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

labels <- paste0(
  data$stage,
  "\n",
  ifelse(
    data$partition == "window",
    "W",
    "G"
  )
)


# ------------------------------------------------------------
# PDF device
#
# Compact single-column figure for IEEE-style layouts.
# Width ~3.45 inches corresponds approximately to one column.
# ------------------------------------------------------------

pdf(
  "figures/m3_padding_utilization.pdf",
  width = 3.45,
  height = 2.45,
  family = "Helvetica",
  useDingbats = FALSE
)


# ------------------------------------------------------------
# Margins
# ------------------------------------------------------------

par(
  mar = c(3.4, 3.5, 0.6, 3.4),
  mgp = c(2.0, 0.6, 0),
  tcl = -0.25,
  las = 1,
  cex.axis = 0.78,
  cex.lab = 0.82
)


# ------------------------------------------------------------
# Kmean and Kmax
# ------------------------------------------------------------

x <- seq_len(
  nrow(data)
)

ylim_left <- c(
  0,
  max(data$Kmax_mean) * 1.08
)


plot(
  x,
  data$Kmax_mean,
  type = "b",
  pch = 16,
  lty = 1,
  lwd = 1.2,
  cex = 0.7,
  xaxt = "n",
  xlab = "",
  ylab = "Selected / padded tokens",
  ylim = ylim_left
)

lines(
  x,
  data$Kmean_mean,
  type = "b",
  pch = 1,
  lty = 2,
  lwd = 1.2,
  cex = 0.7
)


# ------------------------------------------------------------
# X axis
# ------------------------------------------------------------

axis(
  1,
  at = x,
  labels = labels,
  tick = FALSE,
  line = -0.2,
  cex.axis = 0.72
)

mtext(
  "Stage / partition",
  side = 1,
  line = 2.2,
  cex = 0.82
)


# ------------------------------------------------------------
# Logical 50% retention reference
#
# N = 80, therefore 50% logical retention corresponds to
# Kmean = 40 selected tokens.
# ------------------------------------------------------------

abline(
  h = 40,
  lty = 3,
  lwd = 0.8
)


# ------------------------------------------------------------
# Padding utilization on secondary axis
# ------------------------------------------------------------

par(
  new = TRUE
)

plot(
  x,
  data$padding_util_percent,
  type = "b",
  pch = 17,
  lty = 3,
  lwd = 1.0,
  cex = 0.65,
  axes = FALSE,
  xlab = "",
  ylab = "",
  ylim = c(0, 105)
)

axis(
  4,
  at = seq(
    0,
    100,
    by = 25
  ),
  cex.axis = 0.72
)

mtext(
  "Padding utilization (%)",
  side = 4,
  line = 2.0,
  cex = 0.82
)


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

legend(
  "topright",
  legend = c(
    expression(K[max]),
    expression(K[mean]),
    "Utilization"
  ),
  pch = c(
    16,
    1,
    17
  ),
  lty = c(
    1,
    2,
    3
  ),
  lwd = c(
    1.2,
    1.2,
    1.0
  ),
  cex = 0.67,
  bty = "n",
  inset = c(
    0.01,
    0.01
  )
)


# ------------------------------------------------------------
# Close PDF
# ------------------------------------------------------------

dev.off()


# ------------------------------------------------------------
# Console summary
# ------------------------------------------------------------

cat(
  "Created figures/m3_padding_utilization.pdf\n"
)

cat(
  "Input rows:",
  nrow(data),
  "\n"
)

cat(
  "Mean logical K:",
  mean(data$Kmean_mean),
  "\n"
)

cat(
  "Minimum padding utilization:",
  min(data$padding_util_percent),
  "%\n"
)

cat(
  "Maximum padding utilization:",
  max(data$padding_util_percent),
  "%\n"
)
