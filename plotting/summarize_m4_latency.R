# ============================================================
# Sparse-RVT-T: M4 latency statistical summary
#
# Input:
#   results/m4_latency_trials.csv
#
# Output:
#   results/m4_latency_summary.csv
#
# Run from repository root:
#   Rscript plotting/summarize_m4_latency.R
# ============================================================


# ------------------------------------------------------------
# Load trial-level results
# ------------------------------------------------------------

data <- read.csv(
  "results/m4_latency_trials.csv",
  stringsAsFactors = FALSE
)


# ------------------------------------------------------------
# Basic validation
# ------------------------------------------------------------

required_columns <- c(
  "configuration",
  "retention",
  "stages",
  "sparse_attention",
  "sparse_mlp",
  "trial",
  "median_ms",
  "mean_ms",
  "sd_ms",
  "p95_ms",
  "fps"
)

missing_columns <- setdiff(
  required_columns,
  names(data)
)

if (length(missing_columns) > 0) {
  stop(
    paste(
      "Missing required columns:",
      paste(missing_columns, collapse = ", ")
    )
  )
}

if (nrow(data) == 0) {
  stop("No latency trials found.")
}


# ------------------------------------------------------------
# Trial-level aggregate statistics
#
# Primary latency statistic:
#   median of the five trial medians
#
# Stability statistic:
#   mean +/- SD of the five trial medians
#
# This avoids treating all individual timed frames from
# different trials as if they were one independent sample.
# ------------------------------------------------------------

median_of_trial_medians <- median(data$median_ms)

mean_of_trial_medians <- mean(data$median_ms)

sd_of_trial_medians <- sd(data$median_ms)

min_trial_median <- min(data$median_ms)

max_trial_median <- max(data$median_ms)


# ------------------------------------------------------------
# Additional descriptive statistics
# ------------------------------------------------------------

mean_of_trial_means <- mean(data$mean_ms)

mean_trial_p95 <- mean(data$p95_ms)

median_trial_p95 <- median(data$p95_ms)

mean_fps <- mean(data$fps)

sd_fps <- sd(data$fps)


# ------------------------------------------------------------
# Construct one-row summary
# ------------------------------------------------------------

summary_data <- data.frame(
  configuration = data$configuration[1],
  retention = data$retention[1],
  stages = data$stages[1],
  sparse_attention = data$sparse_attention[1],
  sparse_mlp = data$sparse_mlp[1],
  n_trials = nrow(data),

  median_of_trial_medians_ms =
    median_of_trial_medians,

  mean_trial_median_ms =
    mean_of_trial_medians,

  sd_trial_median_ms =
    sd_of_trial_medians,

  min_trial_median_ms =
    min_trial_median,

  max_trial_median_ms =
    max_trial_median,

  mean_trial_mean_ms =
    mean_of_trial_means,

  median_trial_p95_ms =
    median_trial_p95,

  mean_trial_p95_ms =
    mean_trial_p95,

  mean_fps =
    mean_fps,

  sd_fps =
    sd_fps
)


# ------------------------------------------------------------
# Round only for exported presentation values.
#
# Raw trial CSV remains unchanged.
# ------------------------------------------------------------

numeric_columns <- sapply(
  summary_data,
  is.numeric
)

summary_data[numeric_columns] <- lapply(
  summary_data[numeric_columns],
  function(x) round(x, 3)
)


# ------------------------------------------------------------
# Save summary
# ------------------------------------------------------------

write.csv(
  summary_data,
  "results/m4_latency_summary.csv",
  row.names = FALSE
)


# ------------------------------------------------------------
# Console report
# ------------------------------------------------------------

cat("\n")
cat("Sparse-RVT-T M4 latency summary\n")
cat("========================================\n")

cat(
  "Configuration:",
  data$configuration[1],
  "\n"
)

cat(
  "Retention:",
  sprintf("%.0f%%", 100 * data$retention[1]),
  "\n"
)

cat(
  "Trials:",
  nrow(data),
  "\n\n"
)

cat(
  sprintf(
    "Median of trial medians : %.3f ms\n",
    median_of_trial_medians
  )
)

cat(
  sprintf(
    "Trial-median mean +/- SD: %.3f +/- %.3f ms\n",
    mean_of_trial_medians,
    sd_of_trial_medians
  )
)

cat(
  sprintf(
    "Trial-median range      : %.3f--%.3f ms\n",
    min_trial_median,
    max_trial_median
  )
)

cat(
  sprintf(
    "Mean trial P95          : %.3f ms\n",
    mean_trial_p95
  )
)

cat(
  sprintf(
    "Mean throughput         : %.3f +/- %.3f FPS\n",
    mean_fps,
    sd_fps
  )
)

cat("\n")
cat(
  "Created results/m4_latency_summary.csv\n"
)
