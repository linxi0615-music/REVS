# ==============================================================================
# Regenerate Figure 5.1 (Publication-grade 4-panel validation trajectories)
# Visual improvements:
#   1. "All Features" moved into the legend (zero overlap with plotted curves).
#   2. Clear visual hierarchy for crowded 10-method regression panels:
#      - Proposed REVS variants: bold solid lines + soft +/-1 SE shaded ribbons.
#      - Direct bandit/RF rivals (TVS-BART, TVS-RF, RF): medium dashed lines.
#      - Classical baselines (BART, DART, LASSO, SSLASSO, SIS): thin muted lines.
#   3. Clean zoomed y-axis (coord_cartesian) so curves fill the vertical range
#      instead of being crushed by k=1 outliers.
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2)
  library(grid)
})

curves <- read.csv("results/exp5_real_val_curves.csv",
                   stringsAsFactors = FALSE)
raw_t  <- read.csv("results/exp5_real_raw_test.csv",
                   stringsAsFactors = FALSE)

keep_map <- c(
  "REVS-RF (q=10)"   = "REVS-RF",
  "REVS-BART (q=10)" = "REVS-BART",
  "TVS-RF"           = "TVS-RF",
  "TVS-BART"         = "TVS-BART",
  "RF"               = "RF",
  "BART"             = "BART",
  "DART"             = "DART",
  "LASSO"            = "LASSO",
  "SSLASSO"          = "SSLASSO",
  "SIS"              = "SIS",
  "L1-LR"            = "L1-LR"
)

curves <- curves[curves$Method %in% names(keep_map), ]
curves$Method <- unname(keep_map[curves$Method])

make_panel <- function(ds_name, title_txt, ylab_txt, method_levels,
                       color_map, ltype_map, lsize_map, alpha_map,
                       ribbon_methods, y_lim = NULL, legend_rows = 2) {
  sub <- curves[curves$Dataset == ds_name, ]
  agg_m <- aggregate(Val_Score ~ Method + k, data = sub, FUN = mean)
  agg_s <- aggregate(Val_Score ~ Method + k, data = sub, FUN = function(x) sd(x) / sqrt(length(x)))
  df <- merge(agg_m, agg_s, by = c("Method", "k"), suffixes = c("_mean", "_se"))

  base_val <- mean(raw_t$Val_Best[raw_t$Dataset == ds_name & raw_t$Method == "All_Features"])
  base_label <- sprintf("All Features (%.3f)", base_val)

  all_levels <- c(method_levels, base_label)
  # Add horizontal line data frame so All Features appears cleanly in legend
  df_base <- data.frame(
    Method = factor(base_label, levels = all_levels),
    k = c(1, 30),
    Val_Score_mean = c(base_val, base_val),
    Val_Score_se = c(0, 0)
  )
  df$Method <- factor(df$Method, levels = all_levels)
  df_all <- rbind(df, df_base)

  df_rib <- df[df$Method %in% ribbon_methods, ]
  # Sparse markers on proposed methods only to prevent visual clutter
  mark_k <- c(1, 3, 5, 8, 10, 13, 15, 18, 20, 23, 25, 28, 30)
  df_pts <- df[df$Method %in% ribbon_methods & df$k %in% mark_k, ]

  col_full   <- c(color_map, setNames("#222222", base_label))
  lty_full   <- c(ltype_map, setNames("dashed",  base_label))
  lwd_full   <- c(lsize_map, setNames(0.85,      base_label))
  alpha_full <- c(alpha_map, setNames(0.95,      base_label))

  p <- ggplot() +
    geom_ribbon(
      data = df_rib,
      aes(x = k, ymin = Val_Score_mean - Val_Score_se, ymax = Val_Score_mean + Val_Score_se, fill = Method),
      alpha = 0.14, show.legend = FALSE
    ) +
    geom_line(
      data = df_all,
      aes(x = k, y = Val_Score_mean, color = Method, linetype = Method,
          linewidth = Method, alpha = Method)
    ) +
    geom_point(
      data = df_pts,
      aes(x = k, y = Val_Score_mean, color = Method),
      size = 1.7, show.legend = FALSE
    ) +
    scale_x_continuous(breaks = seq(0, 30, by = 5), expand = expansion(mult = c(0.02, 0.02))) +
    scale_color_manual(values = col_full, breaks = all_levels) +
    scale_fill_manual(values = col_full) +
    scale_linetype_manual(values = lty_full, breaks = all_levels) +
    scale_linewidth_manual(values = lwd_full, breaks = all_levels) +
    scale_alpha_manual(values = alpha_full, breaks = all_levels) +
    labs(title = title_txt, x = "Number of Selected Features (k)", y = ylab_txt,
         color = NULL, linetype = NULL, linewidth = NULL, alpha = NULL) +
    theme_bw(base_size = 10) +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 11),
      axis.title = element_text(face = "bold", size = 9.5),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey92", linewidth = 0.35),
      legend.position = "bottom",
      legend.key.width = unit(0.65, "cm"),
      legend.key.height = unit(0.32, "cm"),
      legend.text = element_text(size = 7.6),
      legend.margin = margin(t = 1, r = 0, b = 0, l = 0),
      legend.box.spacing = unit(0.18, "cm")
    ) +
    guides(
      color = guide_legend(nrow = legend_rows, byrow = TRUE),
      linetype = guide_legend(nrow = legend_rows, byrow = TRUE),
      linewidth = guide_legend(nrow = legend_rows, byrow = TRUE),
      alpha = guide_legend(nrow = legend_rows, byrow = TRUE)
    )

  if (!is.null(y_lim)) {
    p <- p + coord_cartesian(ylim = y_lim)
  }
  p
}

# Regression styling: strong hierarchy (REVS solid bold -> TVS/RF dashed -> others thin muted)
reg_methods <- c("REVS-BART", "REVS-RF", "TVS-BART", "TVS-RF", "RF",
                 "BART", "DART", "LASSO", "SSLASSO", "SIS")
reg_colors <- c(
  "REVS-BART" = "#D62728",
  "REVS-RF"   = "#1F77B4",
  "TVS-BART"  = "#FF7F0E",
  "TVS-RF"    = "#7B4F9D",
  "RF"        = "#2CA02C",
  "BART"      = "#8C564B",
  "DART"      = "#C57CAC",
  "LASSO"     = "#7F7F7F",
  "SSLASSO"   = "#17BECF",
  "SIS"       = "#B5B53A"
)
reg_ltypes <- c(
  "REVS-BART" = "solid",
  "REVS-RF"   = "solid",
  "TVS-BART"  = "longdash",
  "TVS-RF"    = "longdash",
  "RF"        = "dotdash",
  "BART"      = "dotted",
  "DART"      = "dotted",
  "LASSO"     = "twodash",
  "SSLASSO"   = "twodash",
  "SIS"       = "dotted"
)
reg_lsizes <- c(
  "REVS-BART" = 1.15,
  "REVS-RF"   = 1.15,
  "TVS-BART"  = 0.78,
  "TVS-RF"    = 0.78,
  "RF"        = 0.78,
  "BART"      = 0.55,
  "DART"      = 0.55,
  "LASSO"     = 0.55,
  "SSLASSO"   = 0.55,
  "SIS"       = 0.55
)
reg_alphas <- c(
  "REVS-BART" = 1.00,
  "REVS-RF"   = 1.00,
  "TVS-BART"  = 0.85,
  "TVS-RF"    = 0.85,
  "RF"        = 0.85,
  "BART"      = 0.55,
  "DART"      = 0.55,
  "LASSO"     = 0.55,
  "SSLASSO"   = 0.55,
  "SIS"       = 0.55
)

# Classification styling (only 4 methods -> all crisp & clearly differentiated)
cls_methods <- c("REVS-RF", "TVS-RF", "RF", "L1-LR")
cls_colors <- c(
  "REVS-RF" = "#1F77B4",
  "TVS-RF"  = "#7B4F9D",
  "RF"      = "#2CA02C",
  "L1-LR"   = "#D62728"
)
cls_ltypes <- c(
  "REVS-RF" = "solid",
  "TVS-RF"  = "longdash",
  "RF"      = "dotdash",
  "L1-LR"   = "dotted"
)
cls_lsizes <- c("REVS-RF" = 1.15, "TVS-RF" = 0.85, "RF" = 0.85, "L1-LR" = 0.85)
cls_alphas <- c("REVS-RF" = 1.00, "TVS-RF" = 0.90, "RF" = 0.90, "L1-LR" = 0.90)

p1 <- make_panel("Communities_Crime", "Communities and Crime (Regression)",
                 expression(bold("Validation Adjusted " * R^2)),
                 reg_methods, reg_colors, reg_ltypes, reg_lsizes, reg_alphas,
                 ribbon_methods = c("REVS-BART", "REVS-RF"),
                 y_lim = c(0.35, 0.56), legend_rows = 3)

p2 <- make_panel("Student_Reg", "Student Performance (Regression)",
                 expression(bold("Validation Adjusted " * R^2)),
                 reg_methods, reg_colors, reg_ltypes, reg_lsizes, reg_alphas,
                 ribbon_methods = c("REVS-BART", "REVS-RF"),
                 y_lim = c(0.755, 0.852), legend_rows = 3)

p3 <- make_panel("Wiki4He", "Wiki4He (Binary Classification)",
                 "Validation Accuracy",
                 cls_methods, cls_colors, cls_ltypes, cls_lsizes, cls_alphas,
                 ribbon_methods = c("REVS-RF"),
                 y_lim = c(0.71, 0.768), legend_rows = 2)

p4 <- make_panel("Student_5Class", "Student Performance (5-Class)",
                 "Validation Accuracy",
                 cls_methods, cls_colors, cls_ltypes, cls_lsizes, cls_alphas,
                 ribbon_methods = c("REVS-RF"),
                 y_lim = c(0.70, 0.785), legend_rows = 2)

targets <- c("results/combined_plot.pdf")

for (out_pdf in targets) {
  dir.create(dirname(out_pdf), showWarnings = FALSE, recursive = TRUE)
  pdf(out_pdf, width = 12.2, height = 9.6)
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(
    nrow = 3, ncol = 3,
    heights = unit(c(1.04, 0.85, 0.96), c("null", "cm", "null")),
    widths  = unit(c(1, 0.30, 1), c("null", "cm", "null"))
  )))
  print(p1, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
  print(p2, vp = viewport(layout.pos.row = 1, layout.pos.col = 3))
  print(p3, vp = viewport(layout.pos.row = 3, layout.pos.col = 1))
  print(p4, vp = viewport(layout.pos.row = 3, layout.pos.col = 3))
  dev.off()
}
cat("Saved polished Figure 5.1 to all 3 target locations!\n")
