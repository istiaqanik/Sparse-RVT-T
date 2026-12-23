# Figure 2(b). From repository root: Rscript scripts/component_breakdown.R
# Optional arguments: CSV file and output directory.
library(ggplot2)
library(grid)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 2L) stop("Usage: Rscript component_breakdown.R [input.csv] [output_dir]")
input <- if (length(args)) args[1] else "results/component_profile.csv"
out <- if (length(args) >= 2L) args[2] else "figures"
raw <- read.csv(input, stringsAsFactors = FALSE, strip.white = TRUE)
variants <- c("dense", "global100", "global50", "per_partition50",
              "global50_mlp", "per_partition50_mlp")
fields <- c("attention_ms", "mlp_core_ms", "downsample_ms", "recurrent_ms",
            "fpn_ms", "yolox_head_ms", "other_ms")
required <- c("variant", fields, "total_ms")
missing_cols <- setdiff(required, names(raw))
if (length(missing_cols)) stop("Missing columns: ", paste(missing_cols, collapse = ", "))
if (nrow(raw) != length(variants) || !setequal(raw$variant, variants))
  stop("Expected exactly one row for each of the six variants.")
raw <- raw[match(variants, raw$variant), ]
x <- as.matrix(raw[, fields])
total <- raw$total_ms
if (!is.numeric(x) || !is.numeric(total) || any(!is.finite(c(x,total))) ||
    any(x < 0) || any(total <= 0)) stop("Invalid timing in CSV.")
bad <- abs(rowSums(x) - total) > 0.001
if (any(bad)) stop("Component mismatch for ", paste(variants[bad], collapse=", "))
print(data.frame(variant=variants, component_sum_ms=rowSums(x), total_ms=total),
      row.names=FALSE)
if (!dir.exists(out) && !dir.create(out, recursive=TRUE)) stop("Cannot create ",out)
axis_max <- max(835, max(total)*1.15)
config <- c("Dense","Global 100%","Global 50%","Per-partition 50%","Global + sMLP","Per-partition + sMLP")
# Combine downsampling with recurrence and FPN with the detection head.
z <- cbind(x[,1:2],x[,3]+x[,4],x[,5]+x[,6],x[,7])
keys <- c("Attention","MLP core","Downsample + LSTM","FPN + Head","Other")
d <- do.call(rbind,lapply(1:6,function(i){
  e <- c(0,cumsum(z[i,]))
  data.frame(y=7-i,lo=head(e,-1),hi=tail(e,-1),v=z[i,],key=factor(keys,levels=keys))
}))
p <- ggplot() +
 geom_vline(xintercept=seq(0,800,200),colour="#DCE2E8",linewidth=.35) +
 geom_hline(yintercept=c(4.5,2.5),colour="#BFC7D0",linewidth=.35,linetype="dashed") +
 geom_rect(data=d,aes(xmin=lo,xmax=hi,ymin=y-.32,ymax=y+.32,fill=key),colour="white",linewidth=.22) +
 geom_text(data=subset(d,key %in% keys[1:2]),aes(x=(lo+hi)/2,y=y,label=sprintf("%.0f",v)),colour="white",fontface="bold",size=3.25,family="sans") +
 geom_text(data=data.frame(y=6:1,total=total),aes(x=total+11,y=y,label=sprintf("%.1f",total)),hjust=0,colour="#202D3A",fontface="bold",size=3.35,family="sans") +
 scale_fill_manual(values=c("#295F98","#148477","#E9B44C","#9BBAD0","#78658C"),breaks=keys,name=NULL) +
 scale_x_continuous(limits=c(0,axis_max),breaks=seq(0,axis_max,200),expand=c(0,0)) +
 scale_y_continuous(breaks=1:6,labels=rev(config),limits=c(.45,6.55),expand=c(0,0)) +
 labs(x="Mean inference time per frame (ms)",y=NULL) +
 guides(fill=guide_legend(nrow=2,byrow=TRUE,override.aes=list(colour=NA))) +
 theme_minimal(base_size=11,base_family="sans") +
 theme(panel.grid=element_blank(),panel.background=element_rect(fill="white",colour=NA),
 plot.background=element_rect(fill="white",colour=NA),axis.line.x=element_line(colour="#344050",linewidth=.45),
 axis.ticks.x=element_line(colour="#344050",linewidth=.4),axis.ticks.length=unit(3,"pt"),
 axis.text.x=element_text(size=10,colour="#263442",margin=margin(t=5)),
 axis.text.y=element_text(size=9.5,face="bold",colour="#263442",margin=margin(r=7)),
 axis.title.x=element_text(size=11,face="bold",colour="#202D3A",margin=margin(t=8)),
 legend.position="top",legend.justification="center",legend.direction="horizontal",
 legend.text=element_text(size=9.5,colour="#263442"),legend.key.width=unit(13,"pt"),
 legend.key.height=unit(10,"pt"),legend.spacing.x=unit(5,"pt"),legend.box.spacing=unit(6,"pt"),
 legend.margin=margin(0,0,3,0),plot.margin=margin(7,8,7,9))
ggsave(file.path(out,"component_breakdown_final.pdf"),p,device=cairo_pdf,width=6.4,height=4.91,bg="white")
ggsave(file.path(out,"component_breakdown_final.png"),p,width=6.4,height=4.91,dpi=600,bg="white")
message("Figure 2(b) exported to ",normalizePath(out))
