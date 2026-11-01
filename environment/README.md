\# Experimental Environments



This directory contains environment information used to support reproducibility of the Sparse RVT-T experiments.



\## Cognimachina Experimental Environment



`cognimachina\_environment.yml` is a sanitized snapshot of the Conda environment used for the Sparse RVT-T experiments on the Cognimachina compute server.



Key versions include:



| Component | Version |

|---|---|

| Python | 3.9.23 |

| PyTorch | 2.0.1 |

| torchvision | 0.15.2 |

| torchdata | 0.6.1 |

| CUDA | 11.8 |

| PyTorch Lightning | 1.8.6 |

| Hydra | 1.3.2 |

| einops | 0.6.0 |



The machine-specific Conda `prefix` path was removed from the exported environment file before publication.



This file represents the \*\*actual experimental software environment\*\* and therefore contains transitive and incidental packages that may not be strictly required to run Sparse RVT-T.



For a minimal RVT-compatible installation, refer to the root-level:



\- `requirements.txt`

\- `torch-req.txt`

\- installation instructions in `README.md`



\## Raspberry Pi 5 Environment



The Raspberry Pi 5 experiments used a separate CPU environment from the Cognimachina GPU environment.



The verified Raspberry Pi 5 environment information and exact benchmark scripts will be documented separately together with the recovered benchmark implementation.

