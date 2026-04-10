"""
SigLIP Captioning Scaffold
==========================

This file exists to make the captioning boundary explicit:
SigLIP is a dual-encoder vision-language model for representation learning
and retrieval, not an image-to-text generator like GIT.

Because of that, there is no honest drop-in "replace GIT with SigLIP"
version of `src/image_captioning.py`. A real SigLIP-based captioning stack
would require pairing a SigLIP vision encoder with a causal text decoder and
rewiring training, generation, and evaluation around that composite model.
"""

from train_script_utils import parse_runtime_args_with_profiler


def main():
    parse_runtime_args_with_profiler("SigLIP captioning scaffold")
    raise NotImplementedError(
        "SigLIP is not a caption generator, so image_captioning.py cannot be "
        "made into a truthful drop-in SigLIP variant. Use SigLIP for retrieval, "
        "or build a separate encoder-decoder captioning architecture."
    )


if __name__ == "__main__":
    main()
