#!/bin/bash
# Download the NYUv2 labelled set (3.0 GB) and the Marigold weights (4.5 GB). Downloads resume.
#   docker/fetch_data.sh <data>
#
# The scripts of the repository take the VAE, text encoder and scheduler from
# "stabilityai/stable-diffusion-2", which is no longer publicly available on Hugging Face. The Marigold repository
# holds the same files. The text encoder, used only for the empty prompt, is taken in half precision.
set -euo pipefail
data=${1:?usage: fetch_data.sh <data>}
nyu=https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
hub=https://huggingface.co/prs-eth/marigold-depth-v1-0/resolve/f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c

get() {
    mkdir -p "$(dirname "$2")"
    [ -e "$2" ] && return
    # the NYU server sometimes resets the connection: resume, at most 20 times
    for _ in $(seq 20); do
        code=0
        curl -fL -C - -o "$2.part" "$1" || code=$?
        if [ "$code" = 0 ]; then
            mv "$2.part" "$2"
            return
        fi
        # 22: the server answered with an HTTP error, asking again does not help
        [ "$code" = 22 ] && break
        sleep 10
    done
    echo "could not download $1" >&2
    return 1
}

for f in LICENSE.txt model_index.json scheduler/scheduler_config.json \
    tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json \
    text_encoder/config.json unet/config.json vae/config.json \
    vae/diffusion_pytorch_model.safetensors unet/diffusion_pytorch_model.safetensors; do
    get "$hub/$f" "$data/models/marigold-depth-v1-0/$f"
done
get "$hub/text_encoder/model.fp16.safetensors" "$data/models/marigold-depth-v1-0/text_encoder/model.safetensors"
get "$nyu" "$data/datasets/nyu-v2/nyu_depth_v2_labeled.mat"
