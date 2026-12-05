import argparse
import logging
import os

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_FILE_NAME = "mask_embedding.pt"
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def find_unique_key(state_dict: dict, substring: str) -> str:
    matches = [k for k in state_dict if substring in k]
    if len(matches) == 0:
        raise KeyError(f"No key containing '{substring}' found in state dict")
    if len(matches) > 1:
        raise KeyError(f"Multiple keys containing '{substring}' found: {matches}")
    return matches[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Export mask token embedding from a state dict to '{OUTPUT_FILE_NAME}' in a given directory."
    )
    parser.add_argument("-i", "--input_path", type=str, required=True, help="Path to the input state dict file")
    parser.add_argument("-m", "--mask_token_id", type=int, required=True, help="Token ID the mask embedding is assigned to")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help=f"Directory to save '{OUTPUT_FILE_NAME}' in")
    parser.add_argument("-d", "--dtype", type=str, default="bfloat16", choices=list(DTYPES), help="Dtype of the saved embedding")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mask_token_id < 0:
        raise ValueError(f"mask_token_id {args.mask_token_id} must be non-negative")

    logger.info(f"Loading state dict from '{args.input_path}'")
    state_dict = torch.load(args.input_path, map_location="cpu", weights_only=True)

    mask_token_key = find_unique_key(state_dict, "mask_token_embd")
    logger.info(f"Found mask token embedding key: '{mask_token_key}'")

    mask_embedding = state_dict[mask_token_key].detach().clone()
    logger.info(f"Mask token embedding shape: {tuple(mask_embedding.shape)}, dtype: {mask_embedding.dtype}")

    if mask_embedding.dim() > 1:
        if mask_embedding.numel() != mask_embedding.shape[-1]:
            raise ValueError(
                f"Expected a single embedding vector, got shape {tuple(mask_embedding.shape)}"
            )
        mask_embedding = mask_embedding.reshape(-1)
        logger.info(f"Flattened mask token embedding to shape {tuple(mask_embedding.shape)}")

    mask_embedding = mask_embedding.to(DTYPES[args.dtype])

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, OUTPUT_FILE_NAME)

    logger.info(
        f"Saving mask token embedding (mask_token_id: {args.mask_token_id}, dtype: {mask_embedding.dtype}) to '{output_path}'"
    )
    torch.save(
        {
            "mask_token_id": int(args.mask_token_id),
            "embedding": mask_embedding,
        },
        output_path,
    )
    logger.info("Done")


if __name__ == "__main__":
    main()