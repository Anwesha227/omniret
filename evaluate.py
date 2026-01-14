import argparse
import json
import os
import pickle
import random
import time
import yaml
import warnings
import logging

from .distributed import (
    init_distributed,
    cleanup_distributed,
    is_main_process,
    get_rank,
    barrier,
    print_main,
    print_rank,
)
from .model import OmniEmbedModel, ModelConfig
from .data import encode_dataset
from .metrics import evaluate_retrieval

# VLM2Vec imports 
from src.data.eval_dataset.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset
from src.arguments import ModelArguments, DataArguments

# Suppress audio warnings
class AudioWarningFilter(logging.Filter):
    def filter(self, record):
        return "System prompt modified" not in record.getMessage()

logging.getLogger().addFilter(AudioWarningFilter())

def evaluate_single_dataset(
    model: OmniEmbedModel,
    dataset_name: str,
    task_config: dict,
    output_dir: str,
    batch_size: int = 1,
    num_workers: int = 4,
    data_basedir: str = None,
    skip_existing: bool = False,
) -> dict:
    """
    Evaluate a single dataset.
    
    Args:
        model: OmniEmbedModel instance
        dataset_name: Name of the dataset
        task_config: Dataset configuration dict
        output_dir: Directory to save results
        batch_size: Batch size per GPU
        num_workers: DataLoader workers
        data_basedir: Base path for data directories
        skip_existing: Skip if results already exist
    
    Returns:
        scores: Dict of metric -> value
    """
    print_main(f"\n{'='*60}")
    print_main(f"Dataset: {dataset_name}")
    print_main(f"{'='*60}")
    
    # Output paths
    paths = {
        "query_embeds": os.path.join(output_dir, f"{dataset_name}_qry.pkl"),
        "cand_embeds": os.path.join(output_dir, f"{dataset_name}_cand.pkl"),
        "query_info": os.path.join(output_dir, f"{dataset_name}_info.json"),
        "scores": os.path.join(output_dir, f"{dataset_name}_scores.json"),
        "predictions": os.path.join(output_dir, f"{dataset_name}_predictions.jsonl"),
    }
    
    # Check cache (all ranks check, ensures consistency)
    barrier()  # Ensure all ranks see the same file state
    if skip_existing and os.path.exists(paths["scores"]):
        if is_main_process():
            with open(paths["scores"]) as f:
                scores = json.load(f)
            print_main(f"Skipping (cached): {dataset_name}")
            for metric, value in scores.items():
                print_main(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")
            return scores
        return {}
    
    # Prepare data paths
    config = task_config.copy()
    if data_basedir:
        for key in ["image_root", "video_root", "frame_root", "data_path"]:
            if key in config and config[key]:
                config[key] = os.path.join(data_basedir, config[key])
    
    # Create VLM2Vec arguments
    model_args = ModelArguments(
        model_name="nvidia/omni-embed-nemotron-3b",
        model_backbone="omni_embed",
    )
    data_args = DataArguments(image_resolution="high")
    
    # Load dataset
    print_main("Loading dataset...")
    qry_dataset, corpus = AutoEvalPairDataset.instantiate(
        model_args=model_args,
        data_args=data_args,
        **config
    )
    cand_dataset = generate_cand_dataset(qry_dataset, corpus)
    print_main(f"  Queries: {len(qry_dataset)}, Candidates: {len(cand_dataset)}")
    
    barrier()
    
    # Encode queries
    need_query = not os.path.exists(paths["query_embeds"]) or not os.path.exists(paths["query_info"])
    
    if need_query:
        print_main("Encoding queries...")
        query_embeds, query_infos = encode_dataset(
            model=model,
            dataset=qry_dataset,
            encode_side="qry",
            batch_size=batch_size,
            num_workers=num_workers,
            desc=f"Queries ({dataset_name})",
        )
        
        if is_main_process():
            with open(paths["query_embeds"], "wb") as f:
                pickle.dump(query_embeds, f)
            with open(paths["query_info"], "w") as f:
                json.dump(query_infos, f)
            print_main(f"  Saved: {paths['query_embeds']}")
        
        barrier()
    else:
        print_main(f"Loading cached queries: {paths['query_embeds']}")
        with open(paths["query_embeds"], "rb") as f:
            query_embeds = pickle.load(f)
        with open(paths["query_info"]) as f:
            query_infos = json.load(f)
    
    # Encode candidates
    need_cand = not os.path.exists(paths["cand_embeds"])
    
    if need_cand:
        print_main("Encoding candidates...")
        cand_embeds, cand_infos = encode_dataset(
            model=model,
            dataset=cand_dataset,
            encode_side="cand",
            batch_size=batch_size,
            num_workers=num_workers,
            desc=f"Candidates ({dataset_name})",
        )
        cand_names = [info["cand_name"] for info in cand_infos]
        
        if is_main_process():
            # Save as dict for easy lookup
            cand_dict = {name: emb for name, emb in zip(cand_names, cand_embeds)}
            with open(paths["cand_embeds"], "wb") as f:
                pickle.dump(cand_dict, f)
            print_main(f"  Saved: {paths['cand_embeds']}")
        
        barrier()
    else:
        print_main(f"Loading cached candidates: {paths['cand_embeds']}")
        with open(paths["cand_embeds"], "rb") as f:
            cand_dict = pickle.load(f)
        cand_names = list(cand_dict.keys())
        cand_embeds = __import__("numpy").stack([cand_dict[n] for n in cand_names])
    
    # Compute metrics (rank 0 only)
    scores = {}
    if is_main_process():
        eval_type = config.get("eval_type", "local")
        print_main(f"Computing metrics (eval_type={eval_type})...")
        
        scores, predictions = evaluate_retrieval(
            query_embeds=query_embeds,
            cand_embeds=cand_embeds,
            cand_names=cand_names,
            query_infos=query_infos,
            eval_type=eval_type,
        )
        
        # Save results
        with open(paths["scores"], "w") as f:
            json.dump(scores, f, indent=2)
        
        with open(paths["predictions"], "w") as f:
            for pred in predictions:
                # Truncate predictions list for storage
                pred_out = {**pred, "predictions": pred["predictions"][:100]}
                f.write(json.dumps(pred_out) + "\n")
        
        # Print results
        print_main(f"\nResults for {dataset_name}:")
        for k, v in scores.items():
            if isinstance(v, float):
                print_main(f"  {k}: {v:.4f}")
            else:
                print_main(f"  {k}: {v}")
    
    barrier()
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Omni-Embed on MMEB-V2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Required arguments
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory for output files")
    
    # Data arguments
    parser.add_argument("--data_basedir", type=str, default=None,
                        help="Base directory for data paths")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Specific datasets to evaluate (default: all)")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, 
                        default="nvidia/omni-embed-nemotron-3b",
                        help="HuggingFace model name")
    parser.add_argument("--max_pixels", type=int, default=256*28*28,
                        help="Maximum image pixels")
    parser.add_argument("--min_pixels", type=int, default=64*14*14,
                        help="Minimum image pixels")
    parser.add_argument("--video_max_pixels", type=int, default=64*28*28,
                        help="Maximum video frame pixels")
    parser.add_argument("--video_min_pixels", type=int, default=32*14*14,
                        help="Minimum video frame pixels")
    
    # Runtime arguments
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size per GPU")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip datasets with existing results")
    
    # For compatibility with torchrun
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--local_rank", type=int, default=0)
    
    args = parser.parse_args()
    
    # Initialize distributed
    rank, local_rank, world_size, device = init_distributed()
    
    # Create output directory
    if is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
    barrier()
    
    # Load config
    with open(args.config) as f:
        all_configs = yaml.safe_load(f)
    
    # Filter datasets
    if args.datasets:
        all_configs = {k: v for k, v in all_configs.items() if k in args.datasets}
    
    print_main(f"Evaluating {len(all_configs)} dataset(s)")
    
    # Stagger model loading to avoid OOM
    if world_size > 1:
        time.sleep(random.uniform(0, 1) * rank)
    
    # Load model
    model_config = ModelConfig(
        model_name=args.model_name,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        video_max_pixels=args.video_max_pixels,
        video_min_pixels=args.video_min_pixels,
    )
    print_main(f"[DEBUG] max_pixels={args.max_pixels}, min_pixels={args.min_pixels}")
    print_main(f"[DEBUG] video_max_pixels={args.video_max_pixels}, video_min_pixels={args.video_min_pixels}")
    model = OmniEmbedModel(model_config, device)
    
    barrier()
    
    # Evaluate each dataset
    all_results = {}
    
    for dataset_name, task_config in all_configs.items():
        try:
            scores = evaluate_single_dataset(
                model=model,
                dataset_name=dataset_name,
                task_config=task_config,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                data_basedir=args.data_basedir,
                skip_existing=args.skip_existing,
            )
            if is_main_process():
                all_results[dataset_name] = scores
                
        except Exception as e:
            print_rank(f"ERROR on {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            if is_main_process():
                all_results[dataset_name] = {"error": str(e)}
        
        barrier()
    
    # Save summary
    if is_main_process():
        summary_path = os.path.join(args.output_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print_main(f"\nSummary saved to: {summary_path}")
    
    # Cleanup
    cleanup_distributed()


if __name__ == "__main__":
    main()