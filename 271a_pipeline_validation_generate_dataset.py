import torch
import pandas as pd
import gc
import pickle
import argparse

from load_session_data import load_session_data
from sentence_sampling_methods import (
    sample_sentences_with_word,
)
from pathlib import Path
from pprint import pprint
from model_utils import get_device, load_gpt2_model, extract_embeddings_batch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--pooling", type=str, default="8")
    parser.add_argument("--sessions", type=str, default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--apply_filter", action="store_true")
    args = parser.parse_args()

    sessions = [int(s) for s in args.sessions.split(",")]
    batch_size = 4
    pooling = args.pooling
    model = args.model
    bids_subject = f"{args.subject:03d}"
    apply_filter = 0.5 if args.apply_filter else None
    output_fname = f"repro_dataset_{model}_{pooling}_sub-{bids_subject}.pkl"

    if pooling != "last_hidden_state":
        pooling = int(pooling)

    print(f"Running with model={model} pooling={pooling} sessions={sessions} subject={bids_subject} apply_filter={apply_filter}")

    path = Path(__file__).parent.resolve()

    device = get_device()
    tokenizer, model = load_gpt2_model(device, model=model)

    dataset = []
    for session in sessions:
        params = {
            "sessions": [session],
            "bids_subject": bids_subject,
            "meg_sr": 60,
            "lfreq": 0.5,
            "channels": ".*",
            "use_cache": False,
            "apply_filter": apply_filter,
        }

        with open(path / "mfa" / f"{session:02d}.txt", "r", encoding="utf-8") as f:
            text = f.read()

        data, ch_names, events, deprels = load_session_data(params)

        nouns_with_adj = sample_sentences_with_word(events)

        for _, row in nouns_with_adj.iterrows():
            # NOTE: context includes adjective preceeding the noun (if it exists)
            context = text[: row["cx"]]

            dataset.append(
                {
                    "session": session,
                    "context": context,
                    "word": row["word"],
                    "meg_onset": row["meg_onset"],
                }
            )

    print(f"Dataset length: {len(dataset)}")

    total_batches = (len(dataset) + batch_size - 1) // batch_size
    for batch_idx, i in enumerate(range(0, len(dataset), batch_size), start=1):
        print(f"Processing batch {batch_idx} / {total_batches}")
        batch = dataset[i : i + batch_size]

        ctx_texts = []
        ctx_word_texts = []
        for b in batch:
            ctx_texts.append(b["context"].strip())
            ctx_word_texts.append(b["context"].strip() + " " + b["word"])

        ctx_embeddings = extract_embeddings_batch(ctx_texts, model, tokenizer, device, pooling)
        ctx_word_embeddings = extract_embeddings_batch(ctx_word_texts, model, tokenizer, device, pooling)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            gc.collect()

        no_adj_idx = 0
        for j in range(len(batch)):
            batch[j]["ctx_embedding"] = ctx_embeddings[j]
            batch[j]["ctx_word_embedding"] = ctx_word_embeddings[j]

    print("Example document:")
    pprint(dataset[0])
    print("\n")
    print(f"Saving dataset to {path / output_fname}")

    with open(path / output_fname, "wb") as f:
        pickle.dump(dataset, f)
