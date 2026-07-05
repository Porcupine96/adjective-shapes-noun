import torch
import pandas as pd
import gc
import pickle
import argparse
import inflect

from load_session_data import load_session_data
from sentence_sampling_methods import (
    sample_sentences_with_adj_noun_obj,
    sample_sentences_without_adj_noun_obj,
)
from pathlib import Path
from pprint import pprint
from model_utils import get_device, load_gpt2_model, extract_embeddings_batch


def clean_right_interpunctuation(text):
    return text.rstrip(".,:;?!")


def remove_adjective_fix_article(context: str, adj: str, noun: str) -> str:
    """
    Remove adjective from context end and fix a/an article if needed.
    Preserves original capitalization of the article.
    """
    p = inflect.engine()

    context = context.strip()

    if context.endswith(adj):
        context = context[: -len(adj)].strip()

    context = clean_right_interpunctuation(context)

    words = context.split()
    if words and words[-1].lower() in ("a", "an"):
        original_article = words[-1]
        was_capitalized = original_article[0].isupper()

        context = " ".join(words[:-1])

        article_with_noun = p.a(noun)
        correct_article = article_with_noun.split()[0]

        if was_capitalized:
            correct_article = correct_article.capitalize()

        if original_article.lower() != correct_article.lower():
            print(f"Article fix: '{original_article}' -> '{correct_article}' (before '{noun}')")

        return context + " " + correct_article + " " + noun

    return context + " " + noun


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2-xl")
    parser.add_argument("--pooling", type=str, default="last_hidden_state")
    parser.add_argument("--sessions", type=str, default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()

    sessions = [int(s) for s in args.sessions.split(",")]
    batch_size = 8
    pooling = args.pooling
    model = args.model
    bids_subject = f"{args.subject:03d}"
    output_fname = f"noun_dataset_fixed_{model}_{pooling}_sub-{bids_subject}.pkl"

    if pooling != "last_hidden_state":
        pooling = int(pooling)

    print(f"Running with model={model} pooling={pooling} sessions={sessions} subject={bids_subject}")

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
            "channels": "^MLT.*",
            "use_cache": False,
            "apply_filter": 0.5,
        }

        with open(path / "mfa" / f"{session:02d}.txt", "r", encoding="utf-8") as f:
            text = f.read()

        data, ch_names, events, deprels = load_session_data(params)

        nouns_with_adj = sample_sentences_with_adj_noun_obj(events, deprels)
        nouns_without_adj = sample_sentences_without_adj_noun_obj(events, deprels)

        rows = pd.concat([nouns_with_adj, nouns_without_adj])

        for _, row in rows.iterrows():
            sentence = row["sentence"]

            # NOTE: context includes adjective preceeding the noun (if it exists)
            context = text[: row["cx"]]

            dataset.append(
                {
                    "session": session,
                    "context": context,
                    "noun": row["noun"],
                    "adj": row["adj"],
                    "has_adj": row["has_adj"],
                    "meg_onset": row["meg_onset"],
                }
            )

    total_batches = (len(dataset) + batch_size - 1) // batch_size
    for batch_idx, i in enumerate(range(0, len(dataset), batch_size), start=1):
        print(f"Processing batch {batch_idx} / {total_batches}")
        batch = dataset[i : i + batch_size]

        ctx_texts = []
        ctx_noun_no_adj_texts = []
        ctx_noun_texts = []
        for b in batch:
            ctx_texts.append(b["context"].strip())
            ctx_noun_texts.append(b["context"].strip() + " " + b["noun"])

            if b["has_adj"]:
                ctx_noun_no_adj_text = remove_adjective_fix_article(b["context"], b["adj"], b["noun"])
                ctx_noun_no_adj_texts.append(ctx_noun_no_adj_text)

        ctx_embeddings = extract_embeddings_batch(ctx_texts, model, tokenizer, device, pooling)
        ctx_noun_embeddings = extract_embeddings_batch(ctx_noun_texts, model, tokenizer, device, pooling)

        if len(ctx_noun_no_adj_texts) > 0:
            ctx_noun_no_adj_embeddings = extract_embeddings_batch(ctx_noun_no_adj_texts, model, tokenizer, device, pooling)
        else:
            ctx_noun_no_adj_embeddings = None

        if device.type == "cuda":
            torch.cuda.empty_cache()
            gc.collect()

        no_adj_idx = 0
        for j in range(len(batch)):
            batch[j]["ctx_embedding"] = ctx_embeddings[j]
            batch[j]["ctx_noun_embedding"] = ctx_noun_embeddings[j]

            if batch[j]["has_adj"] and ctx_noun_no_adj_embeddings is not None:
                batch[j]["ctx_noun_no_adj_embedding"] = ctx_noun_no_adj_embeddings[no_adj_idx]
                no_adj_idx += 1

    print(f"Dataset length: {len(dataset)}")
    print("Example document:")
    pprint(dataset[0])
    print("\n")
    print(f"Saving dataset to {path / output_fname}")

    with open(path / output_fname, "wb") as f:
        pickle.dump(dataset, f)
