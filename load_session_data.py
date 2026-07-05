import mne
import numpy as np
import pandas as pd
import gc
import pickle
import os
import time
import stanza

from pathlib import Path


class Config:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.preproc_dir = self.base_dir
        self.deriv_dir = self.base_dir
        self.scripts_dir = self.base_dir


config = Config(Path(__file__).parent.resolve())


def load_session_data(params):
    meg_sr = params["meg_sr"]
    lfreq = params["lfreq"]
    bids_subject = params["bids_subject"]
    sessions = params["sessions"]
    channels = params["channels"]
    use_cache = params.get("use_cache", False)
    apply_filter = params.get("apply_filter", None)

    if isinstance(sessions, int):
        sessions = [sessions]

    session_str = "_".join([f"ses-{session:03d}" for session in sessions])
    cache_fname = Path(os.environ.get("TMPDIR", "/tmp")) / f"sr-{meg_sr}_hp-{lfreq}_sub-{bids_subject}_{session_str}_cache.pkl"
    if use_cache:
        if cache_fname.exists():
            print(f"Loading cached data from {cache_fname}...")
            data = pickle.load(open(cache_fname, "rb"))
            return data

    all_raw_data = []
    all_surprisals = []
    all_deprels = {}
    ch_names = None
    cumulative_samples = 0
    last_gx = 0

    print("Initializing Stanza pipeline...")
    nlp = stanza.Pipeline(lang="en", processors="tokenize,pos,lemma,depparse")

    for session in sessions:
        raw = mne.io.read_raw_fif(
            config.preproc_dir / f"hp-{lfreq}" / f"sub-{bids_subject}_ses-{session:03d}_filtered_clean-raw.fif",
            verbose=False,
        )

        if channels is not None:
            channel_picks = mne.pick_channels_regexp(raw.ch_names, channels)
        else:
            channel_picks = mne.pick_types(
                raw.info,
                meg=True,
                eeg=False,
                eog=False,
                ecg=False,
                emg=False,
                ref_meg=False,
                exclude="bads",
            )
        raw.pick(channel_picks)

        if apply_filter is not None:
            raw.load_data()
            raw.filter(l_freq=lfreq, h_freq=None, verbose=False)

        if ch_names is None:
            ch_names = raw.ch_names
        else:
            if raw.ch_names != ch_names:
                raise ValueError(f"Channel names inconsistent between sessions. Session {session} has different channels.")

        raw_data = raw.get_data() * 10e12

        for ann in raw.annotations:
            assert len(ann["ch_names"]) == 1
            ch_idx = raw.ch_names.index(ann["ch_names"][0])
            raw_data[
                ch_idx,
                int(ann["onset"] * meg_sr) : int((ann["onset"] + ann["duration"]) * meg_sr),
            ] = np.nan

        del raw
        gc.collect()

        audio_alignment = pd.read_csv(config.deriv_dir / "audio_alignment.txt", sep="\t")
        audio_alignment = audio_alignment[(audio_alignment["subject"] == int(bids_subject)) & (audio_alignment["session"] == session)]
        subsession_onsets = {subsession: onset for subsession, onset in zip(audio_alignment["fragment"].values, audio_alignment["best_time"].values)}

        del audio_alignment
        gc.collect()

        surprisals = pd.read_csv(
            config.scripts_dir / "mfa" / f"{session:02d}_surprisal.txt",
            sep="\t",
            header=None,
        )
        surprisals.columns = [
            "subsession",
            "cx",
            "word",
            "phoneme",
            "onset",
            "offset",
            "logp",
        ]

        surprisals["logp"] = -surprisals["logp"].astype(np.float32)

        print(f"Reading and parsing text file for session {session}...")
        with open(config.scripts_dir / "mfa" / f"{session:02d}.txt", "r", encoding="utf-8") as f:
            text = f.read()

        doc = nlp(text)

        parsed_data = []
        for sent_idx, sentence in enumerate(doc.sentences):
            sent_map = {word.id: word.start_char for word in sentence.words}
            sentence_text = sentence.text

            for i, word in enumerate(sentence.words):
                parsed_data.append(
                    {
                        "text": word.text,
                        "text_clean": word.text.lower(),
                        "pos": word.pos,
                        "head": word.head,
                        "deprel": word.deprel,
                        "start_char": word.start_char,
                        "end_char": word.end_char,
                        "sentence_beginning": i == 0,
                        "sentence_id": f"{session}_{sent_idx}",
                        "sentence_text": sentence_text,
                        "word_idx_in_sentence": i,
                    }
                )

                if word.head > 0:
                    head_start_char = sent_map.get(word.head)
                    if head_start_char is not None:
                        dep_gx = word.start_char + last_gx
                        head_gx = head_start_char + last_gx
                        all_deprels[(dep_gx, head_gx)] = word.deprel

        parsed_df = pd.DataFrame(parsed_data)

        needs_shift = np.zeros(len(parsed_df), dtype=bool)
        if session == 2:
            needs_shift = parsed_df["start_char"].isin([7, 6574, 20791])
        elif session == 3:
            needs_shift = parsed_df["start_char"].isin([503])
        elif session == 4:
            needs_shift = parsed_df["start_char"].isin([37075])
        elif session == 5:
            needs_shift = parsed_df["start_char"].isin([2731])
        elif session == 6:
            needs_shift = parsed_df["start_char"].isin([20329])

        parsed_df["start_char"] = parsed_df["start_char"].where(~needs_shift, parsed_df["start_char"] + 1)

        surprisals = surprisals.merge(
            parsed_df[
                [
                    "start_char",
                    "text",
                    "pos",
                    "deprel",
                    "sentence_beginning",
                    "sentence_id",
                    "sentence_text",
                    "word_idx_in_sentence",
                ]
            ],
            left_on="cx",
            right_on="start_char",
            how="left",
        )
        surprisals.drop(columns=["start_char"], inplace=True)
        surprisals.rename(columns={"text": "original_word"}, inplace=True)

        del parsed_data, parsed_df, doc, text
        gc.collect()

        surprisals["meg_onset"] = surprisals.apply(lambda row: row["onset"] + subsession_onsets[row["subsession"]], axis=1)
        surprisals["meg_offset"] = surprisals.apply(lambda row: row["offset"] + subsession_onsets[row["subsession"]], axis=1)
        surprisals = surprisals[surprisals["meg_onset"] > 1.0].copy()

        surprisals["session"] = session

        surprisals["meg_onset"] += cumulative_samples / meg_sr
        surprisals["meg_offset"] += cumulative_samples / meg_sr

        surprisals["meg_onset"] = np.round(surprisals["meg_onset"] * meg_sr).astype(int)
        surprisals["meg_offset"] = np.round(surprisals["meg_offset"] * meg_sr).astype(int)

        surprisals["word_beginning"] = ~surprisals.duplicated(subset=["cx"])
        surprisals["sentence_beginning"] = surprisals["sentence_beginning"] & surprisals["word_beginning"]

        surprisals["gx"] = surprisals["cx"] + last_gx
        if not surprisals.empty:
            last_gx = surprisals["gx"].max()

        all_raw_data.append(raw_data.T)
        all_surprisals.append(surprisals)

        del raw_data, surprisals, subsession_onsets
        gc.collect()

        cumulative_samples += all_raw_data[-1].shape[0]

    combined_raw_data = np.concatenate(all_raw_data, axis=0)
    combined_events = pd.concat(all_surprisals, ignore_index=True) if all_surprisals else pd.DataFrame()

    del all_raw_data, all_surprisals
    gc.collect()

    pickle.dump(
        (combined_raw_data, ch_names, combined_events, all_deprels),
        open(cache_fname, "wb"),
    )

    return combined_raw_data, ch_names, combined_events, all_deprels


if __name__ == "__main__":
    sessions = list(range(1, 11))

    params = {
        "sessions": sessions,
        "bids_subject": "003",
        "meg_sr": 60,
        "lfreq": 0.5,
        "channels": "^MLT.*",
    }

    print(f"Loading session data for subject 003, sessions {sessions}...")
    start_time = time.time()
    raw_data, ch_names, events, deprels = load_session_data(params)
    elapsed_time = time.time() - start_time

    for key, value in list(deprels.items())[:50]:
        print(f"{key}: {value}")

    print("\n" + "=" * 60)
    print("DATA STRUCTURE SUMMARY")
    print("=" * 60)

    print(f"\n1. RAW MEG DATA (raw_data):")
    print(f"   Shape: {raw_data.shape}")
    print(f"   Type: {raw_data.dtype}")
    print(f"   Description: {raw_data.shape[0]} time samples × {raw_data.shape[1]} MEG channels")
    print(f"   Duration: {raw_data.shape[0] / params['meg_sr']:.2f} seconds")
    print(f"   Sample values (first channel, first 5 samples): {raw_data[:5, 0]}")

    print(f"\n2. CHANNEL NAMES (ch_names):")
    print(f"   Total channels: {len(ch_names)}")
    print(f"   First 5 channels: {ch_names[:5]}")
    print(f"   Last 5 channels: {ch_names[-5:]}")

    print(f"\n3. EVENTS DATAFRAME (events):")
    print(f"   Shape: {events.shape}")
    print(f"   Columns: {list(events.columns)}")
    print(f"   Total events (content words): {len(events)}")
    print(f"   Sessions included: {events['session'].unique()}")

    with pd.option_context("display.max_rows", 300, "display.max_columns", None, "display.width", 2000):
        print("\nFirst 50 events:")
        print(events.head(300))

    print("\n" + "=" * 60)
    print(f"LOAD TIME: {elapsed_time:.2f} seconds")
    print("=" * 60)
