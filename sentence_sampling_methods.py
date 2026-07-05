import numpy as np
import pandas as pd
from load_session_data import load_session_data


def sample_sentences_with_word(events):
    word_starts = events[events['word_beginning']]

    results = []
    for idx in word_starts.index:
        sentence_text = word_starts.loc[idx, 'sentence_text']
        word = word_starts.loc[idx, 'word']
        meg_onset = word_starts.loc[idx, 'meg_onset']
        cx = word_starts.loc[idx, 'cx']
        session = word_starts.loc[idx, 'session']

        if pd.notna(sentence_text) and pd.notna(word) and pd.notna(meg_onset) and pd.notna(cx) and pd.notna(session):
            results.append({
                'sentence': sentence_text,
                'word': word,
                'word_idx': int(word_starts.loc[idx, 'word_idx_in_sentence']),
                'meg_onset': int(meg_onset),
                'cx': int(cx),
                'session': int(session)
            })
    return pd.DataFrame(results)


def sample_sentences_with_adj_noun_obj(events, deprels):
    word_starts = events[events['word_beginning']]
    
    child_to_head = {child: head for (child, head) in deprels.keys()}
    gx_to_pos = dict(zip(word_starts['gx'], word_starts['pos']))
    gx_to_word_idx = dict(zip(word_starts['gx'], word_starts['word_idx_in_sentence']))
    
    noun_events = word_starts[word_starts['pos'] == 'NOUN']
    
    results = []
    
    for idx in noun_events.index:
        if idx > 0:
            prev_event = events.loc[idx - 1]
            if prev_event['pos'] == 'ADJ':
                gx_noun = noun_events.loc[idx, 'gx']
                gx_adj = prev_event['gx']
                
                if deprels.get((gx_adj, gx_noun)) == 'amod':
                    head_gx = child_to_head.get(gx_noun)
                    if head_gx is not None:
                        if deprels.get((gx_noun, head_gx)) == 'obj':
                            if gx_to_pos.get(head_gx) == 'VERB':
                                sentence_text = noun_events.loc[idx, 'sentence_text']
                                noun_idx = noun_events.loc[idx, 'word_idx_in_sentence']
                                meg_onset = noun_events.loc[idx, 'meg_onset']
                                adj_idx = gx_to_word_idx.get(gx_adj)
                                cx = noun_events.loc[idx, 'cx']
                                session = noun_events.loc[idx, 'session']
                                
                                if pd.notna(sentence_text) and pd.notna(noun_idx) and pd.notna(adj_idx):
                                    results.append({
                                        'sentence': sentence_text,
                                        'noun': noun_events.loc[idx, 'word'],
                                        'noun_idx': int(noun_idx),
                                        'adj': prev_event['word'],
                                        'adj_idx': int(adj_idx),
                                        'meg_onset': int(meg_onset),
                                        'has_adj': True,
                                        'cx': int(cx),
                                        'session': int(session)
                                    })
    
    return pd.DataFrame(results)


def sample_sentences_without_adj_noun_obj(events, deprels):
    word_starts = events[events['word_beginning']]
    
    child_to_head = {child: head for (child, head) in deprels.keys()}
    gx_to_pos = dict(zip(word_starts['gx'], word_starts['pos']))
    
    noun_events = word_starts[word_starts['pos'] == 'NOUN']
    
    results = []
    
    for idx in noun_events.index:
        is_preceded_by_adj = False
        if idx > 0:
            prev_event = events.loc[idx - 1]
            if prev_event['pos'] == 'ADJ':
                gx_noun = noun_events.loc[idx, 'gx']
                gx_adj = prev_event['gx']
                if deprels.get((gx_adj, gx_noun)) == 'amod':
                    is_preceded_by_adj = True
        
        if not is_preceded_by_adj:
            gx_noun = noun_events.loc[idx, 'gx']
            head_gx = child_to_head.get(gx_noun)
            if head_gx is not None:
                if deprels.get((gx_noun, head_gx)) == 'obj':
                    if gx_to_pos.get(head_gx) == 'VERB':
                        sentence_text = noun_events.loc[idx, 'sentence_text']
                        noun_idx = noun_events.loc[idx, 'word_idx_in_sentence']
                        meg_onset = noun_events.loc[idx, 'meg_onset']
                        cx = noun_events.loc[idx, 'cx']
                        session = noun_events.loc[idx, 'session']
                        
                        if pd.notna(sentence_text) and pd.notna(noun_idx):
                            results.append({
                                'sentence': sentence_text,
                                'noun': noun_events.loc[idx, 'word'],
                                'noun_idx': int(noun_idx),
                                'adj': None,
                                'adj_idx': None,
                                'meg_onset': int(meg_onset),
                                'has_adj': False,
                                'cx': int(cx),
                                'session': int(session)
                            })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    import stanza
    
    params = {
        'sessions': [1],
        'bids_subject': '003',
        'meg_sr': 60,
        'lfreq': 0.5,
        'channels': '^MLT.*',
        'use_cache': False,
    }
    
    print("Loading data...")
    data, ch_names, events, deprels = load_session_data(params)
    
    nlp = stanza.Pipeline(lang='en', processors='tokenize')
    
    def get_word_at_idx(sentence, idx):
        doc = nlp(sentence)
        words = [w.text for s in doc.sentences for w in s.words]
        return words[idx] if idx < len(words) else "?"
    
    print("\n" + "="*60)
    print("Testing sample_sentences_with_adj_noun_obj")
    print("="*60)
    df_with_adj = sample_sentences_with_adj_noun_obj(events, deprels)
    print(f"Found {len(df_with_adj)} noun instances.")
    
    if len(df_with_adj) > 0:
        print("\nRandom 10 examples (ADJ + NOUN [obj of VERB]):")
        sample_size = min(10, len(df_with_adj))
        sample_df = df_with_adj.sample(n=sample_size)
        for _, row in sample_df.iterrows():
            noun_word = get_word_at_idx(row['sentence'], row['noun_idx'])
            print(f"  Noun idx {row['noun_idx']} \"{noun_word}\": {row['sentence']}")
    
    print("\n" + "="*60)
    print("Testing sample_sentences_without_adj_noun_obj")
    print("="*60)
    df_without_adj = sample_sentences_without_adj_noun_obj(events, deprels)
    print(f"Found {len(df_without_adj)} noun instances.")
    
    if len(df_without_adj) > 0:
        print("\nRandom 10 examples (NOUN [obj of VERB], no preceding ADJ):")
        sample_size = min(10, len(df_without_adj))
        sample_df = df_without_adj.sample(n=sample_size)
        for _, row in sample_df.iterrows():
            noun_word = get_word_at_idx(row['sentence'], row['noun_idx'])
            print(f"  Noun idx {row['noun_idx']} \"{noun_word}\": {row['sentence']}")

