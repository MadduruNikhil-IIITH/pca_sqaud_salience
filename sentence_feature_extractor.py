import json
import requests
import os
import stanza
import nltk
from nltk.tokenize import sent_tokenize
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.lm import KneserNeyInterpolated
import pandas as pd
from tqdm import tqdm
from suprisal import SurprisalComputer
import torch
import math
from linguistic_features import FeatureExtractor

# Initialize Stanza pipeline
device = "cuda" if torch.cuda.is_available() else "cpu"
stanza.download('en')
nlp = stanza.Pipeline('en', processors='tokenize,pos,ner')

nltk.download('punkt')
nltk.download('stopwords')

def download_squad(file_path='train-v1.1.json'):
    if not os.path.exists(file_path):
        url = 'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json'
        response = requests.get(url)
        with open(file_path, 'w') as f:
            f.write(response.text)
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data['data']

def train_ngram_model(sentences, n):
    tokenized_sentences = []
    for sent in sentences:
        doc = nlp(sent)
        tokens = [word.text.lower() for sent in doc.sentences for word in sent.words]
        tokenized_sentences.append(tokens)
    
    train_data, padded_vocab = padded_everygram_pipeline(n, tokenized_sentences)
    
    model = KneserNeyInterpolated(n)
    model.fit(train_data, padded_vocab)
    print(model.vocab, model.order, model.counts)
    return model

def ngram_surprisal(sentence, ngram_model):
    doc = nlp(sentence)
    tokens = [word.text.lower() for sent in doc.sentences for word in sent.words]
    if not tokens:
        return 0.0
    padded_tokens = ['<s>'] * (ngram_model.order - 1) + tokens + ['</s>']
    ngrams = list(nltk.ngrams(padded_tokens, ngram_model.order))
    if not ngrams:
        return 0.0
    surprisals = []
    for ngram in ngrams:
        log_prob = ngram_model.logscore(ngram[-1], ngram[:-1])
        # Cap log_prob to avoid inf/nan
        if log_prob is None or math.isinf(log_prob) or math.isnan(log_prob):
            continue
        surprisal = -log_prob / math.log(2)
        surprisals.append(surprisal)
    return sum(surprisals) / len(surprisals) if surprisals else 0.0

def normalized_position(sent_index, total_sents):
    return (sent_index + 1) / total_sents if total_sents > 0 else 0.0

def context_position_ratio(sent_start, context_length):
    return sent_start / context_length if context_length > 0 else 0.0

def stopword_ratio(sentence):
    stop_words = set(nltk.corpus.stopwords.words('english'))
    doc = nlp(sentence)
    tokens = [word.text.lower() for sent in doc.sentences for word in sent.words]
    if not tokens:
        return 0.0
    stopwords_count = sum(1 for t in tokens if t in stop_words)
    return stopwords_count / len(tokens)

def process_squad_to_csv(output_csv='squad_salience_features_dev.csv', limit_paragraphs=None):
    data = download_squad("data/train.json")
    surprisal_computer = SurprisalComputer(model_name="gpt2", device=device)
    extractor = FeatureExtractor()

    all_sentences = []
    total_paragraphs = sum(len(article['paragraphs']) for article in data)
    if limit_paragraphs:
        total_paragraphs = min(total_paragraphs, limit_paragraphs)
    
    for article in data:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            sentences = sent_tokenize(context)
            all_sentences.extend(sentences)
            if limit_paragraphs and len(all_sentences) >= limit_paragraphs * 10:
                break
        if limit_paragraphs and len(all_sentences) >= limit_paragraphs * 10:
            break
    
    # print("Training unigram model...")
    # unigram_model = train_ngram_model(all_sentences, 1)
    print("Training bigram model...")
    bigram_model = train_ngram_model(all_sentences, 2)
    print("Training trigram model...")
    trigram_model = train_ngram_model(all_sentences, 3)
    
    rows = []
    para_count = 0
    article_idx = 0
    
    with tqdm(total=total_paragraphs, desc="Processing paragraphs") as pbar:
        for article in data:
            para_idx = 0
            for paragraph in article['paragraphs']:
                context = paragraph['context']
                sentences = sent_tokenize(context)
                total_sents = len(sentences)
                context_length = len(context)
                
                answer_spans = []
                qids = []
                for qas in paragraph['qas']:
                    if qas['answers']:
                        answer = qas['answers'][0]
                        answer_spans.append((answer['answer_start'], answer['answer_start'] + len(answer['text'])))
                        qids.append(qas['id'])
                
                sent_offsets = []
                current_offset = 0
                for sent in sentences:
                    sent_start = current_offset
                    sent_end = sent_start + len(sent)
                    sent_offsets.append((sent_start, sent_end))
                    current_offset = sent_end + 1
                
                labels = [0] * total_sents
                for i, (s_start, s_end) in enumerate(sent_offsets):
                    for ans_start, ans_end in answer_spans:
                        if ans_start < s_end and ans_end > s_start:
                            labels[i] = 1
                            break
                
                context_level_gpt_features = surprisal_computer.scene_surprisal_features(context)
                
                for i, sent in enumerate(sentences):
                    sentence_id = f"{article_idx}_{para_idx}_{i}"
                    gpt_suprisal = surprisal_computer.text_nll(sent)
                    word_features = surprisal_computer.word_surprisal_features(sent)
                    genre_features = extractor.extract_features(sent)
                    
                    features = {
                        'qids': '|'.join(qids),
                        'sentence_id': sentence_id,
                        'sentence': sent,
                        # 'unigram_surprisal': ngram_surprisal(sent, unigram_model),
                        'bigram_surprisal': ngram_surprisal(sent, bigram_model),
                        'trigram_surprisal': ngram_surprisal(sent, trigram_model),
                        'gpt_surprisal': gpt_suprisal,
                        'context_gpt_surprisal_mean': context_level_gpt_features['surprisal_mean'],
                        'context_gpt_surprisal_std': context_level_gpt_features['surprisal_std'],
                        'context_gpt_surprisal_cv': context_level_gpt_features['surprisal_cv'],
                        'context_gpt_surprisal_p75': context_level_gpt_features['surprisal_p75'],
                        'context_gpt_surprisal_max': context_level_gpt_features['surprisal_max'],
                        'context_gpt_surprisal_slope': context_level_gpt_features['surprisal_slope'],
                        'word_surprisal_mean': word_features['word_surprisal_mean'],
                        'word_surprisal_std': word_features['word_surprisal_std'],
                        'word_surprisal_cv': word_features['word_surprisal_cv'],
                        'word_surprisal_p75': word_features['word_surprisal_p75'],
                        'word_surprisal_max': word_features['word_surprisal_max'],
                        'word_surprisal_slope': word_features['word_surprisal_slope'],
                        'norm_pos': normalized_position(i, total_sents),
                        'context_pos_ratio': context_position_ratio(sent_offsets[i][0], context_length),
                        'stopword_ratio': stopword_ratio(sent),
                    }
                    features.update(genre_features)
                    features['label'] = labels[i]
                    
                    rows.append(features)
                
                para_count += 1
                para_idx += 1
                pbar.update(1)
                if limit_paragraphs and para_count >= limit_paragraphs:
                    break
            article_idx += 1
            if limit_paragraphs and para_count >= limit_paragraphs:
                break
    
    df = pd.DataFrame(rows)
    columns = [col for col in df.columns if col != 'label'] + ['label']
    df = df[columns]
    
    df.to_csv(output_csv, index=False)
    print(f"CSV saved to {output_csv} with {len(rows)} rows.")

if __name__ == "__main__":
    process_squad_to_csv(output_csv="squad_salience_features_train.csv", limit_paragraphs=200)