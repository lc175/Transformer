import argparse
import csv
import math
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from classifier import TransformerEncoderClassifier
from dataset import TextClassificationDataset
from vocab import Vocabulary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default=os.path.join(CURRENT_DIR, 'data', 'ChnSentiCorp_htl_all.csv'))
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-len', type=int, default=128)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--nb-heads', type=int, default=4)
    parser.add_argument('--d-ff', type=int, default=512)
    parser.add_argument('--num-layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--min-epochs', type=int, default=1)
    parser.add_argument('--runs', type=int, default=5)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_csv_data(data_path):
    texts = []
    labels = []

    with open(data_path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            review = (row.get('review') or '').strip()
            label = (row.get('label') or '').strip()
            if not review or label == '':
                continue
            texts.append(review)
            labels.append(int(label))

    return texts, labels


def split_train_val_test(texts, labels, val_ratio=0.1, test_ratio=0.1, seed=42):
    indices = list(range(len(texts)))
    random.Random(seed).shuffle(indices)

    test_size = max(1, int(len(indices) * test_ratio))
    val_size = max(1, int(len(indices) * val_ratio))
    train_size = len(indices) - val_size - test_size
    if train_size <= 0:
        raise ValueError('Dataset too small for the requested split ratios.')

    test_indices = indices[:test_size]
    val_indices = indices[test_size:test_size + val_size]
    train_indices = indices[test_size + val_size:]

    train_texts = [texts[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_texts = [texts[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]

    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

    return total_loss / total_count, total_correct / total_count


def train_once(args, run_seed):
    set_seed(run_seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')

    texts, labels = load_csv_data(args.data_path)
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_train_val_test(
        texts,
        labels,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=run_seed,
    )

    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(train_texts)

    train_dataset = TextClassificationDataset(train_texts, train_labels, vocab, args.max_len)
    val_dataset = TextClassificationDataset(val_texts, val_labels, vocab, args.max_len)
    test_dataset = TextClassificationDataset(test_texts, test_labels, vocab, args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = TransformerEncoderClassifier(
        vocab_size=len(vocab),
        num_classes=2,
        d_model=args.hidden,
        n_head=args.nb_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        max_len=args.max_len,
        dropout=args.dropout,
        pad_id=vocab.pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_acc = 0.0
    patience_count = 0
    best_path = os.path.join(CURRENT_DIR, f'transformer_text_classifier_seed{run_seed}.pt')

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

        train_loss = total_loss / total_count
        train_acc = total_correct / total_count
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f'Epoch {epoch + 1}/{args.epochs} | '
            f'train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | '
            f'val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}'
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_count = 0
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'vocab_token_to_id': vocab.token_to_id,
                    'max_len': args.max_len,
                    'config': vars(args),
                },
                best_path,
            )
        else:
            patience_count += 1

        if epoch + 1 >= args.min_epochs and patience_count >= args.patience:
            break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f'Test | loss: {test_loss:.4f} | acc: {test_acc:.4f}')

    return test_loss, test_acc


def mean_std(values):
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0

    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def main():
    args = parse_args()
    test_losses = []
    test_accs = []

    for run_idx in range(args.runs):
        run_seed = args.seed + run_idx
        print(f'Run {run_idx + 1}/{args.runs} | seed: {run_seed}')
        test_loss, test_acc = train_once(args, run_seed)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

    loss_mean, loss_std = mean_std(test_losses)
    acc_mean, acc_std = mean_std(test_accs)

    print(
        f'Final Test | '
        f'loss: {loss_mean:.4f} ± {loss_std:.4f} | '
        f'acc: {acc_mean:.4f} ± {acc_std:.4f}'
    )


if __name__ == '__main__':
    main()


