import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from data.pipelines import MILSpec, bag_index, pooled_bags, test_loader, to_device
from training.metrics import MetricAccumulator
from training.mil_mlp.model import MILMLP
from training.mil_mlp.trainer import run_directory
from training.results import reports_dir
from utils.config import config
from utils.logger import logger

BEST_CKPT = 'best_model.ckpt'
TEST_METRICS = ('auroc', 'balanced_acc', 'acc', 'f1')
ENSEMBLE = 'ensemble'
SHOWN_SLIDES = 15


def evaluate_mil_mlp(cohort, encoder, split, pooled=True):
    config.set_active_model('mil_mlp')
    spec = MILSpec.from_config(cohort=cohort, encoder=encoder, split=split)
    index = bag_index(spec)
    loader = test_loader(index, spec, pooled=pooled_bags(index, spec) if pooled else None)
    model_name = config.training_config['model_name']
    checkpoints = [
        run_directory(model_name, spec.cohort, spec.encoder, spec.split, fold) / BEST_CKPT
        for fold in range(index.spec.k_folds)
    ]
    return predict_folds(index, loader, checkpoints)


def predict_folds(index, loader, checkpoints, order=None):
    device = config.training_config['device']
    model = MILMLP(index.embed_dim, len(index.classes), config.model_config)
    rows, fold_probs = [], []

    for fold, checkpoint_path in enumerate(checkpoints):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device).eval()

        accumulator = MetricAccumulator(len(index.classes), index.classes)
        with torch.no_grad():
            for batch in loader:
                batch = to_device(batch, device)
                logits = model(batch['features'], batch.get('mask'))
                if order is not None:
                    logits = logits[:, order]
                accumulator.update(logits, batch['label'], None, batch['bag_id'])

        rows.append({'fold': fold, **accumulator.compute()})
        logits, labels = accumulator.arrays()
        fold_probs.append(torch.from_numpy(logits).softmax(-1))

    ensemble = MetricAccumulator(len(index.classes), index.classes)
    ensemble.update(torch.stack(fold_probs).mean(0).log(), torch.from_numpy(labels))
    rows.append({'fold': ENSEMBLE, **ensemble.compute()})

    return rows, slide_losses(index, accumulator.bag_ids, labels, torch.stack(fold_probs).numpy())


def slide_losses(index, bag_ids, labels, fold_probs):
    bags = {bag.bag_id: bag for bag in index.bags}
    rows = np.arange(len(labels))
    p_true = fold_probs[:, rows, labels]
    fold_loss = -np.log(np.clip(p_true, 1e-12, None))
    mean_probs = fold_probs.mean(0)
    loss = -np.log(np.clip(mean_probs[rows, labels], 1e-12, None))

    slides = []
    for i, bag_id in enumerate(bag_ids):
        bag = bags[bag_id]
        slides.append({
            'bag_id': bag_id,
            'case_id': bag.case_id,
            'slide_key': bag.slide_key,
            'label': index.classes[labels[i]],
            'pred': index.classes[mean_probs[i].argmax()],
            'p_true': round(float(mean_probs[i, labels[i]]), 6),
            'p_true_sd': round(float(p_true[:, i].std()), 6),
            'loss': round(float(loss[i]), 6),
            **{f'loss_fold{k}': round(float(fold_loss[k, i]), 6) for k in range(len(fold_loss))},
        })

    return sorted(slides, key=lambda slide: slide['loss'], reverse=True)


def write_test_report(rows, cohort, encoder, split, model_name, directory=None) -> Path:
    path = (directory or reports_dir(cohort=cohort, encoder=encoder)) / f'{model_name}_test_{split}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['split', 'fold', 'n', *(f'test_{m}' for m in TEST_METRICS)],
            lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'split': split, 'fold': row['fold'], 'n': row['n'],
                **{f'test_{m}': round(row[m], 6) for m in TEST_METRICS},
            })

    return path


def write_slide_losses(slides, cohort, encoder, split, model_name, directory=None) -> Path:
    path = (directory or reports_dir(cohort=cohort, encoder=encoder)) / f'{model_name}_test_{split}_slides.csv'
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(slides[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(slides)

    return path


def print_slide_losses(slides, shown=SHOWN_SLIDES):
    wrong = sum(slide['pred'] != slide['label'] for slide in slides)
    logger.subsection(f'Highest-loss test slides ({wrong} of {len(slides)} misclassified by the ensemble)')
    for slide in slides[:shown]:
        logger.result(
            f"{slide['case_id']} {slide['slide_key']}",
            f"loss {slide['loss']:.3f}  p_true {slide['p_true']:.3f} ± {slide['p_true_sd']:.3f}  "
            f"{slide['label']} -> {slide['pred']}")


def print_test_report(rows, split):
    folds = [row for row in rows if row['fold'] != ENSEMBLE]
    ensemble = next(row for row in rows if row['fold'] == ENSEMBLE)

    logger.section(f'Test set: {split} ({ensemble["n"]:,} bags, {len(folds)} folds)')
    for metric in TEST_METRICS:
        values = [row[metric] for row in folds]
        spread = stdev(values) if len(values) > 1 else 0.0
        logger.result(metric, f'{mean(values):.4f} ± {spread:.4f}  |  ensemble {ensemble[metric]:.4f}')
