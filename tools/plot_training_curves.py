"""Render existing MS-SWIFT logs only; no model loading or training."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_log(path):
    indexed, history, final = {}, [], {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        history.extend(row.get('log_history', []))
        if 'train_runtime' in row:
            final.update(row)
        if 'loss' in row:
            step = int(row.get('step') or str(row['global_step/max_steps']).split('/')[0])
            indexed[step] = {**row, 'step': step}
    # Embedded history preserves precision, while outer rows contain speed/memory.
    for row in history:
        if 'loss' in row:
            step = int(row['step'])
            indexed[step] = {**indexed.get(step, {}), **row}
        elif 'train_runtime' in row:
            final.update(row)
    if not indexed:
        raise ValueError(f'No loss records: {path}')
    return [indexed[k] for k in sorted(indexed)], final


def smooth(values, window=10):
    return [float(np.mean(values[max(0, i-window+1):i+1])) for i in range(len(values))]


def render(directory):
    rows, final = load_log(directory/'logging.jsonl')
    x = np.array([r['step'] for r in rows])
    loss = np.array([r['loss'] for r in rows])
    epochs = np.array([r['epoch'] for r in rows])
    total = int(final.get('step') or str(final['global_step/max_steps']).split('/')[0])
    last = loss[x > total-300]
    preceding = loss[(x > total-600) & (x <= total-300)]
    stats = {
        'logged_loss_points': len(rows), 'total_steps': total, 'epochs': final.get('epoch'),
        'first_logged_loss': float(loss[0]), 'last_logged_loss': float(loss[-1]),
        'last_300_steps_loss_mean': float(last.mean()),
        'preceding_300_steps_loss_mean': float(preceding.mean()),
        'last_window_relative_change_percent': float((last.mean()/preceding.mean()-1)*100),
        'last_300_steps_loss_std': float(last.std()),
        'epoch_logged_loss_means': {str(i): float(loss[(epochs > i-1) & (epochs <= i)].mean())
                                    for i in range(1, int(final['epoch'])+1)},
        'last_logged_learning_rate': rows[-1]['learning_rate'],
        'last_300_steps_token_acc_mean': float(np.mean([r['token_acc'] for r in rows if r['step'] > total-300])),
        'train_runtime_hours': final['train_runtime']/3600,
        'note': 'Window/epoch means average logged loss points, not a token-weighted dataset loss. No validation metrics are present.',
    }
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), layout='constrained')
    title = 'LoRA detection | last 16 layers' if '16layers' in directory.name else 'LoRA detection | all layers'
    num_epochs = float(final['epoch'])
    fig.suptitle(f'{title}\n{num_epochs:g} epochs | {total:,} optimizer steps | {stats["train_runtime_hours"]:.2f} hours', fontsize=19)

    def curve(ax, values, title, ylabel, mask=None):
        values = np.asarray(values)
        mask = np.ones(len(x), dtype=bool) if mask is None else mask
        ax.plot(x[mask], values[mask], color='#6a9fca', alpha=.45, linewidth=1, label='Logged values')
        ax.plot(x[mask], np.asarray(smooth(values))[mask], color='#135b8c', linewidth=2, label='Trailing 10-point mean')
        ax.set(title=title, xlabel='Optimizer step', ylabel=ylabel)
        ax.legend(fontsize=8)

    curve(axes[0, 0], loss, 'Training loss', 'Loss')
    curve(axes[0, 1], loss, 'Training loss | final epoch (zoom)', 'Loss', epochs > num_epochs-1)
    lr = [r['learning_rate'] for r in rows]
    axes[0, 2].plot(x, lr, color='#ae6724', linewidth=2)
    axes[0, 2].set(title='Learning rate | warmup + cosine', xlabel='Optimizer step', ylabel='Learning rate')
    axes[0, 2].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    curve(axes[1, 0], [r['grad_norm'] for r in rows], 'Gradient norm (log scale)', 'Gradient norm')
    axes[1, 0].set_yscale('log')
    curve(axes[1, 1], [r['token_acc']*100 for r in rows], 'Training token accuracy (not detection mAP)', 'Token accuracy (%)')
    ax = axes[1, 2]
    ax.axis('off')
    text = (
        'Late-training summary\n\n'
        f'Previous 300 steps mean loss: {preceding.mean():.5f}\n'
        f'Final 300 steps mean loss:       {last.mean():.5f}\n'
        f'Relative change: {stats["last_window_relative_change_percent"]:+.2f}%\n'
        f'Final-window loss std: {last.std():.5f}\n\n'
        f'Last logged LR: {lr[-1]:.3e}\n'
        f'Last loss logged at step {x[-1]} / {total}\n\n'
        'Means use logged points; 10 points ~100 steps.\n'
        'A flat tail with near-zero LR does not establish\n'
        'optimal convergence or generalization.\n'
        'No validation loss / detection mAP in these logs.'
    )
    ax.text(.04, .96, text, va='top', fontsize=11, linespacing=1.65)
    for ax in axes.flat:
        if ax.axison:
            ax.grid(alpha=.18)
            for step in (total*i/num_epochs for i in range(1, int(num_epochs))):
                if ax.get_xlim()[0] <= step <= ax.get_xlim()[1]:
                    ax.axvline(step, color='#707070', linestyle=':', alpha=.5)
    fig.savefig(directory/'training_curves.png', dpi=180)
    fig.savefig(directory/'training_curves.pdf')
    plt.close(fig)
    (directory/'training_curve_summary.json').write_text(json.dumps(stats, indent=2)+'\n', encoding='utf-8')
    with (directory/'training_curve_data.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['step', 'epoch', 'loss', 'learning_rate', 'grad_norm', 'token_acc']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'directory': str(directory), **stats}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    for directory in parser.parse_args().directories:
        render(directory)
