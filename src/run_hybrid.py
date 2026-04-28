import torch
import json
import itertools
import numpy as np
from datasets import get_cifar10_loaders, get_cifar10c_loader, get_svhn_loader
from model import ResNet18CIFAR
from probes import ProbeHead
from hybrid_policy import hybrid_inference
from evaluate_hybrid import evaluate_hybrid, compute_aurc, evaluate_ood_hybrid

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = ResNet18CIFAR(num_classes=10).to(device)
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load probes
    layer_channels = [64, 128, 256, 512]
    probe_heads = [ProbeHead(ch, 10).to(device) for ch in layer_channels]
    probe_state = torch.load('checkpoints/probe_heads.pth', map_location=device)
    full_state = probe_state['probe_state_dict']
    for i, probe in enumerate(probe_heads):
        # Extract keys for this probe: "i.fc.weight" -> "fc.weight"
        probe_dict = {k.replace(f'{i}.', '', 1): v for k, v in full_state.items() if k.startswith(f'{i}.')}
        probe.load_state_dict(probe_dict)
        probe.eval()
    
    # Load data
    _, _, test_loader = get_cifar10_loaders(data_dir='data', batch_size=256)
    svhn_loader = get_svhn_loader(data_dir='data', batch_size=256)
    
    # ============================================================
    # Sweep over hyperparameters
    # ============================================================
    m_values = [2, 3]
    tau_conf_values = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    
    results = {}
    
    for m, tau in itertools.product(m_values, tau_conf_values):
        key = f"hybrid_m{m}_tau{tau}"
        print(f"\n{'='*60}")
        print(f"Evaluating: {key}")
        print(f"{'='*60}")
        
        # Clean CIFAR-10
        clean = evaluate_hybrid(model, probe_heads, test_loader, m=m, tau_conf=tau)
        print(f"  Clean: acc={clean['selective_accuracy']:.1f}%, "
              f"coverage={clean['coverage']:.3f}, "
              f"depth={clean['avg_depth']:.2f}, "
              f"abstain={clean['abstention_rate']:.3f}")
        
        # CIFAR-10-C severity 5 (average across corruptions)
        corruptions = [
            'gaussian_noise', 'shot_noise', 'impulse_noise',
            'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
            'snow', 'frost', 'fog', 'brightness', 'contrast',
            'elastic_transform', 'pixelate', 'jpeg_compression',
            'speckle_noise', 'gaussian_blur', 'saturate', 'spatter'
        ]
        
        c10c_results = []
        for corruption in corruptions:
            try:
                c_loader = get_cifar10c_loader(data_dir='data', corruption=corruption, severity=5, batch_size=256)
                c_result = evaluate_hybrid(model, probe_heads, c_loader, m=m, tau_conf=tau)
                c10c_results.append(c_result)
            except Exception as e:
                print(f"  Skipping {corruption}: {e}")
        
        if c10c_results:
            avg_c10c = {
                'selective_accuracy': np.mean([r['selective_accuracy'] for r in c10c_results]),
                'coverage': np.mean([r['coverage'] for r in c10c_results]),
                'avg_depth': np.mean([r['avg_depth'] for r in c10c_results]),
                'abstention_rate': np.mean([r['abstention_rate'] for r in c10c_results]),
            }
            print(f"  C10-C sev=5: acc={avg_c10c['selective_accuracy']:.1f}%, "
                  f"coverage={avg_c10c['coverage']:.3f}, "
                  f"abstain={avg_c10c['abstention_rate']:.3f}")
        
        # OOD detection
        ood = evaluate_ood_hybrid(model, probe_heads, test_loader, svhn_loader, m=m, tau_conf=tau)
        print(f"  OOD: AUROC={ood['auroc']:.1f}%, "
              f"ID abstain={ood['id_abstention_rate']:.3f}, "
              f"OOD abstain={ood['ood_abstention_rate']:.3f}")
        
        results[key] = {
            'params': {'m': m, 'tau_conf': tau},
            'clean': clean,
            'c10c_sev5': avg_c10c if c10c_results else None,
            'ood': ood,
        }
    
    # ============================================================
    # Compare against baselines
    # ============================================================
    print(f"\n{'='*60}")
    print("COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"{'Method':<30} {'Acc%':>6} {'Cov':>6} {'Depth':>6} {'OOD-AUROC':>10}")
    print("-" * 60)
    
    # Baselines from your existing results
    baselines = {
        'Full model':            {'acc': 95.15, 'cov': 1.0,   'depth': 4.0, 'ood': 'N/A'},
        'MSP (tau=0.9)':         {'acc': 97.0,  'cov': 0.954, 'depth': 4.0, 'ood': 91.7},
        'Stability m=2 (tau=0.9)':{'acc': 98.4, 'cov': 0.27,  'depth': 2.5, 'ood': 82.0},
    }
    
    for name, b in baselines.items():
        ood_str = f"{b['ood']}%" if isinstance(b['ood'], (int, float)) else b['ood']
        print(f"{name:<30} {b['acc']:>6.1f} {b['cov']:>6.3f} {b['depth']:>6.1f} {ood_str:>10}")
    
    print("-" * 60)
    for key, r in results.items():
        c = r['clean']
        o = r['ood']
        print(f"{key:<30} {c['selective_accuracy']:>6.1f} {c['coverage']:>6.3f} "
              f"{c['avg_depth']:>6.1f} {o['auroc']:>9.1f}%")
    
    # Save results
    with open('results/hybrid_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/hybrid_results.json")


if __name__ == '__main__':
    main()